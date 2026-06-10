"""
src/rag/rag_engine.py
──────────────────────────────────────────────────────────────────────────────
Orchestrates the full RAG (Retrieval-Augmented Generation) pipeline.

Data Flow:
  ┌────────────┐    embed     ┌───────────┐  upsert  ┌──────────────┐
  │  Raw Text  │ ──────────▶ │  Embedder │ ────────▶ │  VectorStore │
  └────────────┘             └───────────┘           └──────────────┘
                                                            │
  User Prompt ──▶ embed ──▶ VectorStore.search ──▶ top-k results
                                                            │
                            ┌───────────────────────────────▼──────────┐
                            │  Inject retrieved passages into          │
                            │  system prompt as grounded context       │
                            └────────────────────────────────────┬─────┘
                                                                 │
                                                 Ollama LLM ◀───┘
                                                      │
                                               Final response

Responsibilities:
  • Ingest: chunk text → embed → upsert into ChromaDB.
  • Retrieve: embed query → cosine similarity search → rank → format.
  • Prompt injection: build a grounded system-prompt block from results.
  • Expose a convenience `ingest_memory()` bridge so SQLite long-term
    memories are also indexed in ChromaDB for vector search.
"""

import logging
import textwrap
from typing import List, Optional

from src.rag.embedder import Embedder
from src.rag.vector_store import VectorStore, Document, SearchResult

logger = logging.getLogger(__name__)

# ─────────────────────────── Chunking helper ─────────────────────────────────

def _chunk_text(text: str, max_chars: int = 500, overlap: int = 80) -> List[str]:
    """
    Splits *text* into overlapping character-level chunks.

    Args:
        text:      Input string to split.
        max_chars: Maximum characters per chunk.
        overlap:   Characters shared between adjacent chunks for context continuity.

    Returns:
        List of non-empty string chunks.
    """
    if len(text) <= max_chars:
        return [text] if text.strip() else []

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += max_chars - overlap

    return chunks


# ─────────────────────────── RAGEngine ───────────────────────────────────────

class RAGEngine:
    """
    Full retrieval-augmented generation pipeline.

    Args:
        embedder:         Embedder instance (backed by Ollama).
        vector_store:     VectorStore instance (backed by ChromaDB).
        top_k:            Number of passages fetched per query.
        score_threshold:  Minimum similarity score for a result to be included.
        chunk_max_chars:  Maximum chunk size used during document ingestion.
        chunk_overlap:    Overlap characters between consecutive chunks.
    """

    # Header inserted into the system prompt before retrieved context
    _CONTEXT_HEADER = (
        "## Relevant Knowledge (retrieved via semantic search)\n"
        "The following passages are the most semantically relevant to the "
        "user's query. Ground your answer in this information where applicable.\n"
    )
    _CONTEXT_FOOTER = (
        "\n---\nIf the retrieved context does not contain the answer, "
        "rely on your general knowledge and state the limitation clearly."
    )

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        top_k: int = 5,
        score_threshold: float = 0.30,
        chunk_max_chars: int = 500,
        chunk_overlap: int = 80,
    ):
        self.embedder = embedder
        self.store = vector_store
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.chunk_max_chars = chunk_max_chars
        self.chunk_overlap = chunk_overlap

    # ──────────────────────── Ingestion ──────────────────────────────────────

    def ingest_text(
        self,
        text: str,
        source: str = "document",
        source_type: str = "document",
        extra_metadata: Optional[dict] = None,
    ) -> int:
        """
        Chunks, embeds and stores raw text in the vector store.

        Args:
            text:           The text to ingest.
            source:         Human-readable source label (e.g. filename, URL).
            source_type:    Categorical tag for metadata filtering ('document',
                            'memory', 'chat', 'web').
            extra_metadata: Additional key-value pairs merged into metadata.

        Returns:
            Number of chunks stored.
        """
        chunks = _chunk_text(text, self.chunk_max_chars, self.chunk_overlap)
        if not chunks:
            logger.warning("ingest_text received empty text — nothing stored.")
            return 0

        documents: List[Document] = []
        for i, chunk in enumerate(chunks):
            meta = {
                "source": source,
                "source_type": source_type,
                "chunk_index": i,
                "total_chunks": len(chunks),
            }
            if extra_metadata:
                meta.update(extra_metadata)
            documents.append(Document(text=chunk, metadata=meta))

        embeddings = self.embedder.embed_batch([d.text for d in documents])
        self.store.upsert(documents, embeddings)

        logger.info(
            "Ingested '%s' → %d chunks stored (source_type=%s).",
            source, len(chunks), source_type,
        )
        return len(chunks)

    def ingest_memory(
        self,
        memory_id: int,
        category: str,
        content: str,
        keywords: str,
        importance: int,
    ) -> None:
        """
        Indexes a single SQLite long-term memory record in ChromaDB.
        Uses a deterministic doc_id so re-ingesting the same memory is idempotent.
        """
        combined_text = f"{content}\nKeywords: {keywords}"
        doc = Document(
            text=combined_text,
            metadata={
                "source": f"memory:{memory_id}",
                "source_type": "memory",
                "category": category,
                "importance": importance,
                "memory_id": memory_id,
            },
            doc_id=f"mem_{memory_id}",
        )
        embedding = self.embedder.embed(combined_text)
        self.store.upsert([doc], [embedding])
        logger.debug("Indexed memory id=%d into ChromaDB.", memory_id)

    def delete_memory(self, memory_id: int) -> None:
        """Removes a memory's vector entry when deleted from SQLite."""
        self.store.delete([f"mem_{memory_id}"])

    # ──────────────────────── Retrieval ──────────────────────────────────────

    def retrieve(
        self,
        query: str,
        source_type_filter: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> List[SearchResult]:
        """
        Embeds *query* and runs a cosine-similarity search against the store.

        Args:
            query:              Natural-language query string.
            source_type_filter: If set, only returns results whose
                                metadata['source_type'] matches this value.
            top_k:              Overrides self.top_k for this call.

        Returns:
            Ranked list of SearchResult objects.
        """
        if self.store.count() == 0:
            logger.debug("Vector store is empty — skipping retrieval.")
            return []

        query_vec = self.embedder.embed(query)
        where_filter = {"source_type": source_type_filter} if source_type_filter else None

        results = self.store.search(
            query_embedding=query_vec,
            top_k=top_k or self.top_k,
            where=where_filter,
            score_threshold=self.score_threshold,
        )
        logger.info("Retrieval for query (len=%d): %d results.", len(query), len(results))
        return results

    # ──────────────────────── Prompt Injection ────────────────────────────────

    def build_context_block(self, results: List[SearchResult]) -> str:
        """
        Formats retrieved passages into a structured Markdown block
        suitable for insertion into an LLM system prompt.

        Returns an empty string when *results* is empty.
        """
        if not results:
            return ""

        lines: List[str] = [self._CONTEXT_HEADER]
        for rank, res in enumerate(results, start=1):
            source = res.metadata.get("source", "unknown")
            src_type = res.metadata.get("source_type", "?")
            score_pct = int(res.score * 100)
            # Indent the passage so it reads as a block quote
            passage = textwrap.indent(res.text, prefix="  ")
            lines.append(
                f"### [{rank}] {source} ({src_type}, relevance {score_pct}%)\n"
                f"{passage}\n"
            )

        lines.append(self._CONTEXT_FOOTER)
        return "\n".join(lines)

    def augment_system_prompt(self, base_prompt: str, query: str) -> tuple[str, List[SearchResult]]:
        """
        Full pipeline in a single call:
          1. Retrieve top-k passages for *query*.
          2. Build a context block.
          3. Append the block to *base_prompt*.

        Returns:
            (augmented_system_prompt, retrieved_results)
        """
        results = self.retrieve(query)
        context_block = self.build_context_block(results)

        if context_block:
            augmented = f"{base_prompt}\n\n{context_block}"
        else:
            augmented = base_prompt

        return augmented, results
