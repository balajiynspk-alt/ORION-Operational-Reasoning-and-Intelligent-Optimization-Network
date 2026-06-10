"""
src/rag/vector_store.py
──────────────────────────────────────────────────────────────────────────────
ChromaDB-backed persistent vector store.

Responsibilities:
  • Maintain a persistent ChromaDB collection on disk (data/chroma/).
  • Expose upsert / delete / similarity-search operations.
  • Store rich metadata alongside each embedding so callers can filter
    by source type (e.g. 'document', 'memory', 'chat') without a
    separate database round-trip.
  • Return structured SearchResult objects rather than raw dicts.
"""

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

# ──────────────────────────── Data classes ────────────────────────────────────

@dataclass
class Document:
    """
    A unit of text to be embedded and stored in the vector store.

    Attributes:
        text:     Raw text content to embed and index.
        metadata: Arbitrary key-value pairs stored alongside the embedding.
                  Recommended keys: 'source', 'source_type', 'category'.
        doc_id:   Optional stable identifier. Auto-generated (UUID4) if absent.
    """
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    doc_id: Optional[str] = None

    def __post_init__(self):
        if not self.doc_id:
            self.doc_id = str(uuid.uuid4())


@dataclass
class SearchResult:
    """A single result returned from a similarity query."""
    doc_id: str
    text: str
    metadata: Dict[str, Any]
    distance: float          # Smaller = more similar (L2) or higher cosine sim
    score: float             # Normalised relevance score in [0, 1]


# ──────────────────────────── VectorStore ────────────────────────────────────

class VectorStore:
    """
    Persistent ChromaDB vector store.

    Uses cosine similarity distance (inner-product on L2-normalised vectors)
    which is equivalent to cosine similarity when embeddings are unit-length.

    Args:
        persist_dir:     Directory where ChromaDB writes its WAL / index files.
        collection_name: Logical namespace for the embeddings collection.
    """

    def __init__(
        self,
        persist_dir: str = "data/chroma",
        collection_name: str = "assistant_knowledge",
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        # Initialise ChromaDB client in persistent mode
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        # Get or create the collection using cosine distance
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "VectorStore ready [dir=%s, collection=%s, count=%d].",
            persist_dir, collection_name, self._collection.count(),
        )

    # ──────────────────────── Write operations ────────────────────────────────

    def upsert(self, documents: List[Document], embeddings: List[List[float]]) -> None:
        """
        Inserts or updates documents in the collection.

        If a document with the same doc_id already exists it is replaced.

        Args:
            documents:  List of Document objects to store.
            embeddings: Corresponding embedding vectors (must be L2-normalised).
        """
        if len(documents) != len(embeddings):
            raise ValueError(
                f"documents ({len(documents)}) and embeddings ({len(embeddings)}) must have equal length."
            )

        ids   = [d.doc_id for d in documents]
        texts = [d.text for d in documents]
        # ChromaDB rejects empty metadata dicts — always include at least one key
        metas = [d.metadata if d.metadata else {"_empty": "true"} for d in documents]

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metas,
        )
        logger.debug("Upserted %d documents into '%s'.", len(documents), self.collection_name)

    def delete(self, doc_ids: List[str]) -> None:
        """Removes documents from the collection by their IDs."""
        self._collection.delete(ids=doc_ids)
        logger.debug("Deleted %d documents from '%s'.", len(doc_ids), self.collection_name)

    # ──────────────────────── Read / Search operations ───────────────────────

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
        score_threshold: float = 0.0,
    ) -> List[SearchResult]:
        """
        Finds the *top_k* most similar documents to *query_embedding*.

        Args:
            query_embedding: L2-normalised query vector.
            top_k:           Maximum number of results to return.
            where:           ChromaDB metadata filter dict, e.g. {'source_type': 'document'}.
            score_threshold: Minimum relevance score [0, 1]; results below are dropped.

        Returns:
            List of SearchResult sorted by descending relevance score.
        """
        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, max(self._collection.count(), 1)),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        raw = self._collection.query(**kwargs)

        results: List[SearchResult] = []
        ids        = raw.get("ids", [[]])[0]
        texts      = raw.get("documents", [[]])[0]
        metas      = raw.get("metadatas", [[]])[0]
        distances  = raw.get("distances", [[]])[0]

        for doc_id, text, meta, dist in zip(ids, texts, metas, distances):
            # ChromaDB cosine distance ∈ [0, 2]; convert to similarity score ∈ [0, 1]
            score = max(0.0, 1.0 - dist / 2.0)
            if score < score_threshold:
                continue
            results.append(SearchResult(
                doc_id=doc_id,
                text=text,
                metadata=meta or {},
                distance=dist,
                score=score,
            ))

        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def count(self) -> int:
        """Returns the total number of documents stored."""
        return self._collection.count()

    def clear(self) -> None:
        """Deletes and recreates the collection (destructive)."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning("Collection '%s' cleared.", self.collection_name)
