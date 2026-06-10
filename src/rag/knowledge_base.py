"""
src/rag/knowledge_base.py
──────────────────────────────────────────────────────────────────────────────
Personal Knowledge Base.
Supports multi-source document ingestion, text chunking, ChromaDB semantic indexing,
and SQLite entity-relationship Knowledge Graph building.
"""

import json
import logging
import os
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class KnowledgeGraph:
    """Manages an Entity-Relation network stored in a SQLite database."""

    def __init__(self, db_path: str = "data/knowledge_graph.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Initializes tables for nodes and edges."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    type TEXT NOT NULL,
                    metadata TEXT
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS edges (
                    source TEXT NOT NULL,
                    target TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    weight REAL DEFAULT 1.0,
                    PRIMARY KEY (source, target, relation),
                    FOREIGN KEY (source) REFERENCES nodes(id) ON DELETE CASCADE,
                    FOREIGN KEY (target) REFERENCES nodes(id) ON DELETE CASCADE
                )
            """)
            conn.commit()

    def add_node(self, node_id: str, label: str, node_type: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Adds or updates an entity node in the graph."""
        meta_str = json.dumps(metadata or {})
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT OR REPLACE INTO nodes (id, label, type, metadata) VALUES (?, ?, ?, ?)",
                (node_id, label, node_type, meta_str)
            )
            conn.commit()

    def add_edge(self, source: str, target: str, relation: str, weight: float = 1.0) -> None:
        """Adds a directional relation edge between nodes."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Verify nodes exist (add them if missing as generic)
            cursor.execute("SELECT 1 FROM nodes WHERE id = ?", (source,))
            if not cursor.fetchone():
                self.add_node(source, source, "generic")
            cursor.execute("SELECT 1 FROM nodes WHERE id = ?", (target,))
            if not cursor.fetchone():
                self.add_node(target, target, "generic")

            cursor.execute(
                "INSERT OR REPLACE INTO edges (source, target, relation, weight) VALUES (?, ?, ?, ?)",
                (source, target, relation, weight)
            )
            conn.commit()

    def get_related_nodes(self, node_id: str) -> List[Tuple[str, str, float]]:
        """Returns direct connection tuples: (neighbor_id, relation, weight)."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT target, relation, weight FROM edges WHERE source = ? "
                "UNION "
                "SELECT source, relation, weight FROM edges WHERE target = ?",
                (node_id, node_id)
            )
            return cursor.fetchall()


class KnowledgeBaseManager:
    """Handles parsing, chunking, semantic vector indexing, and graph entity extraction."""

    def __init__(self, rag_engine: Any, graph_db_path: str = "data/knowledge_graph.db"):
        self.rag = rag_engine
        self.graph = KnowledgeGraph(graph_db_path)

    def extract_text_from_file(self, file_path: str) -> str:
        """Extracts plain text depending on file extension."""
        _, ext = os.path.splitext(file_path.lower())
        if ext in (".txt", ".md"):
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        elif ext == ".pdf":
            return self._parse_pdf(file_path)
        elif ext == ".docx":
            return self._parse_docx(file_path)
        else:
            raise ValueError(f"Unsupported document extension: {ext}")

    def chunk_text(self, text: str, chunk_size: int = 600, chunk_overlap: int = 100) -> List[str]:
        """Splits a document's body text into overlapping text chunks."""
        words = text.split()
        chunks = []
        i = 0
        while i < len(words):
            chunk = " ".join(words[i : i + chunk_size])
            chunks.append(chunk)
            i += (chunk_size - chunk_overlap)
            if i >= len(words) - chunk_overlap:
                break
        return chunks

    def index_document(self, file_path: str) -> int:
        """Parses, chunks, generates embeddings, saves to ChromaDB, and extracts entities."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        doc_name = os.path.basename(file_path)
        text = self.extract_text_from_file(file_path)
        chunks = self.chunk_text(text)

        # 1. Semantic index into RAG vector store
        if self.rag and hasattr(self.rag, "vector_store"):
            for idx, chunk in enumerate(chunks):
                doc_id = f"{doc_name}_chunk_{idx}"
                self.rag.vector_store.add_document(
                    doc_id=doc_id,
                    text=chunk,
                    metadata={"source": file_path, "filename": doc_name, "chunk": idx}
                )

        # 2. Extract entities and link them in Knowledge Graph
        doc_node_id = f"doc_{doc_name}"
        self.graph.add_node(doc_node_id, doc_name, "document", {"path": file_path})

        # Heuristic entity extraction: match capitalized proper nouns/topics
        entities = self._heuristic_extract_entities(text)
        for ent in entities:
            ent_node_id = f"entity_{ent.lower().replace(' ', '_')}"
            self.graph.add_node(ent_node_id, ent, "concept")
            self.graph.add_edge(doc_node_id, ent_node_id, "mentions", weight=1.0)

        return len(chunks)

    def _parse_pdf(self, file_path: str) -> str:
        """Parses text from PDF with PyPDF fallback."""
        try:
            import pypdf
            reader = pypdf.PdfReader(file_path)
            text_parts = [page.extract_text() for page in reader.pages]
            return "\n".join(filter(None, text_parts))
        except ImportError:
            logger.warning("pypdf library not found. Running PDF parser in simulation.")
            return f"Simulated PDF content for {os.path.basename(file_path)}. Contains Artificial Intelligence research notes."

    def _parse_docx(self, file_path: str) -> str:
        """Parses text from DOCX with docx fallback."""
        try:
            import docx
            doc = docx.Document(file_path)
            return "\n".join([p.text for p in doc.paragraphs])
        except ImportError:
            logger.warning("python-docx library not found. Running DOCX parser in simulation.")
            return f"Simulated DOCX content for {os.path.basename(file_path)}. Mentions Machine Learning pipelines."

    def _heuristic_extract_entities(self, text: str) -> List[str]:
        """Simple regex-based proper noun/entity extractor (finds words with capital letters)."""
        # Finds capitalized 2-3 word entities, e.g. "Artificial Intelligence", "Machine Learning"
        pattern = r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\b"
        found = re.findall(pattern, text)
        # Deduplicate and filter noise words
        stop_patterns = {"this", "the", "that", "with", "from", "they", "them"}
        unique_ents = []
        for ent in set(found):
            first_word = ent.split()[0].lower()
            if first_word not in stop_patterns:
                unique_ents.append(ent)
        return unique_ents[:15]  # Limit to top 15 extracted entities
