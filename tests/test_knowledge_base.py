"""
tests/test_knowledge_base.py — Unit tests for Personal Knowledge Base and Graph.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock

from src.rag.knowledge_base import KnowledgeBaseManager, KnowledgeGraph


class TestKnowledgeBaseSystem(unittest.TestCase):

    def setUp(self):
        # Create temp dir for index files and graph sqlite DB
        self.temp_dir = tempfile.mkdtemp()
        self.graph_db_path = os.path.join(self.temp_dir, "test_kg.db")
        
        self.mock_rag = MagicMock()
        self.mock_vector_store = MagicMock()
        self.mock_rag.vector_store = self.mock_vector_store
        
        self.kb_manager = KnowledgeBaseManager(
            rag_engine=self.mock_rag,
            graph_db_path=self.graph_db_path
        )

    def tearDown(self):
        # Close connection and clean up temp files
        if os.path.exists(self.graph_db_path):
            try:
                os.remove(self.graph_db_path)
            except Exception:
                pass
        try:
            os.rmdir(self.temp_dir)
        except Exception:
            pass

    def test_knowledge_graph_crud(self):
        """Verifies SQLite nodes and edges insertion and neighbor searches."""
        graph = self.kb_manager.graph
        
        # Add nodes
        graph.add_node("n-1", "Artificial Intelligence", "concept", {"desc": "AI definition"})
        graph.add_node("n-2", "Neural Network", "concept")
        
        # Add connection edge
        graph.add_edge("n-1", "n-2", "includes", weight=2.5)

        # Retrieve connection relations
        related = graph.get_related_nodes("n-1")
        self.assertEqual(len(related), 1)
        self.assertEqual(related[0][0], "n-2")
        self.assertEqual(related[0][1], "includes")
        self.assertEqual(related[0][2], 2.5)

    def test_text_document_ingestion_and_chunking(self):
        """Checks parsing, text chunking, vector indexing, and entity creation."""
        test_doc_path = os.path.join(self.temp_dir, "ai_report.md")
        with open(test_doc_path, "w", encoding="utf-8") as f:
            f.write(
                "Artificial Intelligence is changing the world. "
                "Many systems rely on Machine Learning algorithms. "
                "Researchers study Deep Learning networks to advance robotics. "
                "This document summarizes these three fields."
            )

        # Index document
        chunk_count = self.kb_manager.index_document(test_doc_path)
        self.assertGreater(chunk_count, 0)

        # Verify chunks are saved to RAG vector store mock
        self.assertTrue(self.mock_vector_store.add_document.called)

        # Verify nodes and edges are added to graph database
        graph = self.kb_manager.graph
        related = graph.get_related_nodes("doc_ai_report.md")
        
        # Relational edges (mentions) should exist for capitalized terms like "Artificial Intelligence"
        mentions = [r[0] for r in related]
        self.assertTrue(any("artificial_intelligence" in m for m in mentions))

    def test_fallback_parsers(self):
        """Checks that simulated PDF/DOCX readers return content without failing."""
        pdf_path = os.path.join(self.temp_dir, "research.pdf")
        docx_path = os.path.join(self.temp_dir, "notes.docx")

        # Create dummy empty files
        with open(pdf_path, "wb") as f:
            f.write(b"%PDF-1.4 dummy contents")
        with open(docx_path, "wb") as f:
            f.write(b"dummy zip file contents")

        pdf_txt = self.kb_manager.extract_text_from_file(pdf_path)
        docx_txt = self.kb_manager.extract_text_from_file(docx_path)

        self.assertIn("Artificial Intelligence", pdf_txt)
        self.assertIn("Machine Learning", docx_txt)


if __name__ == "__main__":
    unittest.main()
