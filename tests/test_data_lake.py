"""
tests/test_data_lake.py — Unit tests for the Personal Data Lake.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock

from src.rag.data_lake import PersonalDataLake


class TestPersonalDataLake(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_assistant.db")
        self.lake = PersonalDataLake(db_path=self.db_path)

    def tearDown(self):
        if os.path.exists(self.db_path):
            try:
                os.remove(self.db_path)
            except Exception:
                pass
        try:
            os.rmdir(self.temp_dir)
        except Exception:
            pass

    def test_index_and_analytics(self):
        """Verifies ingestion and counts statistics tracking."""
        doc_id = self.lake.index_document("design.pdf", "AI assistant architecture specification", "pdf")
        email_id = self.lake.index_email("boss@work.com", "Project Status", "Need the code review today.")
        hist_id = self.lake.index_history("https://google.com", "Google Search")

        self.assertGreater(doc_id, 0)
        self.assertGreater(email_id, 0)
        self.assertGreater(hist_id, 0)

        stats = self.lake.generate_analytics()
        self.assertEqual(stats["documents"], 1)
        self.assertEqual(stats["emails"], 1)
        self.assertEqual(stats["browser_history"], 1)

    def test_unified_search_matches(self):
        """Verifies keyword search filters and aggregates matching items from all sources."""
        self.lake.index_document("research_paper.txt", "Methodology: Deep Q-learning reinforcement agents.", "txt")
        self.lake.index_email("colleague@work.com", "Q-learning discussion", "Let's review the policy updates.")
        self.lake.index_history("https://wikipedia.org/Q-learning", "Q-learning - Wikipedia")
        
        # Add a distractor item
        self.lake.index_document("shopping.txt", "buy eggs, bread", "txt")

        # Search for "q-learning"
        results = self.lake.unified_search("q-learning")
        
        # Should return exactly 3 matches (reinforcement agent document, email, wikipedia url)
        self.assertEqual(len(results), 3)

        sources = [r["source"] for r in results]
        self.assertIn("document", sources)
        self.assertIn("email", sources)
        self.assertIn("browser_history", sources)

    def test_extract_knowledge_flow(self):
        """Verifies Ollama extracts key entities and facts from records."""
        doc_id = self.lake.index_document("notes.md", "Orion Control Center manages agent status and logs.", "md")

        mock_ollama = MagicMock()
        mock_ollama.generate_chat_response.return_value = "Summary: Orion Control Center is a dashboard. It manages logs."

        extracted = self.lake.extract_knowledge(mock_ollama, doc_id, source="document")
        self.assertEqual(extracted, "Summary: Orion Control Center is a dashboard. It manages logs.")


if __name__ == "__main__":
    unittest.main()
