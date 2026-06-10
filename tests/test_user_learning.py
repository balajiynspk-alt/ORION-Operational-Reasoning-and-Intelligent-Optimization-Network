"""
tests/test_user_learning.py — Unit tests for the User Learning Engine.
"""

import os
import tempfile
import time
import unittest
from unittest.mock import MagicMock

from src.agent.user_learning import PreferenceType, UserLearningEngine


class TestUserLearningEngine(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_assistant.db")
        self.engine = UserLearningEngine(db_path=self.db_path)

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

    def test_record_interaction(self):
        """Verifies database recording and retrieval."""
        self.engine.record_interaction(
            pref_type=PreferenceType.COMMAND,
            value="git status",
            context={"project": "orion"}
        )
        recs = self.engine.get_recommendations(PreferenceType.COMMAND)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0][0], "git status")

    def test_adaptive_scoring_recency_and_context(self):
        """Checks context boost matches and recency decay factors."""
        # 1. Record an interaction yesterday with context A
        yesterday = time.time() - 86400
        with unittest.mock.patch("time.time", return_value=yesterday):
            self.engine.record_interaction(
                PreferenceType.WEBSITE,
                "https://stackoverflow.com",
                {"time_of_day": "morning"}
            )
            
        # 2. Record an interaction just now with context B
        now = time.time()
        with unittest.mock.patch("time.time", return_value=now):
            self.engine.record_interaction(
                PreferenceType.WEBSITE,
                "https://github.com",
                {"time_of_day": "evening"}
            )

        # Retrieve recommendations for current context matching B (evening)
        recs = self.engine.get_recommendations(
            PreferenceType.WEBSITE,
            current_context={"time_of_day": "evening"}
        )
        
        # GitHub has both recency and context match -> should score significantly higher than StackOverflow
        self.assertEqual(recs[0][0], "https://github.com")

    def test_sync_to_long_term_memory(self):
        """Verifies frequent preferences are synced to MemoryManager."""
        mock_memory_manager = MagicMock()
        mock_memory_manager.retrieve_relevant_memories.return_value = [] # no duplicates

        # Record a command 3 times to trigger consolidation threshold
        for _ in range(3):
            self.engine.record_interaction(PreferenceType.COMMAND, "python run.py")

        sync_count = self.engine.sync_to_long_term_memory(mock_memory_manager, min_frequency=3)
        self.assertEqual(sync_count, 1)
        
        # Check correct format was sent
        expected_statement = "User frequently executes terminal command: 'python run.py'."
        mock_memory_manager.store_memory.assert_called_once_with(
            category="preference",
            content=expected_statement,
            metadata=unittest.mock.ANY
        )


if __name__ == "__main__":
    unittest.main()
