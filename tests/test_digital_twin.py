"""
tests/test_digital_twin.py — Unit tests for the User Digital Twin.
"""

import os
import tempfile
import unittest

from src.agent.digital_twin import UserDigitalTwin


class TestUserDigitalTwin(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_assistant.db")
        self.twin = UserDigitalTwin(db_path=self.db_path)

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

    def test_record_and_predict_transitions(self):
        """Verifies state transition recording and probability outputs."""
        # Record transitions:
        # git status -> git pull (2 times)
        # git status -> pytest (1 time)
        self.twin.record_transition("git status", "git pull")
        self.twin.record_transition("git status", "git pull")
        self.twin.record_transition("git status", "pytest")

        predictions = self.twin.predict_next_actions("git status")
        self.assertEqual(len(predictions), 2)
        
        # git pull should have 2/3 probability
        self.assertEqual(predictions[0][0], "git pull")
        self.assertAlmostEqual(predictions[0][1], 2.0 / 3.0)

        # pytest should have 1/3 probability
        self.assertEqual(predictions[1][0], "pytest")
        self.assertAlmostEqual(predictions[1][1], 1.0 / 3.0)

    def test_safety_patterns_filtering(self):
        """Checks that destructive or leaking commands are blocked by twin."""
        self.assertTrue(self.twin.is_safe("git status"))
        self.assertTrue(self.twin.is_safe("python run_tests.py"))

        # Block root delete command
        self.assertFalse(self.twin.is_safe("rm -rf /"))
        self.assertFalse(self.twin.is_safe("sudo rm -rf /home"))

        # Block database drop
        self.assertFalse(self.twin.is_safe("DROP DATABASE users;"))

        # Block secret/token upload suggestions
        self.assertFalse(self.twin.is_safe("upload my_github_token.txt"))

    def test_suggest_tasks(self):
        """Checks that suggestions list merges transitions and habits."""
        self.twin.record_habit("website", "https://github.com")
        self.twin.record_habit("website", "https://stackoverflow.com")

        # Record one transition
        self.twin.record_transition("code app.py", "pytest")

        # Propose suggestions
        suggestions = self.twin.suggest_tasks(current_action="code app.py", limit=3)
        self.assertEqual(len(suggestions), 3)
        
        # First suggestion is the transition prediction
        self.assertEqual(suggestions[0], "pytest")
        
        # Remaining suggestions are filled by habits
        self.assertIn("https://github.com", suggestions)
        self.assertIn("https://stackoverflow.com", suggestions)


if __name__ == "__main__":
    unittest.main()
