"""
tests/test_computer_use.py — Unit tests for the Computer Use Agent.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from src.agent.computer_use import ComputerUseAgent
from src.tools.base import ToolResult


class TestComputerUseAgent(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.agent = ComputerUseAgent(screenshot_dir=self.temp_dir)

    def tearDown(self):
        # Clean screenshots directory
        if os.path.exists(self.temp_dir):
            for f in os.listdir(self.temp_dir):
                try:
                    os.remove(os.path.join(self.temp_dir, f))
                except Exception:
                    pass
            try:
                os.rmdir(self.temp_dir)
            except Exception:
                pass

    def test_tool_name_and_conformance(self):
        self.assertEqual(self.agent.name, "computer_use_agent")
        self.assertIn("Interacts directly", self.agent.description)
        schema = self.agent.args_schema
        self.assertIn("action", schema["required"])

    def test_type_text_action(self):
        res = self.agent.execute(
            action="type_text",
            text="hello computer"
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "Typed text 'hello computer' into active element.")

    def test_press_hotkey_action(self):
        res = self.agent.execute(
            action="press_hotkey",
            keys=["ctrl", "c"]
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "Pressed hotkeys: ['ctrl', 'c']")

    def test_verify_text_action(self):
        res = self.agent.execute(
            action="verify_text",
            text="Submit"
        )
        self.assertTrue(res.success)
        self.assertTrue(res.data["contains"])

    def test_click_text_action_successful_verification(self):
        # We mock capture_screen to write file and verify outcome
        with patch.object(self.agent, "_click_coordinates") as mock_click:
            res = self.agent.execute(
                action="click_text",
                text="Login",
                expected_outcome="Welcome"
            )
            self.assertTrue(res.success)
            mock_click.assert_called_once_with(400, 300)

    def test_click_text_action_failure_recovery_loop(self):
        # If _find_text_coordinates returns None, it retries and then fails
        with patch.object(self.agent, "_find_text_coordinates", return_value=None):
            res = self.agent.execute(
                action="click_text",
                text="NonexistentButton"
            )
            self.assertFalse(res.success)
            self.assertIn("Failed to find or verify", res.error)


if __name__ == "__main__":
    unittest.main()
