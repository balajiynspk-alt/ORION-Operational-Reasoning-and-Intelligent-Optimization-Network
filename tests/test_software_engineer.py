"""
tests/test_software_engineer.py — Unit tests for the Software Engineering Agent.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock

from src.agent.software_engineer import SoftwareEngineeringAgent
from src.tools.base import ToolResult


class TestSoftwareEngineeringAgent(unittest.TestCase):

    def setUp(self):
        self.mock_ollama = MagicMock()
        self.mock_ollama.default_model = "llama3"
        self.agent = SoftwareEngineeringAgent(ollama_client=self.mock_ollama)

        # Create temporary mock project folder structure
        self.temp_dir = tempfile.mkdtemp()
        self.src_dir = os.path.join(self.temp_dir, "src")
        os.makedirs(self.src_dir, exist_ok=True)
        self.app_file = os.path.join(self.src_dir, "app.py")
        
        with open(self.app_file, "w", encoding="utf-8") as f:
            f.write("def run(): print('App running')")

    def tearDown(self):
        if os.path.exists(self.app_file):
            try:
                os.remove(self.app_file)
            except Exception:
                pass
        if os.path.exists(self.src_dir):
            try:
                os.rmdir(self.src_dir)
            except Exception:
                pass
        try:
            os.rmdir(self.temp_dir)
        except Exception:
            pass

    def test_tool_name_and_conformance(self):
        self.assertEqual(self.agent.name, "swe_agent")
        self.assertIn("software engineering tasks", self.agent.description)
        schema = self.agent.args_schema
        self.assertIn("action", schema["required"])

    def test_analyze_repo_action(self):
        self.mock_ollama.generate_chat_response.return_value = "Repo Analysis: Modular structure with app.py entrypoint."
        
        res = self.agent.execute(
            action="analyze_repo",
            repo_path=self.temp_dir
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "Repo Analysis: Modular structure with app.py entrypoint.")
        
        # Verify correct system guidelines are passed
        self.mock_ollama.generate_chat_response.assert_called_once()
        args, kwargs = self.mock_ollama.generate_chat_response.call_args
        messages = kwargs["messages"]
        self.assertIn("Software Architect", messages[0]["content"])
        self.assertIn("📄 app.py", messages[1]["content"])

    def test_generate_code_action(self):
        self.mock_ollama.generate_chat_response.return_value = "class DatabaseConnection:"
        
        res = self.agent.execute(
            action="generate_code",
            prompt="Write a DB connection class."
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "class DatabaseConnection:")

    def test_refactor_code_action(self):
        self.mock_ollama.generate_chat_response.return_value = "Refactored: use list comprehension."
        
        res = self.agent.execute(
            action="refactor_code",
            code="out = []\nfor x in data:\n    out.append(x * 2)"
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "Refactored: use list comprehension.")

    def test_create_tests_action(self):
        self.mock_ollama.generate_chat_response.return_value = "import unittest\nclass TestApp"
        
        res = self.agent.execute(
            action="create_tests",
            code="def run(): pass"
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "import unittest\nclass TestApp")

    def test_generate_docs_action(self):
        self.mock_ollama.generate_chat_response.return_value = "API Manual: run() launches main event loop."
        
        res = self.agent.execute(
            action="generate_docs",
            code="def run(): pass"
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "API Manual: run() launches main event loop.")

    def test_review_pr_action(self):
        self.mock_ollama.generate_chat_response.return_value = "PR Review: line 5 misses security bounds check."
        
        res = self.agent.execute(
            action="review_pr",
            diff_content="diff --git a/app.py b/app.py\n+ print(input())"
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "PR Review: line 5 misses security bounds check.")


if __name__ == "__main__":
    unittest.main()
