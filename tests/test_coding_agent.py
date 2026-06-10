"""
tests/test_coding_agent.py — Unit tests for the Coding Agent.
"""

import unittest
from unittest.mock import MagicMock

from src.agent.coding_agent import CodingAgent
from src.tools.base import ToolResult


class TestCodingAgent(unittest.TestCase):

    def setUp(self):
        self.mock_ollama = MagicMock()
        self.mock_ollama.default_model = "llama3"
        self.agent = CodingAgent(ollama_client=self.mock_ollama)

    def test_tool_name_and_conformance(self):
        self.assertEqual(self.agent.name, "coding_agent")
        self.assertIn("Python, Java, C, and C++", self.agent.description)
        schema = self.agent.args_schema
        self.assertIn("action", schema["required"])

    def test_generate_action(self):
        self.mock_ollama.generate_chat_response.return_value = "def add(a, b): return a + b"
        
        res = self.agent.execute(
            action="generate",
            language="python",
            prompt="Write an addition function."
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "def add(a, b): return a + b")
        
        # Verify correct system guidelines are passed
        self.mock_ollama.generate_chat_response.assert_called_once()
        args, kwargs = self.mock_ollama.generate_chat_response.call_args
        messages = kwargs["messages"]
        self.assertIn("writing PYTHON code", messages[0]["content"])
        self.assertEqual(messages[1]["content"], "Write an addition function.")

    def test_debug_action(self):
        self.mock_ollama.generate_chat_response.return_value = "int x = 10;"
        
        res = self.agent.execute(
            action="debug",
            language="c++",
            code="int x = '10';",
            error_message="conversion error"
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "int x = 10;")
        
        args, kwargs = self.mock_ollama.generate_chat_response.call_args
        messages = kwargs["messages"]
        self.assertIn("debugger for C++", messages[0]["content"])
        self.assertIn("conversion error", messages[1]["content"])

    def test_explain_action(self):
        self.mock_ollama.generate_chat_response.return_value = "Quick Sort partitions arrays..."
        
        res = self.agent.execute(
            action="explain",
            prompt="Quick Sort"
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "Quick Sort partitions arrays...")

    def test_solve_dsa_action(self):
        self.mock_ollama.generate_chat_response.return_value = "Optimized solution using HashMap..."
        
        res = self.agent.execute(
            action="solve_dsa",
            language="java",
            problem_statement="Two Sum"
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "Optimized solution using HashMap...")

    def test_review_action(self):
        self.mock_ollama.generate_chat_response.return_value = "Review findings: style matches, clean memory."
        
        res = self.agent.execute(
            action="review",
            language="c",
            file_contents="void process() { int* p = malloc(10); }"
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "Review findings: style matches, clean memory.")

    def test_document_action(self):
        self.mock_ollama.generate_chat_response.return_value = "/** Javadoc format */ class Run {}"
        
        res = self.agent.execute(
            action="document",
            language="java",
            code="class Run {}"
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "/** Javadoc format */ class Run {}")


if __name__ == "__main__":
    unittest.main()
