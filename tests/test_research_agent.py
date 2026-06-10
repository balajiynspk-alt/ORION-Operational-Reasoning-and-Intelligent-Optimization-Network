"""
tests/test_research_agent.py — Unit tests for the Research Scientist Agent.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock

from src.agent.research_agent import ResearchScientistAgent
from src.tools.base import ToolResult


class TestResearchScientistAgent(unittest.TestCase):

    def setUp(self):
        self.mock_ollama = MagicMock()
        self.mock_ollama.default_model = "llama3"
        self.agent = ResearchScientistAgent(ollama_client=self.mock_ollama)

        # Create temporary mock research papers
        self.temp_dir = tempfile.mkdtemp()
        self.paper1_path = os.path.join(self.temp_dir, "paper1.txt")
        self.paper2_path = os.path.join(self.temp_dir, "paper2.md")

        with open(self.paper1_path, "w", encoding="utf-8") as f:
            f.write("Abstract: Deep reinforcement learning solves control tasks. Contributions: New policy gradient method.")
        with open(self.paper2_path, "w", encoding="utf-8") as f:
            f.write("Title: Supervised learning benchmarks. Datasets: CIFAR-10. Contribs: New CNN convolution block.")

    def tearDown(self):
        for path in (self.paper1_path, self.paper2_path):
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception:
                    pass
        try:
            os.rmdir(self.temp_dir)
        except Exception:
            pass

    def test_tool_name_and_conformance(self):
        self.assertEqual(self.agent.name, "research_agent")
        self.assertIn("academic research tasks", self.agent.description)
        schema = self.agent.args_schema
        self.assertIn("action", schema["required"])

    def test_summarize_action(self):
        self.mock_ollama.generate_chat_response.return_value = "Summary: Focuses on reinforcement policy algorithms."
        
        res = self.agent.execute(
            action="summarize",
            paper_paths=[self.paper1_path]
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "Summary: Focuses on reinforcement policy algorithms.")
        
        # Verify correct system guidelines are passed
        self.mock_ollama.generate_chat_response.assert_called_once()
        args, kwargs = self.mock_ollama.generate_chat_response.call_args
        messages = kwargs["messages"]
        self.assertIn("Senior Research Scientist", messages[0]["content"])
        self.assertIn("Abstract: Deep reinforcement", messages[1]["content"])

    def test_compare_action(self):
        self.mock_ollama.generate_chat_response.return_value = "Comparison: Paper 1 uses RL, Paper 2 uses CNNs."
        
        res = self.agent.execute(
            action="compare",
            paper_paths=[self.paper1_path, self.paper2_path]
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "Comparison: Paper 1 uses RL, Paper 2 uses CNNs.")

    def test_extract_methodology_action(self):
        self.mock_ollama.generate_chat_response.return_value = "Methodology: Policy network with Adam optimizer."
        
        res = self.agent.execute(
            action="extract_methodology",
            paper_paths=[self.paper1_path],
            focus_area="optimizers and networks"
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "Methodology: Policy network with Adam optimizer.")

    def test_literature_review_action(self):
        self.mock_ollama.generate_chat_response.return_value = "Literature Review: Explains evolution from CNNs to RL."
        
        res = self.agent.execute(
            action="literature_review",
            paper_paths=[self.paper1_path, self.paper2_path]
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data, "Literature Review: Explains evolution from CNNs to RL.")


if __name__ == "__main__":
    unittest.main()
