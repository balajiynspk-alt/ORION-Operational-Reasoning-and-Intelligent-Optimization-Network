"""
tests/test_self_improvement.py — Unit tests for the Self-Improvement Engine.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock

from src.agent.self_improvement import SelfImprovementEngine


class TestSelfImprovementEngine(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_assistant.db")
        self.engine = SelfImprovementEngine(db_path=self.db_path)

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

    def test_log_execution_and_reporting(self):
        """Verifies logging runs and reporting aggregations."""
        # Log 3 executions for a tool: 2 success, 1 failure
        self.engine.log_execution(
            task_id="t-1",
            goal="Scrape research",
            task_description="Scrape site",
            tool_name="web_scraper",
            success=True,
            duration=1.5
        )
        self.engine.log_execution(
            task_id="t-2",
            goal="Scrape research",
            task_description="Scrape site B",
            tool_name="web_scraper",
            success=True,
            duration=2.5
        )
        self.engine.log_execution(
            task_id="t-3",
            goal="Scrape research",
            task_description="Scrape site C",
            tool_name="web_scraper",
            success=False,
            error_message="HTTP 500 error",
            duration=0.5
        )

        report = self.engine.generate_performance_report()
        self.assertEqual(report["total_runs"], 3)
        self.assertAlmostEqual(report["success_rate"], 66.6666, places=2)
        
        stats = report["tool_statistics"]["web_scraper"]
        self.assertEqual(stats["total_runs"], 3)
        self.assertAlmostEqual(stats["success_rate"], 66.6666, places=2)
        self.assertAlmostEqual(stats["avg_duration_seconds"], 1.5, places=2)

    def test_prompt_optimization_loop(self):
        """Verifies failed runs prompt the LLM to rewrite instructions."""
        # 1. Log a failure
        self.engine.log_execution(
            task_id="t-4",
            goal="Automate GUI",
            task_description="Click Submit Button",
            tool_name="os_automation",
            success=False,
            error_message="Coordinate (250, 400) out of bounds",
            duration=0.8
        )

        # 2. Check default prompt is returned first
        default_p = "Standard instructions for OS Automation."
        self.assertEqual(self.engine.get_optimized_prompt("os_automation", default_p), default_p)

        # 3. Mock Ollama to return optimized text
        mock_ollama = MagicMock()
        mock_ollama.generate_chat_response.return_value = "Refined instructions: Add scaling safety checks."

        optimized_count = self.engine.optimize_prompts(mock_ollama)
        self.assertEqual(optimized_count, 1)

        # 4. Check optimized prompt is returned now
        opt_p = self.engine.get_optimized_prompt("os_automation", default_p)
        self.assertEqual(opt_p, "Refined instructions: Add scaling safety checks.")


if __name__ == "__main__":
    unittest.main()
