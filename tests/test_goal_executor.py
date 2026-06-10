"""
tests/test_goal_executor.py — Unit tests for the Goal Execution System.
"""

import unittest
from unittest.mock import MagicMock, patch

from src.agent.goal_executor import GoalDecomposer, GoalExecutor, Task, TaskPlanner, TaskStatus
from src.tools.base import ToolResult


class TestTaskPlanner(unittest.TestCase):

    def test_topological_sort_with_priority(self):
        """Verifies that tasks are scheduled by dependencies first, then priority."""
        tasks = [
            Task(id="task-1", description="A", dependencies=[]),
            # task-2 depends on task-1
            Task(id="task-2", description="B", dependencies=["task-1"], priority=5),
            # task-3 depends on task-1, but has lower priority than task-2
            Task(id="task-3", description="C", dependencies=["task-1"], priority=2),
            # task-4 has no dependencies, priority 10 (should run very first)
            Task(id="task-4", description="D", dependencies=[], priority=10),
        ]

        ordered = TaskPlanner.order_tasks(tasks)
        ids = [t.id for t in ordered]
        
        # task-4 has no dependencies and highest priority -> goes first
        self.assertEqual(ids[0], "task-4")
        # task-1 must execute before task-2 and task-3
        self.assertEqual(ids[1], "task-1")
        # task-2 has higher priority than task-3 -> goes next
        self.assertEqual(ids[2], "task-2")
        self.assertEqual(ids[3], "task-3")

    def test_circular_dependency_raises_value_error(self):
        """Checks that circular dependencies trigger ValueError."""
        tasks = [
            Task(id="task-1", description="A", dependencies=["task-2"]),
            Task(id="task-2", description="B", dependencies=["task-1"]),
        ]
        with self.assertRaises(ValueError):
            TaskPlanner.order_tasks(tasks)


class TestGoalExecution(unittest.TestCase):

    def setUp(self):
        self.mock_registry = MagicMock()
        self.mock_ollama = MagicMock()
        self.mock_ollama.default_model = "llama3"
        self.executor = GoalExecutor(
            registry=self.mock_registry,
            ollama_client=self.mock_ollama
        )

    def test_argument_resolution(self):
        """Verifies placeholders in arguments are resolved using parent outputs."""
        task = Task(
            id="task-2",
            description="Run second",
            tool_name="test_tool",
            tool_args={"query": "Summary of {{task-1.result}}"}
        )
        context = {"task-1": "Wikipedia Artificial Intelligence text"}

        resolved = self.executor.engine._resolve_args(task.tool_args, context)
        self.assertEqual(resolved["query"], "Summary of Wikipedia Artificial Intelligence text")

    def test_execution_with_registered_tool(self):
        """Checks tool invocation and status updating."""
        # Register a mock tool
        mock_tool = MagicMock()
        mock_tool.execute.return_value = ToolResult(success=True, data="Scraped text outcome")
        self.mock_registry.has_tool.return_value = True
        self.mock_registry.get_tool.return_value = mock_tool

        task = Task(
            id="task-1",
            description="Scrape site",
            tool_name="web_scraper",
            tool_args={"url": "https://example.com"}
        )

        res = self.executor.engine.execute_task(task, {})
        self.assertEqual(res, "Scraped text outcome")
        self.assertEqual(task.status, TaskStatus.COMPLETED)
        self.assertEqual(task.result, "Scraped text outcome")
        mock_tool.execute.assert_called_once_with(url="https://example.com")

    @patch("src.agent.goal_executor.GoalDecomposer.decompose")
    def test_goal_executor_runs_loop_and_yields(self, mock_decompose):
        """Checks the entire stream execution workflow yields status updates."""
        mock_decompose.return_value = [
            Task(id="t-1", description="Query data", tool_name="web_scraper", tool_args={"q": "AI"}),
        ]
        
        # Mock tool success
        mock_tool = MagicMock()
        mock_tool.execute.return_value = ToolResult(success=True, data="Final Text")
        self.mock_registry.has_tool.return_value = True
        self.mock_registry.get_tool.return_value = mock_tool

        logs = list(self.executor.run_goal_stream("Research AI"))
        
        # Verify log flow
        self.assertTrue(any("Decomposing goal" in log for log in logs))
        self.assertTrue(any("Task Completed successfully" in log for log in logs))
        self.assertTrue(any("Final Text" in log for log in logs))


if __name__ == "__main__":
    unittest.main()
