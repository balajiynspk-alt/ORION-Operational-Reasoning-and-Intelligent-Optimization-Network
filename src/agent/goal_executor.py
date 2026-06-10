"""
src/agent/goal_executor.py
──────────────────────────────────────────────────────────────────────────────
Autonomous Goal Execution System.
Decomposes user goals, schedules tasks topologically, executes them,
and implements self-correcting error recovery.
"""

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Generator, List, Optional, Set

from src.agent.ollama_client import OllamaClient
from src.agent.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Task:
    id: str
    description: str
    tool_name: Optional[str] = None
    tool_args: dict = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    priority: int = 1
    status: TaskStatus = TaskStatus.PENDING
    retry_count: int = 0
    max_retries: int = 3
    result: Optional[str] = None
    error: Optional[str] = None


class GoalDecomposer:
    """Uses Ollama to split a user goal into a list of structured Task objects."""

    def __init__(self, ollama_client: OllamaClient, model: str = "llama3"):
        self.ollama = ollama_client
        self.model = model

    def decompose(self, goal: str) -> List[Task]:
        """Queries the LLM to yield a list of sub-tasks in JSON format."""
        prompt = (
            "Decompose the following goal into a sequence of specific tasks.\n"
            f"Goal: \"{goal}\"\n\n"
            "Return ONLY a raw JSON array matching this schema structure:\n"
            "[\n"
            "  {\n"
            "    \"id\": \"task-1\",\n"
            "    \"description\": \"description of task\",\n"
            "    \"tool_name\": \"web_scraper\",\n"
            "    \"tool_args\": {\"url\": \"https://example.com\"},\n"
            "    \"dependencies\": [],\n"
            "    \"priority\": 2\n"
            "  }\n"
            "]\n\n"
            "Available tools: web_scraper, web_browser, os_automation, none (for plain thinking/reasoning).\n"
            "Return ONLY the valid JSON block without any extra conversational text."
        )

        try:
            response = self.ollama.generate_chat_response(
                messages=[{"role": "user", "content": prompt}],
                model=self.model
            )
            # Cleanup potential LLM formatting fluff (markdown wrapper codeblocks)
            text = response.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

            parsed = json.loads(text)
            tasks = []
            for item in parsed:
                tasks.append(Task(
                    id=item.get("id"),
                    description=item.get("description"),
                    tool_name=item.get("tool_name"),
                    tool_args=item.get("tool_args", {}),
                    dependencies=item.get("dependencies", []),
                    priority=item.get("priority", 1)
                ))
            return tasks
        except Exception as exc:
            logger.error("Decomposition failed: %s. Falling back to single task.", exc)
            # Fallback to single task representing the whole goal
            return [Task(
                id="task-1",
                description=goal,
                tool_name=None,
                dependencies=[]
            )]


class TaskPlanner:
    """Validates the task graph and schedules tasks topologically."""

    @staticmethod
    def order_tasks(tasks: List[Task]) -> List[Task]:
        """
        Performs topological sort (Kahn's algorithm) while sorting by priority.
        Raises ValueError if a circular dependency is detected.
        """
        task_map: Dict[str, Task] = {t.id: t for t in tasks}
        
        # Calculate in-degrees
        in_degree: Dict[str, int] = {t.id: 0 for t in tasks}
        adj: Dict[str, List[str]] = {t.id: [] for t in tasks}

        for t in tasks:
            for dep in t.dependencies:
                if dep in task_map:
                    adj[dep].append(t.id)
                    in_degree[t.id] += 1

        # Run sorting
        # Find all nodes with in-degree 0
        queue = [t for t in tasks if in_degree[t.id] == 0]
        # Sort queue by priority (descending), then alphabetically by ID
        queue.sort(key=lambda t: (-t.priority, t.id))

        ordered: List[Task] = []
        while queue:
            curr = queue.pop(0)
            ordered.append(curr)

            for neighbor in adj[curr.id]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(task_map[neighbor])
            # Re-sort queue
            queue.sort(key=lambda t: (-t.priority, t.id))

        if len(ordered) != len(tasks):
            raise ValueError("Circular dependency detected in tasks graph.")

        return ordered


class TaskExecutionEngine:
    """Executes scheduled tasks using tools or LLM fallback."""

    def __init__(self, registry: ToolRegistry, ollama_client: OllamaClient, model: str = "llama3"):
        self.registry = registry
        self.ollama = ollama_client
        self.model = model

    def execute_task(self, task: Task, context_results: Dict[str, str]) -> str:
        """Executes a single task."""
        logger.info("Executing task %s: %s", task.id, task.description)
        task.status = TaskStatus.RUNNING

        # 1. Resolve arguments if they depend on prior results
        resolved_args = self._resolve_args(task.tool_args, context_results)

        # 2. Invoke tool if registered
        if task.tool_name and self.registry.has_tool(task.tool_name):
            try:
                tool = self.registry.get_tool(task.tool_name)
                res = tool.execute(**resolved_args)
                if res.success:
                    task.status = TaskStatus.COMPLETED
                    task.result = str(res.data)
                    return task.result
                else:
                    raise RuntimeError(res.error)
            except Exception as exc:
                task.status = TaskStatus.FAILED
                task.error = str(exc)
                raise exc

        # 3. Fallback to LLM reasoning
        try:
            context_prompt = "\n".join([f"Result of {tid}: {res}" for tid, res in context_results.items()])
            prompt = (
                f"You are executing a sub-task for a larger goal.\n"
                f"Task: {task.description}\n"
                f"Prior Context Results:\n{context_prompt}\n\n"
                "Explain the outcome or generate the result for this task."
            )
            response = self.ollama.generate_chat_response(
                messages=[{"role": "user", "content": prompt}],
                model=self.model
            )
            task.status = TaskStatus.COMPLETED
            task.result = response.strip()
            return task.result
        except Exception as exc:
            task.status = TaskStatus.FAILED
            task.error = str(exc)
            raise exc

    def _resolve_args(self, args: dict, context_results: Dict[str, str]) -> dict:
        """Replaces placeholders like '{{task-1.result}}' with the actual result of prior tasks."""
        resolved = {}
        for k, v in args.items():
            if isinstance(v, str):
                temp = v
                for tid, res in context_results.items():
                    placeholder = f"{{{{{tid}.result}}}}"
                    if placeholder in temp:
                        temp = temp.replace(placeholder, res)
                resolved[k] = temp
            else:
                resolved[k] = v
        return resolved


class GoalExecutor:
    """Orchestrates goal decomposition, scheduling, priority loops, and self-correcting error recovery."""

    def __init__(self, registry: ToolRegistry, ollama_client: OllamaClient, model: str = "llama3"):
        self.decomposer = GoalDecomposer(ollama_client, model)
        self.engine = TaskExecutionEngine(registry, ollama_client, model)
        self.ollama = ollama_client
        self.model = model

    def run_goal_stream(self, goal: str) -> Generator[str, None, None]:
        """Runs the goal end-to-end and yields execution step logs in real time."""
        yield f"Decomposing goal: \"{goal}\"...\n"
        tasks = self.decomposer.decompose(goal)
        yield f"Decomposed into {len(tasks)} tasks.\n"

        try:
            ordered_tasks = TaskPlanner.order_tasks(tasks)
        except ValueError as exc:
            yield f"Planning Error: {exc}\n"
            return

        context_results: Dict[str, str] = {}
        failed_tasks: Set[str] = set()

        for idx, task in enumerate(ordered_tasks):
            yield f"\n[Step {idx+1}/{len(ordered_tasks)}] Task {task.id}: {task.description}\n"
            
            # Check dependencies
            unsatisfied = [dep for dep in task.dependencies if dep not in context_results]
            if unsatisfied:
                yield f"  Dependency check failed. Missing: {unsatisfied}. Skipping.\n"
                task.status = TaskStatus.FAILED
                task.error = "Unsatisfied dependencies"
                continue

            success = False
            while task.retry_count < task.max_retries and not success:
                try:
                    result = self.engine.execute_task(task, context_results)
                    context_results[task.id] = result
                    success = True
                    yield f"  Task Completed successfully.\n"
                    # Truncate output log for neatness
                    snippet = result[:200] + "..." if len(result) > 200 else result
                    yield f"  Output: {snippet}\n"
                except Exception as exc:
                    task.retry_count += 1
                    yield f"  Task Failed: {exc}. Retry {task.retry_count}/{task.max_retries}...\n"
                    if task.retry_count >= task.max_retries:
                        yield f"  Self-Repairing Graph via LLM...\n"
                        self._repair_failed_task(task, exc, context_results)
                        # Retry once more with repaired task configuration
                        try:
                            result = self.engine.execute_task(task, context_results)
                            context_results[task.id] = result
                            success = True
                            yield f"  Task Repaired and Completed successfully.\n"
                        except Exception as repair_exc:
                            yield f"  Self-repair failed: {repair_exc}. Halting execution.\n"
                            task.status = TaskStatus.FAILED
                            return

    def _repair_failed_task(self, task: Task, error: Exception, context_results: Dict[str, str]) -> None:
        """Asks the LLM to rewrite the task description or arguments to recover from the error."""
        logger.info("Self-repairing task %s due to error: %s", task.id, error)
        
        context_prompt = "\n".join([f"Result of {tid}: {res}" for tid, res in context_results.items()])
        prompt = (
            "You are an AI Self-Repair Engine.\n"
            f"A sub-task failed during execution. Task: \"{task.description}\"\n"
            f"Error details: {error}\n"
            f"Context Results:\n{context_prompt}\n\n"
            "Format a repaired description and tool_args to solve the task differently.\n"
            "Return ONLY a JSON block matching this structure:\n"
            "{\n"
            "  \"description\": \"new description\",\n"
            "  \"tool_args\": {}\n"
            "}"
        )

        try:
            response = self.ollama.generate_chat_response(
                messages=[{"role": "user", "content": prompt}],
                model=self.model
            )
            text = response.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

            parsed = json.loads(text)
            task.description = parsed.get("description", task.description)
            task.tool_args = parsed.get("tool_args", task.tool_args)
            # Reset retry count for the repaired configuration
            task.retry_count = 0
            logger.info("Task %s successfully repaired.", task.id)
        except Exception as exc:
            logger.warning("Self-repair call failed: %s", exc)
