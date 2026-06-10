"""
src/agent/self_improvement.py
──────────────────────────────────────────────────────────────────────────────
Self-Improvement Engine.
Tracks task outcomes, automatically refines prompt templates based on historical
failures using the LLM, and provides execution performance analytics.
"""

import json
import logging
import sqlite3
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class SelfImprovementEngine:
    """Logs task execution metrics, applies LLM self-optimization, and provides reports."""

    def __init__(self, db_path: str = "data/assistant.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        """Initializes tables for tracking executions and prompt refinements."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS task_executions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    task_description TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    error_message TEXT,
                    duration REAL NOT NULL,
                    timestamp REAL NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS prompt_optimizations (
                    tool_name TEXT PRIMARY KEY,
                    optimized_prompt TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            conn.commit()

    def log_execution(
        self,
        task_id: str,
        goal: str,
        task_description: str,
        tool_name: str,
        success: bool,
        error_message: Optional[str] = None,
        duration: float = 0.0
    ) -> None:
        """Saves a task run outcome to SQLite database."""
        now = time.time()
        success_int = 1 if success else 0
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO task_executions (task_id, goal, task_description, tool_name, success, error_message, duration, timestamp) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (task_id, goal, task_description, tool_name, success_int, error_message, duration, now)
            )
            conn.commit()
            logger.info("Logged task execution: tool=%s, success=%s", tool_name, success)

    def get_optimized_prompt(self, tool_name: str, default_prompt: str) -> str:
        """Retrieves the latest LLM-optimized prompt instruction for a tool."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT optimized_prompt FROM prompt_optimizations WHERE tool_name = ?",
                (tool_name,)
            )
            row = cursor.fetchone()
        return row[0] if row else default_prompt

    def optimize_prompts(self, ollama_client: Any, model: str = "llama3") -> int:
        """
        Scans recent failures in task_executions. For each tool that failed,
        queries the LLM to rewrite system instructions/prompts to avoid similar errors.
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Find tools that failed in the last 20 runs
            cursor.execute(
                "SELECT tool_name, error_message, task_description FROM task_executions "
                "WHERE success = 0 ORDER BY timestamp DESC LIMIT 20"
            )
            failures = cursor.fetchall()

        if not failures:
            logger.info("No recent failures detected to optimize.")
            return 0

        # Group failures by tool
        grouped_failures: Dict[str, List[Dict[str, str]]] = {}
        for tool, err, desc in failures:
            grouped_failures.setdefault(tool, []).append({"error": err or "Unknown", "task": desc})

        optimized_count = 0
        for tool, cases in grouped_failures.items():
            cases_str = json.dumps(cases, indent=2)
            
            system_prompt = (
                "You are an AI Meta-Optimizer. Your job is to analyze task failure cases for a specific tool "
                "and optimize its instructions/prompt to prevent these failures in future runs."
            )
            user_prompt = (
                f"Tool Name: {tool}\n\n"
                f"Recent Failures:\n{cases_str}\n\n"
                "Please output a new set of system instructions and guidelines for this tool. "
                "Address the errors directly and suggest safety/validation checks. Output ONLY the optimized prompt text."
            )

            try:
                response = ollama_client.generate_chat_response(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    model=model
                )
                
                # Write to DB
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        "INSERT OR REPLACE INTO prompt_optimizations (tool_name, optimized_prompt, updated_at) VALUES (?, ?, ?)",
                        (tool, response.strip(), time.time())
                    )
                    conn.commit()
                optimized_count += 1
                logger.info("Optimized prompt instructions for tool '%s'.", tool)
            except Exception as exc:
                logger.error("Failed to optimize prompt for tool '%s': %s", tool, exc)

        return optimized_count

    def generate_performance_report(self) -> Dict[str, Any]:
        """Calculates success rates, average duration, and failure distributions."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # 1. Total executions
            cursor.execute("SELECT COUNT(*), SUM(success) FROM task_executions")
            total, successful = cursor.fetchone()
            total = total or 0
            successful = successful or 0
            success_rate = (successful / total) * 100.0 if total > 0 else 0.0

            # 2. Performance per tool
            cursor.execute(
                "SELECT tool_name, COUNT(*), SUM(success), AVG(duration) FROM task_executions GROUP BY tool_name"
            )
            tool_rows = cursor.fetchall()
            
            tool_stats = {}
            for tool, cnt, succ, avg_dur in tool_rows:
                succ = succ or 0
                tool_stats[tool] = {
                    "total_runs": cnt,
                    "success_rate": (succ / cnt) * 100.0,
                    "avg_duration_seconds": float(avg_dur or 0.0)
                }

        return {
            "total_runs": total,
            "success_rate": success_rate,
            "tool_statistics": tool_stats
        }
