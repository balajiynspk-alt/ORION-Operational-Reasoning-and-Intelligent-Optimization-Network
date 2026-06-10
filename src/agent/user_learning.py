"""
src/agent/user_learning.py
──────────────────────────────────────────────────────────────────────────────
User Learning Engine.
Analyzes interaction patterns, weights them by recency/context,
and saves consolidated facts into Long-Term Memory (SQLite).
"""

import json
import logging
import math
import sqlite3
import time
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class PreferenceType(str, Enum):
    COMMAND = "command"
    WEBSITE = "website"
    CODING = "coding"
    ROUTINE = "routine"


class UserLearningEngine:
    """Logs user actions, calculates adaptive recommendations, and integrates with LTM."""

    def __init__(self, db_path: str = "data/assistant.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        """Creates the user interactions table if it does not exist."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pref_type TEXT NOT NULL,
                    value TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    context TEXT NOT NULL
                )
            """)
            conn.commit()

    def record_interaction(self, pref_type: PreferenceType, value: str, context: Optional[Dict[str, Any]] = None) -> None:
        """Records a user interaction with associated context."""
        ctx_str = json.dumps(context or {})
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO user_interactions (pref_type, value, timestamp, context) VALUES (?, ?, ?, ?)",
                (pref_type.value, value.strip(), now, ctx_str)
            )
            conn.commit()
            logger.info("Recorded user interaction: type=%s, value=%s", pref_type, value)

    def get_recommendations(
        self,
        pref_type: PreferenceType,
        current_context: Optional[Dict[str, Any]] = None,
        limit: int = 5,
        decay_constant: float = 0.0001,  # lambda for exponential decay
        context_boost: float = 0.5       # alpha weight boost
    ) -> List[Tuple[str, float]]:
        """
        Calculates recommended items sorted by calculated adaptive score.
        Score = sum(e^(-lambda * delta_t) * (1 + alpha * context_similarity))
        """
        curr_ctx = current_context or {}
        now = time.time()

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT value, timestamp, context FROM user_interactions WHERE pref_type = ?",
                (pref_type.value,)
            )
            rows = cursor.fetchall()

        scores: Dict[str, float] = {}
        for value, ts, ctx_str in rows:
            delta_t = now - ts
            if delta_t < 0:
                delta_t = 0
            
            # Recency factor
            recency = math.exp(-decay_constant * delta_t)

            # Context similarity factor
            ctx = json.loads(ctx_str)
            similarity = self._calculate_context_similarity(curr_ctx, ctx)

            score = recency * (1.0 + context_boost * similarity)
            scores[value] = scores.get(value, 0.0) + score

        sorted_recs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_recs[:limit]

    def sync_to_long_term_memory(self, memory_manager: Any, min_frequency: int = 3) -> int:
        """
        Consolidates frequent patterns (frequency >= min_frequency) into the main
        long-term memory database (LTM) as structured facts.
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Find values with occurrence count >= min_frequency
            cursor.execute(
                "SELECT pref_type, value, COUNT(*) FROM user_interactions "
                "GROUP BY pref_type, value HAVING COUNT(*) >= ?",
                (min_frequency,)
            )
            rows = cursor.fetchall()

        sync_count = 0
        for pref_type_val, value, count in rows:
            pref_type = PreferenceType(pref_type_val)
            
            # Formulate structured memory statement
            if pref_type == PreferenceType.COMMAND:
                content = f"User frequently executes terminal command: '{value}'."
            elif pref_type == PreferenceType.WEBSITE:
                content = f"User frequently visits website: '{value}'."
            elif pref_type == PreferenceType.CODING:
                content = f"User prefers coding style: '{value}'."
            elif pref_type == PreferenceType.ROUTINE:
                content = f"User follows daily routine step: '{value}'."
            else:
                content = f"User preference profile: {pref_type.value} = '{value}'."

            # Verify if already in LTM to avoid duplicate facts
            existing = memory_manager.retrieve_relevant_memories(content, limit=1)
            is_new = True
            for m in existing:
                if m.get("content") == content:
                    is_new = False
                    break

            if is_new:
                memory_manager.store_memory(
                    category="preference",
                    content=content,
                    metadata={"source": "learning_engine", "sync_timestamp": time.time()}
                )
                sync_count += 1
                logger.info("Synced preference habit to LTM: %s", content)

        return sync_count

    def _calculate_context_similarity(self, ctx1: Dict[str, Any], ctx2: Dict[str, Any]) -> float:
        """Measures matching keys count divided by total keys count (Jaccard-like index)."""
        if not ctx1 or not ctx2:
            return 0.0
        matches = 0
        total_keys = set(ctx1.keys()).union(ctx2.keys())
        for k in total_keys:
            if k in ctx1 and k in ctx2 and ctx1[k] == ctx2[k]:
                matches += 1
        return float(matches) / len(total_keys)
