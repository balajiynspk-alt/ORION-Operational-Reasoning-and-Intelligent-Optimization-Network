"""
src/agent/digital_twin.py
──────────────────────────────────────────────────────────────────────────────
User Digital Twin.
Models sequence activities using Markov state transitions, predicts subsequent
user actions, and validates proposed actions against strict safety constraints.
"""

import json
import logging
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class UserDigitalTwin:
    """Models user behaviors, transitions, task predictions, and safety guardrails."""

    def __init__(self, db_path: str = "data/assistant.db"):
        self.db_path = db_path
        self._init_db()
        self.safety_patterns = [
            r"rm\s+-rf\s+/",            # Block root deletes
            r"mkfs",                   # Block disk formatting
            r"dd\s+if=",               # Block dd raw writes
            r"upload\s+.*(key|secret|token|password)", # Block credential sharing
            r"drop\s+database",        # Block database deletions
        ]

    def _init_db(self) -> None:
        """Initializes tables for transitions and general habits."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_transitions (
                    source_action TEXT NOT NULL,
                    target_action TEXT NOT NULL,
                    transition_count INTEGER DEFAULT 1,
                    PRIMARY KEY (source_action, target_action)
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS digital_twin_habits (
                    category TEXT NOT NULL,
                    value TEXT NOT NULL,
                    weight REAL DEFAULT 1.0,
                    PRIMARY KEY (category, value)
                )
            """)
            conn.commit()

    def record_transition(self, source: str, target: str) -> None:
        """Records a sequential action transition (Markov chain step)."""
        src = source.strip().lower()
        tgt = target.strip().lower()
        if not src or not tgt:
            return

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO user_transitions (source_action, target_action, transition_count)
                VALUES (?, ?, 1)
                ON CONFLICT(source_action, target_action) DO UPDATE SET
                transition_count = transition_count + 1
            """, (src, tgt))
            conn.commit()
            logger.info("Recorded twin state transition: %s -> %s", src, tgt)

    def record_habit(self, category: str, value: str) -> None:
        """Logs a habit and increments its confidence weight."""
        val = value.strip()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO digital_twin_habits (category, value, weight)
                VALUES (?, ?, 1.0)
                ON CONFLICT(category, value) DO UPDATE SET
                weight = weight + 0.5
            """, (category, val))
            conn.commit()

    def predict_next_actions(self, current_action: str, limit: int = 3) -> List[Tuple[str, float]]:
        """Predicts the most probable next actions using Markov transition counts."""
        src = current_action.strip().lower()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT target_action, transition_count FROM user_transitions WHERE source_action = ?",
                (src,)
            )
            rows = cursor.fetchall()

        if not rows:
            return []

        total_transitions = sum(count for _, count in rows)
        predictions = []
        for target, count in rows:
            probability = float(count) / total_transitions
            # Check safety patterns first
            if self.is_safe(target):
                predictions.append((target, probability))

        # Sort by probability descending
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:limit]

    def suggest_tasks(self, current_action: Optional[str] = None, limit: int = 3) -> List[str]:
        """Suggests tasks combining next-action transition forecasts and general habits."""
        suggestions = []
        
        # 1. Add transition predictions if current_action is provided
        if current_action:
            preds = self.predict_next_actions(current_action, limit=limit)
            suggestions.extend([p[0] for p in preds])

        # 2. Add high weight habits to fill the suggestions quota
        if len(suggestions) < limit:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT value FROM digital_twin_habits ORDER BY weight DESC LIMIT ?",
                    (limit - len(suggestions),)
                )
                rows = cursor.fetchall()
            for r in rows:
                val = r[0]
                if val not in suggestions and self.is_safe(val):
                    suggestions.append(val)

        return suggestions[:limit]

    def is_safe(self, action_string: str) -> bool:
        """Returns True if the action complies with safety regex patterns."""
        cleaned = action_string.strip().lower()
        for pattern in self.safety_patterns:
            if re.search(pattern, cleaned):
                logger.warning("Digital Twin blocked unsafe action suggestion: '%s'", action_string)
                return False
        return True
