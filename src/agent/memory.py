from typing import List, Dict
from src.database.db import DBManager

class MemoryManager:
    """Retrieves and packages conversation history to form context windows for the local LLM."""

    def __init__(self, db_manager: DBManager):
        self.db = db_manager

    def build_context(self, session_id: str, max_messages: int = 20) -> List[Dict[str, str]]:
        """
        Retrieves the last `max_messages` from SQLite and formats them for the Ollama chat API.
        
        Returns a list of dicts: [{'role': 'user', 'content': '...'}, ...]
        """
        raw_history = self.db.fetch_chat_history(session_id, limit=max_messages)
        
        formatted_messages = []
        for msg in raw_history:
            # We exclude system role from user message history since system prompt is added separately
            if msg["role"] in ("user", "assistant"):
                formatted_messages.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
        return formatted_messages
