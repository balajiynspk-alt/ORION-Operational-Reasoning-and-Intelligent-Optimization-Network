import math
import json
from datetime import datetime
from typing import List, Dict, Any
from src.database.db import DBManager
from src.agent.ollama_client import OllamaClient

class LongTermMemoryManager:
    """Manages retrieving, ranking, and extracting long-term memories using SQLite and local LLMs."""

    def __init__(self, db_manager: DBManager, ollama_client: OllamaClient):
        self.db = db_manager
        self.ollama = ollama_client
        # Ranking weights (must sum to 1.0)
        self.w_relevance = 0.5
        self.w_importance = 0.3
        self.w_recency = 0.2

    def retrieve_relevant_memories(self, query_text: str, limit: int = 10, max_context_items: int = 4) -> List[Dict[str, Any]]:
        """
        Retrieves matching memories from SQLite using FTS5 match and ranks them using a compound formula:
        Score = (w_relevance * Relevance) + (w_importance * Importance) + (w_recency * Recency)
        """
        # Fetch matching records
        raw_results = self.db.search_memories_raw(query_text, limit=limit)
        if not raw_results:
            return []

        ranked_memories = []
        now = datetime.now()

        for item in raw_results:
            # 1. Relevance Score: derived from BM25 rank (lower is better, negative score means match)
            bm25_rank = item.get("search_rank", 1.0)
            if bm25_rank < 0:
                relevance = -bm25_rank
            else:
                relevance = 0.0
            # Normalize relevance roughly to [0.0, 1.0]
            normalized_relevance = min(relevance / 10.0, 1.0)

            # 2. Importance Score: scaled from [1, 5] to [0.2, 1.0]
            importance = item.get("importance", 3)
            normalized_importance = importance / 5.0

            # 3. Recency Score: logarithmic decay based on seconds elapsed since last access
            last_accessed_str = item.get("last_accessed")
            
            # SQLite datetime can be 'YYYY-MM-DD HH:MM:SS'
            try:
                # Remove fractional seconds if present
                clean_dt = last_accessed_str.split('.')[0]
                last_accessed_dt = datetime.strptime(clean_dt, "%Y-%m-%d %H:%M:%S")
            except Exception:
                last_accessed_dt = now

            elapsed_seconds = max((now - last_accessed_dt).total_seconds(), 0.0)
            # Logarithmic decay formula: 1 / (1 + ln(1 + elapsed_seconds))
            recency = 1.0 / (1.0 + math.log(1.0 + elapsed_seconds))

            # Compound Score calculation
            score = (
                (self.w_relevance * normalized_relevance) +
                (self.w_importance * normalized_importance) +
                (self.w_recency * recency)
            )

            item["compound_score"] = score
            ranked_memories.append(item)

        # Sort ranked list descending by compound score
        ranked_memories.sort(key=lambda x: x["compound_score"], reverse=True)
        top_memories = ranked_memories[:max_context_items]

        # Update last accessed timestamp for retrieved items to maintain recency trends
        for mem in top_memories:
            self.db.update_memory_access_time(mem["id"])

        return top_memories

    def extract_and_store_memories(self, user_message: str, assistant_response: str, model: str = None) -> List[Dict[str, Any]]:
        """
        Invokes Ollama to parse the user/assistant exchange for permanent preferences or facts.
        Saves extracted memories to the database and returns the list of newly created memories.
        """
        extraction_system_prompt = (
            "You are a structured data extractor. Analyze the user/assistant conversation snippet. "
            "Determine if the user shares a persistent personal preference (e.g. likes, dislikes, habits, name, background) "
            "or a system/real-world fact (e.g. URL endpoints, config options, schedules, specific facts) that should be "
            "remembered for future conversations.\n"
            "Return a JSON object in this format:\n"
            "{\n"
            "  \"memories\": [\n"
            "    {\n"
            "      \"category\": \"preference\" or \"fact\",\n"
            "      \"content\": \"concise fact or preference statement (e.g. User's name is Alice)\",\n"
            "      \"keywords\": \"comma-separated keywords (e.g. name, alice, identity)\",\n"
            "      \"importance\": 1-5\n"
            "    }\n"
            "  ]\n"
            "}\n"
            "If no new facts or preferences are mentioned, return: {\"memories\": []}\n"
            "IMPORTANT: Output ONLY valid raw JSON. Do not include markdown code block syntax (like ```json) or explanation."
        )

        conversation_snippet = (
            f"User: {user_message}\n"
            f"Assistant: {assistant_response}"
        )

        response_text = self.ollama.generate_chat_response(
            messages=[{"role": "user", "content": conversation_snippet}],
            model=model,
            system_prompt=extraction_system_prompt
        ).strip()

        # Clean markdown codeblocks
        if response_text.startswith("```"):
            lines = response_text.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines[-1].startswith("```"):
                lines = lines[:-1]
            response_text = "\n".join(lines).strip()

        extracted = []
        try:
            data = json.loads(response_text)
            memories_list = data.get("memories", [])
            for item in memories_list:
                cat = item.get("category")
                content = item.get("content")
                keywords = item.get("keywords", "")
                importance = int(item.get("importance", 3))
                
                if cat in ("preference", "fact") and content:
                    mem_id = self.db.add_memory(
                        category=cat,
                        content=content,
                        keywords=keywords,
                        importance=max(1, min(5, importance))
                    )
                    extracted.append({
                        "id": mem_id,
                        "category": cat,
                        "content": content,
                        "keywords": keywords,
                        "importance": importance
                    })
        except Exception:
            # If parsing fails due to non-JSON output, skip silently
            pass
        return extracted
