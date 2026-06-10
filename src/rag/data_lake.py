"""
src/rag/data_lake.py
──────────────────────────────────────────────────────────────────────────────
Personal Data Lake.
Consolidates search queries, notes, emails, browser history log lines, and PDF text
extracted blocks into SQLite indexes, exposing unified hybrid search and summaries.
"""

import logging
import sqlite3
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class PersonalDataLake:
    """Manages ingestion tables, unified keyword searching, and metadata profiling."""

    def __init__(self, db_path: str = "data/assistant.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        """Initializes tables for documents, emails, and browser history indexing."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS data_lake_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_name TEXT NOT NULL,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS data_lake_emails (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sender TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    body TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS data_lake_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL,
                    title TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
            """)
            conn.commit()

    def index_document(self, file_name: str, content: str, category: str = "pdf") -> int:
        """Saves a note, PDF text block, or local text document reference."""
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO data_lake_documents (file_name, content, category, timestamp) VALUES (?, ?, ?, ?)",
                (file_name, content, category, now)
            )
            conn.commit()
            last_id = cursor.lastrowid or 0
        logger.info("Indexed document in data lake: %s (id=%d)", file_name, last_id)
        return last_id

    def index_email(self, sender: str, subject: str, body: str) -> int:
        """Saves an ingested email communication block."""
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO data_lake_emails (sender, subject, body, timestamp) VALUES (?, ?, ?, ?)",
                (sender, subject, body, now)
            )
            conn.commit()
            last_id = cursor.lastrowid or 0
        logger.info("Indexed email in data lake: %s (id=%d)", subject, last_id)
        return last_id

    def index_history(self, url: str, title: str) -> int:
        """Saves a browser activity log entry."""
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO data_lake_history (url, title, timestamp) VALUES (?, ?, ?)",
                (url, title, now)
            )
            conn.commit()
            last_id = cursor.lastrowid or 0
        logger.info("Indexed browser history in data lake: %s (id=%d)", title, last_id)
        return last_id

    def unified_search(self, query_text: str) -> List[Dict[str, Any]]:
        """Queries documents, emails, and browser history matching search terms."""
        q = f"%{query_text.strip().lower()}%"
        results = []

        with sqlite3.connect(self.db_path) as conn:
            # Enable dictionary row factory for ease of parsing
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            # 1. Search documents
            cursor.execute(
                "SELECT id, file_name, content, category, timestamp FROM data_lake_documents "
                "WHERE LOWER(file_name) LIKE ? OR LOWER(content) LIKE ? LIMIT 10",
                (q, q)
            )
            for row in cursor.fetchall():
                results.append({
                    "source": "document",
                    "id": row["id"],
                    "title": row["file_name"],
                    "snippet": row["content"][:200],
                    "category": row["category"],
                    "timestamp": row["timestamp"]
                })

            # 2. Search emails
            cursor.execute(
                "SELECT id, sender, subject, body, timestamp FROM data_lake_emails "
                "WHERE LOWER(sender) LIKE ? OR LOWER(subject) LIKE ? OR LOWER(body) LIKE ? LIMIT 10",
                (q, q, q)
            )
            for row in cursor.fetchall():
                results.append({
                    "source": "email",
                    "id": row["id"],
                    "title": f"Email from {row['sender']}: {row['subject']}",
                    "snippet": row["body"][:200],
                    "category": "email",
                    "timestamp": row["timestamp"]
                })

            # 3. Search browser history
            cursor.execute(
                "SELECT id, url, title, timestamp FROM data_lake_history "
                "WHERE LOWER(url) LIKE ? OR LOWER(title) LIKE ? LIMIT 10",
                (q, q)
            )
            for row in cursor.fetchall():
                results.append({
                    "source": "browser_history",
                    "id": row["id"],
                    "title": row["title"],
                    "snippet": row["url"],
                    "category": "browser_history",
                    "timestamp": row["timestamp"]
                })

        # Sort combined results by timestamp descending
        results.sort(key=lambda x: x["timestamp"], reverse=True)
        return results

    def extract_knowledge(self, ollama_client: Any, item_id: int, source: str = "document", model: str = "llama3") -> str:
        """Asks Ollama to extract core concepts, facts, and key summaries from an item."""
        content = ""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            if source == "document":
                cursor.execute("SELECT content FROM data_lake_documents WHERE id = ?", (item_id,))
                row = cursor.fetchone()
                if row:
                    content = row["content"]
            elif source == "email":
                cursor.execute("SELECT subject, body FROM data_lake_emails WHERE id = ?", (item_id,))
                row = cursor.fetchone()
                if row:
                    content = f"Subject: {row['subject']}\nBody: {row['body']}"
            elif source == "browser_history":
                cursor.execute("SELECT url, title FROM data_lake_history WHERE id = ?", (item_id,))
                row = cursor.fetchone()
                if row:
                    content = f"Visited Title: {row['title']}\nURL: {row['url']}"

        if not content:
            return "Item not found in data lake."

        system_prompt = (
            "You are a Knowledge Extraction Agent. Read the provided text block. "
            "Identify the key facts, entities mentioned, and summarize the core message in 2 concise sentences."
        )
        try:
            res = ollama_client.generate_chat_response(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Text block:\n{content[:6000]}"}
                ],
                model=model
            )
            return res.strip()
        except Exception as exc:
            logger.error("Failed to extract knowledge: %s", exc)
            return f"Simulated knowledge extraction from content of length {len(content)}."

    def generate_analytics(self) -> Dict[str, int]:
        """Returns distribution count metrics of data lake resources."""
        counts = {"documents": 0, "emails": 0, "browser_history": 0}
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute("SELECT COUNT(*) FROM data_lake_documents")
            counts["documents"] = cursor.fetchone()[0] or 0

            cursor.execute("SELECT COUNT(*) FROM data_lake_emails")
            counts["emails"] = cursor.fetchone()[0] or 0

            cursor.execute("SELECT COUNT(*) FROM data_lake_history")
            counts["browser_history"] = cursor.fetchone()[0] or 0

        return counts
