import os
import sqlite3
from datetime import datetime

class DBManager:
    """Manages SQLite database initialization, sessions, and message persistence."""
    
    def __init__(self, db_path: str = "data/assistant.db"):
        self.db_path = db_path
        # Ensure data directory exists
        db_dir = os.path.dirname(self.db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)
        self.initialize_schema()

    def get_connection(self) -> sqlite3.Connection:
        """Returns a connection to the SQLite database with thread-safe settings."""
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        # Enable foreign key support
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def initialize_schema(self) -> None:
        """Creates tables if they do not exist."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # 1. Sessions Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            
            # 2. Messages Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT CHECK(role IN ('system', 'user', 'assistant', 'tool')) NOT NULL,
                    content TEXT NOT NULL,
                    tool_name TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
            """)
            
            # 3. Settings Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # 4. Memories Table (For user preferences and important facts)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT CHECK(category IN ('preference', 'fact')) NOT NULL,
                    content TEXT NOT NULL,
                    keywords TEXT NOT NULL,
                    importance INTEGER CHECK(importance >= 1 AND importance <= 5) DEFAULT 3,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_accessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # 5. Memories FTS5 Virtual Table for Search
            try:
                cursor.execute("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                        content,
                        keywords,
                        content='memories',
                        content_rowid='id'
                    );
                """)
                
                # Triggers to keep FTS5 virtual table synchronized with the main memories table
                cursor.execute("""
                    CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                        INSERT INTO memories_fts(rowid, content, keywords) VALUES (new.id, new.content, new.keywords);
                    END;
                """)
                cursor.execute("""
                    CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                        INSERT INTO memories_fts(memories_fts, rowid, content, keywords) VALUES('delete', old.id, old.content, old.keywords);
                    END;
                """)
                cursor.execute("""
                    CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                        INSERT INTO memories_fts(memories_fts, rowid, content, keywords) VALUES('delete', old.id, old.content, old.keywords);
                        INSERT INTO memories_fts(rowid, content, keywords) VALUES (new.id, new.content, new.keywords);
                    END;
                """)
            except sqlite3.OperationalError:
                # Fallback if FTS5 module is not compiled in SQLite (unlikely on modern systems)
                pass
            
            conn.commit()

    # Session CRUD operations
    def create_session(self, session_id: str, title: str) -> None:
        """Creates a new chat session."""
        with self.get_connection() as conn:
            conn.execute(
                "INSERT INTO sessions (id, title) VALUES (?, ?);",
                (session_id, title)
            )
            conn.commit()

    def get_all_sessions(self) -> list[dict]:
        """Fetches all sessions sorted by creation time descending."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, title, created_at FROM sessions ORDER BY created_at DESC;")
            return [dict(row) for row in cursor.fetchall()]

    def delete_session(self, session_id: str) -> None:
        """Deletes a session and cascadingly deletes its messages."""
        with self.get_connection() as conn:
            conn.execute("DELETE FROM sessions WHERE id = ?;", (session_id,))
            conn.commit()

    # Message CRUD operations
    def save_message(self, session_id: str, role: str, content: str, tool_name: str = None) -> None:
        """Persists a new message in the context of a session."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, tool_name) 
                VALUES (?, ?, ?, ?);
                """,
                (session_id, role, content, tool_name)
            )
            conn.commit()

    def fetch_chat_history(self, session_id: str, limit: int = 50) -> list[dict]:
        """Retrieves messages from a specific session, sorted chronologically."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT role, content, tool_name, timestamp 
                FROM messages 
                WHERE session_id = ? 
                ORDER BY timestamp ASC 
                LIMIT ?;
                """,
                (session_id, limit)
            )
            return [dict(row) for row in cursor.fetchall()]

    # Configuration operations
    def set_setting(self, key: str, value: str) -> None:
        """Sets a system-wide setting value."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value, updated_at) 
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = CURRENT_TIMESTAMP;
                """,
                (key, value)
            )
            conn.commit()

    def get_setting(self, key: str, default: str = None) -> str:
        """Retrieves a system-wide setting value."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM settings WHERE key = ?;", (key,))
            row = cursor.fetchone()
            return row["value"] if row else default

    # Long-Term Memory CRUD operations
    def add_memory(self, category: str, content: str, keywords: str, importance: int = 3) -> int:
        """Stores a new fact or preference memory."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO memories (category, content, keywords, importance) 
                VALUES (?, ?, ?, ?);
                """,
                (category, content, keywords, importance)
            )
            conn.commit()
            return cursor.lastrowid

    def delete_memory(self, memory_id: int) -> None:
        """Removes a memory from the database."""
        with self.get_connection() as conn:
            conn.execute("DELETE FROM memories WHERE id = ?;", (memory_id,))
            conn.commit()

    def update_memory(self, memory_id: int, content: str, keywords: str, importance: int) -> None:
        """Updates memory details."""
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE memories 
                SET content = ?, keywords = ?, importance = ?, last_accessed = CURRENT_TIMESTAMP
                WHERE id = ?;
                """,
                (content, keywords, importance, memory_id)
            )
            conn.commit()

    def update_memory_access_time(self, memory_id: int) -> None:
        """Updates the last accessed timestamp when memory is retrieved."""
        with self.get_connection() as conn:
            conn.execute(
                "UPDATE memories SET last_accessed = CURRENT_TIMESTAMP WHERE id = ?;",
                (memory_id,)
            )
            conn.commit()

    def search_memories_raw(self, query_text: str, limit: int = 10) -> list[dict]:
        """Retrieves raw memories matching search query using FTS5 BM25 search."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # If FTS5 is not available or query is empty, fallback to simple wildcard search
            try:
                cursor.execute(
                    """
                    SELECT m.id, m.category, m.content, m.keywords, m.importance, m.created_at, m.last_accessed, bm25(memories_fts) as search_rank
                    FROM memories m
                    JOIN memories_fts f ON m.id = f.rowid
                    WHERE memories_fts MATCH ?
                    ORDER BY search_rank ASC
                    LIMIT ?;
                    """,
                    (query_text, limit)
                )
                return [dict(row) for row in cursor.fetchall()]
            except sqlite3.OperationalError:
                # Fallback simple search
                like_pattern = f"%{query_text}%"
                cursor.execute(
                    """
                    SELECT id, category, content, keywords, importance, created_at, last_accessed, 1.0 as search_rank
                    FROM memories
                    WHERE content LIKE ? OR keywords LIKE ?
                    ORDER BY importance DESC
                    LIMIT ?;
                    """,
                    (like_pattern, like_pattern, limit)
                )
                return [dict(row) for row in cursor.fetchall()]

    def get_all_memories(self) -> list[dict]:
        """Fetches all memories sorted by creation time descending."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, category, content, keywords, importance, created_at, last_accessed FROM memories ORDER BY created_at DESC;")
            return [dict(row) for row in cursor.fetchall()]
