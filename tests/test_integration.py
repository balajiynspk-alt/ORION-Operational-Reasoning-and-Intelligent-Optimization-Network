import os
import time
import unittest
import tempfile
import sqlite3
from src.database.db import DBManager
from src.agent.memory import MemoryManager
from src.agent.long_term_memory import LongTermMemoryManager
from src.agent.ollama_client import OllamaClient

class TestPhase1Core(unittest.TestCase):
    """Integration test suite to verify DB schemas, session transactions and memory compilation."""

    def setUp(self):
        # Create a temp file path for testing SQLite
        self.db_fd, self.db_path = tempfile.mkstemp(suffix=".db")
        self.db = DBManager(self.db_path)
        self.memory = MemoryManager(self.db)
        # Instantiate a mock-friendly Ollama client
        self.ollama = OllamaClient()
        self.lt_memory = LongTermMemoryManager(self.db, self.ollama)

    def tearDown(self):
        # Close connection and cleanup temp file
        os.close(self.db_fd)
        # Force garbage collection to release SQLite handles on Windows
        import gc
        gc.collect()
        try:
            if os.path.exists(self.db_path):
                os.remove(self.db_path)
        except PermissionError:
            # Silence Windows file locks in tests
            pass

    def test_database_initialization(self):
        """Checks if tables are created correctly."""
        conn = self.db.get_connection()
        cursor = conn.cursor()
        
        # Query list of tables in sqlite
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row["name"] for row in cursor.fetchall()]
        
        self.assertIn("sessions", tables)
        self.assertIn("messages", tables)
        self.assertIn("settings", tables)
        self.assertIn("memories", tables)
        conn.close()

    def test_session_creation_and_deletion(self):
        """Verifies session INSERT/DELETE cascades."""
        session_id = "test-session-123"
        self.db.create_session(session_id, "Test Chat Title")
        
        sessions = self.db.get_all_sessions()
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0]["id"], session_id)
        
        # Delete session
        self.db.delete_session(session_id)
        sessions = self.db.get_all_sessions()
        self.assertEqual(len(sessions), 0)

    def test_message_context_persistence(self):
        """Verifies message storage and chronological memory generation."""
        session_id = "test-session-456"
        self.db.create_session(session_id, "Memory Test")
        
        # Save mock messages
        self.db.save_message(session_id, role="user", content="Hello AI!")
        self.db.save_message(session_id, role="assistant", content="Hello User!")
        
        # Verify messages list in DB
        messages = self.db.fetch_chat_history(session_id)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[1]["role"], "assistant")
        
        # Test memory builder fetches formatting
        context = self.memory.build_context(session_id)
        self.assertEqual(len(context), 2)
        self.assertEqual(context[0], {"role": "user", "content": "Hello AI!"})
        self.assertEqual(context[1], {"role": "assistant", "content": "Hello User!"})

    def test_long_term_memory_crud(self):
        """Tests adding, reading, updating and deleting long-term memories."""
        # Add memory
        mem_id = self.db.add_memory(
            category="preference",
            content="User prefers coffee over tea",
            keywords="drink, coffee, tea, preference",
            importance=4
        )
        self.assertTrue(mem_id > 0)

        # Get memories
        all_mems = self.db.get_all_memories()
        self.assertEqual(len(all_mems), 1)
        self.assertEqual(all_mems[0]["content"], "User prefers coffee over tea")
        self.assertEqual(all_mems[0]["importance"], 4)

        # Update memory
        self.db.update_memory(
            memory_id=mem_id,
            content="User prefers espresso over coffee",
            keywords="espresso, coffee, preference",
            importance=5
        )
        all_mems = self.db.get_all_memories()
        self.assertEqual(all_mems[0]["content"], "User prefers espresso over coffee")
        self.assertEqual(all_mems[0]["importance"], 5)

        # Delete memory
        self.db.delete_memory(mem_id)
        all_mems = self.db.get_all_memories()
        self.assertEqual(len(all_mems), 0)

    def test_long_term_memory_ranking(self):
        """Tests that memories are ranked correctly by search relevance and importance."""
        # Add three memories with different profiles
        # Memory A: highly relevant keyword, low importance
        self.db.add_memory(
            category="fact",
            content="Python API endpoint is at local port 8000",
            keywords="python, endpoint, port",
            importance=2
        )
        # Memory B: moderately relevant keyword, high importance
        self.db.add_memory(
            category="preference",
            content="User prefers using python programming language",
            keywords="programming, code, python",
            importance=5
        )
        # Memory C: irrelevant keyword
        self.db.add_memory(
            category="fact",
            content="The weather today is sunny",
            keywords="weather, climate",
            importance=3
        )

        # Retrieve relevant memories for the query "python endpoint"
        ranked = self.lt_memory.retrieve_relevant_memories(query_text="python endpoint", limit=5)
        
        # Verify that only the relevant python memories are fetched (not weather)
        self.assertTrue(len(ranked) >= 1)
        contents = [m["content"] for m in ranked]
        self.assertIn("Python API endpoint is at local port 8000", contents)
        self.assertNotIn("The weather today is sunny", contents)

        # Check ranking sorting sequence
        # Item 0 should have a higher score than the next items due to BM25 match + importance weights
        for i in range(len(ranked) - 1):
            self.assertTrue(ranked[i]["compound_score"] >= ranked[i + 1]["compound_score"])

if __name__ == "__main__":
    unittest.main()
