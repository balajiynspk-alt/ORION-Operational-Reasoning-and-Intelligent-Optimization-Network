"""
tests/test_orchestrator.py — Mocked integration tests for AgentOrchestrator.
Validates the tool initialization, RAG retrieval flow, and planner routing.
"""

import unittest
from unittest.mock import MagicMock, patch

from src.tools.base import ToolResult
from src.agent.orchestrator import AgentOrchestrator
from src.agent.planner import PlannerResult, Step, IntentTier


class TestAgentOrchestrator(unittest.TestCase):

    def setUp(self):
        # Create core service mocks
        self.mock_ollama = MagicMock()
        self.mock_ollama.default_model = "llama3"
        self.mock_memory = MagicMock()
        self.mock_db = MagicMock()
        
        # Instantiate orchestrator (mocking lazy imports inside constructor where needed)
        with patch("src.agent.config_loader.get") as mock_cfg:
            mock_cfg.return_value = None
            self.orchestrator = AgentOrchestrator(
                ollama_client=self.mock_ollama,
                memory_manager=self.mock_memory,
                db_manager=self.mock_db,
                rag_engine=None  # Disable RAG for baseline test
            )

    def test_orchestrator_initializes_tools(self):
        """Verifies that developed tools are registered automatically."""
        names = self.orchestrator.registry.available_names()
        self.assertIn("web_scraper", names)
        self.assertIn("web_browser", names)
        self.assertIn("os_automation", names)
        self.assertIn("coding_agent", names)
        self.assertIn("vision_agent", names)
        self.assertIn("research_agent", names)
        self.assertIn("swe_agent", names)
        self.assertIn("model_trainer", names)
        self.assertIn("computer_use_agent", names)

    @patch("src.agent.planner.PlannerAgent.plan_stream")
    def test_process_prompt_stream_saves_and_routes(self, mock_plan_stream):
        """Checks that user prompts are persisted, routed to the planner, and streamed."""
        # Setup mocks
        mock_plan_stream.return_value = iter(["Thought: I should chat.", "\nHello!"])
        
        # Run stream
        chunks = list(self.orchestrator.process_prompt_stream(
            session_id="session-1",
            prompt="Hi assistant!",
            model="llama3"
        ))
        
        # Verify db saves
        self.mock_db.save_message.assert_any_call(
            session_id="session-1",
            role="user",
            content="Hi assistant!"
        )
        self.mock_db.save_message.assert_any_call(
            session_id="session-1",
            role="assistant",
            content="Thought: I should chat.\nHello!"
        )
        
        # Verify chunks received
        self.assertEqual(chunks, ["Thought: I should chat.", "\nHello!"])

    def test_build_system_prompt_layers(self):
        """Tests layering of base instructions, RAG context, and memories."""
        self.orchestrator.BASE_SYSTEM_PROMPT = "Base identity."
        
        # Mock RAG SearchResult
        from src.rag.vector_store import SearchResult
        mock_rag_result = SearchResult(
            doc_id="doc-1",
            text="RAG Grounding Content.",
            metadata={"source": "test"},
            distance=0.1,
            score=0.9
        )
        
        # Mock RAG engine
        mock_rag = MagicMock()
        mock_rag.build_context_block.return_value = "## Document Grounding:\n- RAG Grounding Content."
        self.orchestrator.rag = mock_rag
        
        # Mock LTM memory
        memories = [
            {"category": "preference", "content": "User prefers dark mode."}
        ]
        
        prompt = self.orchestrator._build_system_prompt(
            prompt="test",
            lt_memories=memories,
            rag_results=[mock_rag_result]
        )
        
        # Verify layers present
        self.assertIn("Base identity.", prompt)
        self.assertIn("RAG Grounding Content.", prompt)
        self.assertIn("User prefers dark mode.", prompt)


if __name__ == "__main__":
    unittest.main()
