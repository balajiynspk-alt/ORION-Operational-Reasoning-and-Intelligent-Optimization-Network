"""
src/agent/orchestrator.py
──────────────────────────────────────────────────────────────────────────────
Main execution loop — merges three context sources before each LLM call:

  1. RAG context  — semantically retrieved passages from ChromaDB (top-k docs)
  2. LT memory    — ranked facts/preferences from SQLite FTS5
  3. ST history   — recent conversation turns (sliding window)

Execution order per user turn:
  ① Save user message to SQLite
  ② RAG: embed query → retrieve top-k passages → build context block
  ③ LTM: FTS5 search → rank → build memory block
  ④ Build final system prompt  (base + RAG block + LTM block)
  ⑤ Assemble short-term message history
  ⑥ Stream LLM response, yield chunks to caller
  ⑦ Persist assistant response to SQLite
  ⑧ Background: extract & store new memories, index response in ChromaDB
"""

import logging
from typing import Generator, Optional, List

from src.database.db import DBManager
from src.agent.ollama_client import OllamaClient
from src.agent.memory import MemoryManager
from src.agent.long_term_memory import LongTermMemoryManager
from src.rag.rag_engine import RAGEngine
from src.rag.vector_store import SearchResult

from src.agent import config_loader
from src.agent.tool_registry import ToolRegistry
from src.agent.planner import PlannerAgent

logger = logging.getLogger(__name__)


class AgentOrchestrator:
    """
    Coordinates the full AI response pipeline with RAG + long-term memory.

    Args:
        ollama_client:    Production OllamaClient instance.
        memory_manager:   Short-term context window manager.
        db_manager:       SQLite connection & CRUD manager.
        rag_engine:       RAGEngine instance (ChromaDB + Embedder). Optional —
                          if None, RAG context is silently skipped.
    """

    BASE_SYSTEM_PROMPT = (
        "You are a helpful, privacy-first, local Personalized AI Assistant. "
        "You run completely offline. Keep your responses structured, "
        "clear, and accurate. Think step-by-step before answering."
    )

    def __init__(
        self,
        ollama_client: OllamaClient,
        memory_manager: MemoryManager,
        db_manager: DBManager,
        rag_engine: Optional[RAGEngine] = None,
    ):
        self.ollama = ollama_client
        self.memory = memory_manager
        self.db = db_manager
        self.lt_memory = LongTermMemoryManager(db_manager, ollama_client)
        self.rag = rag_engine   # None → RAG disabled gracefully

        # Initialize Tool Registry and register tools dynamically
        self.registry = ToolRegistry()
        
        # Load safety settings from config file
        require_approval = config_loader.get("safety", "require_approval", True)
        allowed_region = config_loader.get("safety", "allowed_region", None)
        max_type_length = config_loader.get("safety", "max_type_length", 500)
        blocked_hotkeys = config_loader.get("safety", "blocked_hotkeys", [
            "win", "alt+f4", "ctrl+alt+del", "ctrl+shift+esc", "super"
        ])
        
        # Lazy imports of tools to minimize load times
        from src.tools.web_scraper import WebScraper
        from src.tools.web_browser import WebBrowserTool
        from src.tools.os_executor import OSAutomationTool, SafetyConfig
        from src.agent.coding_agent import CodingAgent
        from src.tools.vision import ComputerVisionAgent
        from src.agent.research_agent import ResearchScientistAgent
        from src.agent.software_engineer import SoftwareEngineeringAgent
        from src.tools.model_trainer import ModelTrainingPlatform
        from src.agent.computer_use import ComputerUseAgent
        
        self.registry.register(WebScraper(ollama_client))
        self.registry.register(WebBrowserTool())
        self.registry.register(CodingAgent(ollama_client))
        self.registry.register(ComputerVisionAgent())
        self.registry.register(ResearchScientistAgent(ollama_client))
        self.registry.register(SoftwareEngineeringAgent(ollama_client))
        self.registry.register(ModelTrainingPlatform())
        self.registry.register(ComputerUseAgent())
        
        safety_cfg = SafetyConfig(
            require_approval=require_approval,
            allowed_region=tuple(allowed_region) if allowed_region else None,
            max_type_length=max_type_length,
            blocked_hotkeys=blocked_hotkeys
        )
        self.registry.register(OSAutomationTool(safety_cfg))
        
        # Instantiate PlannerAgent
        self.planner = PlannerAgent(ollama_client, self.registry, model=ollama_client.default_model)

    # ──────────────────────── Prompt Assembly ────────────────────────────────

    def _build_system_prompt(
        self,
        prompt: str,
        lt_memories: list,
        rag_results: List[SearchResult],
    ) -> str:
        """
        Assembles the final system prompt from three layers:
          • Base identity instructions
          • RAG grounding context (ChromaDB passages)
          • Long-term memory facts/preferences (SQLite)
        """
        system_prompt = self.BASE_SYSTEM_PROMPT

        # ── Layer 1: RAG context ──────────────────────────────────────────────
        if self.rag and rag_results:
            context_block = self.rag.build_context_block(rag_results)
            if context_block:
                system_prompt += f"\n\n{context_block}"

        # ── Layer 2: Long-term memory ─────────────────────────────────────────
        if lt_memories:
            memory_lines = "\n".join(
                [f"  - [{m['category'].upper()}] {m['content']}" for m in lt_memories]
            )
            system_prompt += (
                "\n\n## Personal Memory\n"
                "The following preferences and facts about the user were stored "
                "from previous conversations. Use them to personalise your response:\n"
                f"{memory_lines}\n"
                "Do not mention the memory system or retrieval process unless asked."
            )

        return system_prompt

    # ──────────────────────── Main entry point ───────────────────────────────

    def process_prompt_stream(
        self,
        session_id: str,
        prompt: str,
        model: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """
        Processes a user prompt end-to-end routing it dynamically
        through the ReAct Planner Agent with RAG and long-term memory.

        Yields:
            str — incremental planning thoughts, tool logs, and the final response.
        """

        # ① Persist user input
        self.db.save_message(session_id=session_id, role="user", content=prompt)

        # ② RAG retrieval
        rag_results: List[SearchResult] = []
        if self.rag:
            try:
                rag_results = self.rag.retrieve(prompt)
                logger.info("RAG retrieved %d passages for prompt.", len(rag_results))
            except Exception as exc:
                logger.warning("RAG retrieval failed (non-fatal): %s", exc)

        # ③ Long-term memory retrieval
        lt_memories = []
        try:
            lt_memories = self.lt_memory.retrieve_relevant_memories(
                prompt, limit=5, max_context_items=3
            )
        except Exception as exc:
            logger.warning("LTM retrieval failed (non-fatal): %s", exc)

        # ④ Inject context into the planner
        memory_context = ""
        if self.rag and rag_results:
            context_block = self.rag.build_context_block(rag_results)
            if context_block:
                memory_context += f"\n{context_block}"

        if lt_memories:
            memory_lines = "\n".join(
                [f"  - [{m['category'].upper()}] {m['content']}" for m in lt_memories]
            )
            memory_context += f"\n## Personal Memory\n{memory_lines}"

        self.planner._mem_ctx = memory_context
        if model:
            self.planner._model = model

        # ⑤ Stream LLM / Planner response
        full_response = ""
        try:
            for chunk in self.planner.plan_stream(prompt):
                full_response += chunk
                yield chunk
        except Exception as exc:
            error_msg = f"\n[Orchestrator Error]: {exc}"
            full_response += error_msg
            yield error_msg

        if not full_response:
            return

        # ⑥ Persist assistant response
        self.db.save_message(
            session_id=session_id, role="assistant", content=full_response
        )

        # ⑦ Background post-processing
        self._post_process(prompt, full_response, model)

    # ──────────────────────── Post-processing ────────────────────────────────

    def _post_process(self, prompt: str, response: str, model: Optional[str]) -> None:
        """
        Runs after streaming completes:
          a) Extract and persist new memories to SQLite.
          b) Index the assistant response in ChromaDB for future retrieval.
        """
        # a) Extract new facts/preferences via LLM parsing
        try:
            new_memories = self.lt_memory.extract_and_store_memories(
                prompt, response, model=model
            )
            # b) Mirror each new memory into ChromaDB
            if self.rag and new_memories:
                for mem in new_memories:
                    try:
                        self.rag.ingest_memory(
                            memory_id=mem["id"],
                            category=mem["category"],
                            content=mem["content"],
                            keywords=mem["keywords"],
                            importance=mem["importance"],
                        )
                    except Exception as exc:
                        logger.warning("Failed to index memory id=%s in RAG: %s", mem.get("id"), exc)
        except Exception as exc:
            logger.warning("Post-processing failed (non-fatal): %s", exc)
