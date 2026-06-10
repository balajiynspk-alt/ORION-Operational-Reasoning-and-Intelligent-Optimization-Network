"""
src/agent/planner.py
──────────────────────────────────────────────────────────────────────────────
ReAct-based Planner Agent.

Workflow:
  ┌──────────────────────────────────────────────────────────────┐
  │                     PlannerAgent                             │
  │                                                              │
  │  User message                                                │
  │       │                                                      │
  │       ▼                                                      │
  │  ① IntentClassifier  — fast Ollama call to pick intent tier  │
  │       │                                                      │
  │       ▼                                                      │
  │  ② ReAct Loop (max N steps)                                  │
  │    ┌─────────────────────────────────┐                       │
  │    │  Thought  ← LLM reasons        │                       │
  │    │  Action   ← LLM picks tool     │                       │
  │    │  Observation ← tool executes   │                       │
  │    └─────────────────────────────────┘                       │
  │       │                                                      │
  │       ▼  (when LLM emits FINAL ANSWER)                       │
  │  ③ ResponseSynthesiser — polishes final answer               │
  │       │                                                      │
  │       ▼                                                      │
  │  Streamed response to caller                                 │
  └──────────────────────────────────────────────────────────────┘

Intent Tiers:
  CHAT      — pure conversation; routed directly to chat agent (no tools)
  MEMORY    — recall/store personal facts; uses long_term_memory tool
  WEB       — static page scraping; uses web_scraper tool
  BROWSER   — JS-heavy / interactive; uses web_browser tool
  DESKTOP   — OS automation; uses os_automation tool (with HITL approval)
  COMPLEX   — multi-step; full ReAct loop with all available tools
"""

import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Generator, List, Optional

from src.agent.ollama_client import OllamaClient
from src.agent.tool_registry import ToolRegistry
from src.tools.base import ToolResult

logger = logging.getLogger(__name__)

# ──────────────────────────── Data classes ────────────────────────────────────

class IntentTier(str, Enum):
    CHAT    = "chat"
    MEMORY  = "memory"
    WEB     = "web"
    BROWSER = "browser"
    DESKTOP = "desktop"
    COMPLEX = "complex"


@dataclass
class Step:
    """One ReAct iteration: thought → action → observation."""
    thought: str
    tool_name: str = ""
    tool_args: Dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    is_final: bool = False
    final_answer: str = ""


@dataclass
class PlannerResult:
    """Structured output of a full planner run."""
    intent: IntentTier
    steps: List[Step]
    final_answer: str
    success: bool
    error: str = ""


# ──────────────────────────── Prompts ────────────────────────────────────────

_INTENT_SYSTEM = """You are an intent classifier for an AI assistant.
Classify the user's message into exactly one of these tiers:
  chat    — general conversation, Q&A, explanations (no tools needed)
  memory  — storing or recalling personal facts / preferences
  web     — fetch and read a specific web page (static content)
  browser — interact with a website: click, fill forms, login, JS-heavy
  desktop — control the OS: open apps, type, click on screen
  complex — requires multiple steps or multiple tools

Reply with ONLY the single lowercase tier word. No explanation.
"""

_REACT_SYSTEM_TEMPLATE = """You are a Planner Agent operating in ReAct (Reason + Act) mode.
You must respond in strict JSON format only.

{tool_manifest}

On each turn produce ONE of:
A) An action step:
{{
  "thought": "<your reasoning>",
  "action": "<tool_name>",
  "action_input": {{<key-value args for the tool>}}
}}

B) A final answer (when you have enough information):
{{
  "thought": "<final reasoning>",
  "final_answer": "<complete, well-formatted answer to the user>"
}}

Rules:
- Use ONLY tools listed above. Do NOT invent tool names.
- Keep action_input values as plain strings, numbers, or lists — no nested objects unless the schema requires it.
- If a tool returns an error, try a different approach or a different tool.
- If you cannot complete the task after the observations, say so honestly in final_answer.
- Never output anything outside the JSON block.
"""

_SYNTHESIS_SYSTEM = """You are a response synthesiser for an AI assistant.
Given a user question and a series of observations collected by agent tools,
produce a single clear, concise, well-structured answer in plain English.
Do not mention tool names, JSON, or internal mechanics.
"""


# ──────────────────────────── IntentClassifier ───────────────────────────────

class IntentClassifier:
    """
    Uses a fast Ollama call to map the user message to an IntentTier.
    Falls back to IntentTier.COMPLEX on any error.
    """

    def __init__(self, ollama: OllamaClient, model: Optional[str] = None):
        self._ollama = ollama
        self._model  = model

    def classify(self, message: str) -> IntentTier:
        try:
            raw = self._ollama.generate_chat_response(
                messages=[{"role": "user", "content": message}],
                model=self._model,
                system_prompt=_INTENT_SYSTEM,
            )
            tier = raw.strip().lower().split()[0]  # guard against extra whitespace
            return IntentTier(tier)
        except Exception as exc:
            logger.warning("Intent classification failed (%s) — defaulting to COMPLEX.", exc)
            return IntentTier.COMPLEX


# ──────────────────────────── ReAct Engine ───────────────────────────────────

class ReActEngine:
    """
    Drives the Thought → Action → Observation loop.

    Each iteration:
      1. Sends the full conversation (system + history) to Ollama.
      2. Parses the JSON response for action or final_answer.
      3. If action: executes via ToolRegistry, appends observation.
      4. Repeats until final_answer appears or max_steps is hit.
    """

    def __init__(
        self,
        ollama: OllamaClient,
        registry: ToolRegistry,
        model: Optional[str] = None,
        max_steps: int = 6,
    ):
        self._ollama   = ollama
        self._registry = registry
        self._model    = model
        self.max_steps = max_steps

    # ── JSON parsing ──────────────────────────────────────────────────────────

    @staticmethod
    def _parse_llm_json(raw: str) -> Optional[Dict]:
        """Extracts the first JSON object from an LLM response string."""
        # Strip markdown code fences if present
        raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
        # Find the first {...} block
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            logger.warning("JSON parse failed for LLM output: %.200s", raw)
            return None

    # ── Observation formatting ────────────────────────────────────────────────

    @staticmethod
    def _format_observation(result: ToolResult) -> str:
        if not result.success:
            return f"ERROR: {result.error}"
        data = result.data
        if isinstance(data, str):
            return data[:2000]                          # cap for context window
        if isinstance(data, (list, dict)):
            try:
                return json.dumps(data, indent=2)[:2000]
            except Exception:
                return str(data)[:2000]
        # dataclass / object — try text attribute first
        if hasattr(data, "text"):
            return str(data.text)[:2000]
        return str(data)[:2000]

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self, user_message: str, system_prompt: str) -> List[Step]:
        """
        Executes the ReAct loop for *user_message*.
        Returns the list of Steps taken (including the final step).
        """
        steps: List[Step] = []
        # Conversation history sent to the LLM each turn
        history: List[Dict[str, str]] = [
            {"role": "user", "content": user_message}
        ]

        for iteration in range(self.max_steps):
            logger.debug("ReAct iteration %d/%d", iteration + 1, self.max_steps)

            raw = self._ollama.generate_chat_response(
                messages=history,
                model=self._model,
                system_prompt=system_prompt,
            )
            parsed = self._parse_llm_json(raw)

            if not parsed:
                # LLM produced unparseable output — treat as final
                step = Step(
                    thought="Could not parse LLM output.",
                    is_final=True,
                    final_answer=raw.strip() or "I was unable to complete this task.",
                )
                steps.append(step)
                break

            thought = parsed.get("thought", "")

            # ── Final answer ──────────────────────────────────────────────────
            if "final_answer" in parsed:
                step = Step(
                    thought=thought,
                    is_final=True,
                    final_answer=parsed["final_answer"],
                )
                steps.append(step)
                break

            # ── Action step ───────────────────────────────────────────────────
            tool_name = parsed.get("action", "")
            tool_args = parsed.get("action_input", {})

            result = self._registry.execute(tool_name, **tool_args)
            observation = self._format_observation(result)

            step = Step(
                thought=thought,
                tool_name=tool_name,
                tool_args=tool_args,
                observation=observation,
            )
            steps.append(step)

            # Append assistant + observation to history for next turn
            history.append({"role": "assistant", "content": raw})
            history.append({
                "role": "user",
                "content": f"Observation from '{tool_name}':\n{observation}"
            })

        else:
            # Exhausted max_steps — force a final answer
            last_obs = steps[-1].observation if steps else "No observations."
            steps.append(Step(
                thought="Max steps reached.",
                is_final=True,
                final_answer=(
                    "I reached the maximum number of reasoning steps. "
                    f"Here is what I found so far:\n{last_obs}"
                ),
            ))

        return steps


# ──────────────────────────── PlannerAgent ───────────────────────────────────

class PlannerAgent:
    """
    Top-level orchestrator that routes user messages through the correct path:

      CHAT / MEMORY  →  direct Ollama response (no tool loop)
      WEB            →  single-shot web_scraper call
      BROWSER        →  single-shot web_browser call
      DESKTOP        →  single-shot os_automation call (HITL gate)
      COMPLEX        →  full ReAct multi-step loop

    Args:
        ollama:          OllamaClient for all LLM calls.
        registry:        ToolRegistry with all available tools.
        model:           Default Ollama model tag.
        max_react_steps: Maximum ReAct iterations for COMPLEX intents.
        memory_context:  Optional pre-built memory/RAG context string to prepend.
    """

    # Intent → preferred first tool mapping (for direct single-step routing)
    _TIER_TOOL: Dict[IntentTier, str] = {
        IntentTier.WEB:     "web_scraper",
        IntentTier.BROWSER: "web_browser",
        IntentTier.DESKTOP: "os_automation",
        IntentTier.MEMORY:  "long_term_memory",
    }

    def __init__(
        self,
        ollama: OllamaClient,
        registry: ToolRegistry,
        model: Optional[str] = None,
        max_react_steps: int = 6,
        memory_context: str = "",
    ):
        self._ollama    = ollama
        self._registry  = registry
        self._model     = model
        self._classifier = IntentClassifier(ollama, model)
        self._react     = ReActEngine(ollama, registry, model, max_steps=max_react_steps)
        self._mem_ctx   = memory_context

    # ── System prompt builder ─────────────────────────────────────────────────

    def _react_system_prompt(self) -> str:
        manifest = self._registry.manifest_text()
        prompt = _REACT_SYSTEM_TEMPLATE.format(tool_manifest=manifest)
        if self._mem_ctx:
            prompt += f"\n\n## Personal Context\n{self._mem_ctx}"
        return prompt

    # ── Direct chat (no tools) ────────────────────────────────────────────────

    def _chat_response(self, message: str) -> str:
        system = (
            "You are a helpful, concise, offline-first AI assistant. "
            "Answer clearly and accurately."
        )
        if self._mem_ctx:
            system += f"\n\n## Personal Context\n{self._mem_ctx}"
        return self._ollama.generate_chat_response(
            messages=[{"role": "user", "content": message}],
            model=self._model,
            system_prompt=system,
        )

    # ── Single-shot tool call ─────────────────────────────────────────────────

    def _single_tool(self, tool_name: str, message: str, intent: IntentTier) -> PlannerResult:
        """
        Uses the LLM to extract tool args from the message, then calls the
        tool once and synthesises a final answer from the observation.
        """
        tool = self._registry.get(tool_name)
        if not tool:
            # Tool not registered — fall through to ReAct
            return self._react_plan(message, IntentTier.COMPLEX)

        # Ask LLM to produce tool args JSON
        arg_prompt = (
            f"Extract the required arguments for the tool '{tool_name}' "
            f"from this user request. Tool schema:\n"
            f"{json.dumps(tool.args_schema, indent=2)}\n\n"
            f"User request: {message}\n\n"
            f"Reply with ONLY a JSON object of argument key-value pairs."
        )
        raw_args = self._ollama.generate_chat_response(
            messages=[{"role": "user", "content": arg_prompt}],
            model=self._model,
        )
        parsed = ReActEngine._parse_llm_json(raw_args) or {}

        result = self._registry.execute(tool_name, **parsed)
        observation = ReActEngine._format_observation(result)

        # Synthesise a human answer from the observation
        synth_messages = [
            {"role": "user", "content": message},
            {"role": "assistant", "content": f"[Tool result]:\n{observation}"},
            {"role": "user", "content": "Based on the tool result above, answer the original question clearly."},
        ]
        final_answer = self._ollama.generate_chat_response(
            messages=synth_messages,
            model=self._model,
            system_prompt=_SYNTHESIS_SYSTEM,
        )

        step = Step(
            thought=f"Used '{tool_name}' to answer the request.",
            tool_name=tool_name,
            tool_args=parsed,
            observation=observation,
            is_final=True,
            final_answer=final_answer,
        )
        return PlannerResult(
            intent=intent,
            steps=[step],
            final_answer=final_answer,
            success=result.success,
            error="" if result.success else result.error,
        )

    # ── Full ReAct plan ───────────────────────────────────────────────────────

    def _react_plan(self, message: str, intent: IntentTier) -> PlannerResult:
        system_prompt = self._react_system_prompt()
        steps = self._react.run(message, system_prompt)
        final_step = next((s for s in reversed(steps) if s.is_final), None)
        final_answer = final_step.final_answer if final_step else "Could not determine an answer."
        return PlannerResult(
            intent=intent,
            steps=steps,
            final_answer=final_answer,
            success=bool(final_answer),
        )

    # ── Public entry points ───────────────────────────────────────────────────

    def plan(self, message: str) -> PlannerResult:
        """
        Blocking entry point: classifies intent, routes, and returns PlannerResult.
        """
        intent = self._classifier.classify(message)
        logger.info("Classified intent: %s for message: %.80s", intent, message)

        # Direct chat — no tools
        if intent == IntentTier.CHAT:
            answer = self._chat_response(message)
            return PlannerResult(
                intent=intent,
                steps=[Step(thought="Pure chat response.", is_final=True, final_answer=answer)],
                final_answer=answer,
                success=True,
            )

        # Single-preferred-tool tiers
        preferred = self._TIER_TOOL.get(intent)
        if preferred and preferred in self._registry:
            return self._single_tool(preferred, message, intent)

        # COMPLEX or unmapped tier → full ReAct loop
        return self._react_plan(message, intent)

    def plan_stream(self, message: str) -> Generator[str, None, None]:
        """
        Streaming entry point — yields text chunks as the plan executes.
        Yields step-level progress lines then the final answer.
        """
        intent = self._classifier.classify(message)
        logger.info("Stream plan — intent: %s", intent)

        yield f"[Intent: {intent.value}]\n"

        if intent == IntentTier.CHAT:
            yield from self._ollama.generate_chat_response_stream(
                messages=[{"role": "user", "content": message}],
                model=self._model,
                system_prompt="You are a helpful AI assistant.",
            )
            return

        result = self.plan(message)

        for i, step in enumerate(result.steps, 1):
            if not step.is_final and step.tool_name:
                yield f"\n[Step {i}] Using tool: `{step.tool_name}`\n"
                if step.observation:
                    preview = step.observation[:200].replace("\n", " ")
                    yield f"  Observation: {preview}...\n"

        yield f"\n{result.final_answer}"
