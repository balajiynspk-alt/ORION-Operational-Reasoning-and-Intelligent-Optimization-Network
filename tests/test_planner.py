"""
tests/test_planner.py — Mocked unit tests for the PlannerAgent system.
No live Ollama / tools are required.
"""

import json
import unittest
from unittest.mock import MagicMock, patch, call

from src.tools.base import BaseTool, ToolResult
from src.agent.tool_registry import ToolRegistry
from src.agent.planner import (
    IntentClassifier, IntentTier,
    ReActEngine, Step,
    PlannerAgent, PlannerResult,
)


# ─────────────────────── Helpers ─────────────────────────────────────────────

def _mock_ollama(response: str = "chat response") -> MagicMock:
    client = MagicMock()
    client.generate_chat_response.return_value = response
    client.generate_chat_response_stream.return_value = iter([response])
    return client


def _dummy_tool(name: str, description: str = "A tool.") -> BaseTool:
    """Creates a minimal BaseTool mock with controllable execute output."""
    tool = MagicMock(spec=BaseTool)
    tool.name = name
    tool.description = description
    tool.args_schema = {
        "type": "object",
        "required": ["query"],
        "properties": {"query": {"type": "string", "description": "Input"}}
    }
    tool.execute.return_value = ToolResult.ok(f"Result from {name}")
    return tool


def _registry(*tools) -> ToolRegistry:
    r = ToolRegistry()
    for t in tools:
        r.register(t)
    return r


# ─────────────────────── ToolRegistry ────────────────────────────────────────

class TestToolRegistry(unittest.TestCase):

    def test_register_and_get(self):
        t = _dummy_tool("my_tool")
        r = _registry(t)
        self.assertIs(r.get("my_tool"), t)

    def test_get_missing_returns_none(self):
        r = ToolRegistry()
        self.assertIsNone(r.get("ghost"))

    def test_deregister(self):
        t = _dummy_tool("del_me")
        r = _registry(t)
        r.deregister("del_me")
        self.assertIsNone(r.get("del_me"))

    def test_deregister_missing_silent(self):
        r = ToolRegistry()
        r.deregister("nonexistent")   # must not raise

    def test_execute_known_tool(self):
        t = _dummy_tool("calc")
        t.execute.return_value = ToolResult.ok("42")
        r = _registry(t)
        result = r.execute("calc", query="2+2")
        self.assertTrue(result.success)
        self.assertEqual(result.data, "42")

    def test_execute_unknown_tool_returns_fail(self):
        r = ToolRegistry()
        result = r.execute("ghost")
        self.assertFalse(result.success)
        self.assertIn("not registered", result.error)

    def test_available_names(self):
        r = _registry(_dummy_tool("a"), _dummy_tool("b"))
        names = r.available_names()
        self.assertIn("a", names)
        self.assertIn("b", names)

    def test_contains(self):
        r = _registry(_dummy_tool("x"))
        self.assertIn("x", r)
        self.assertNotIn("y", r)

    def test_len(self):
        r = _registry(_dummy_tool("p"), _dummy_tool("q"))
        self.assertEqual(len(r), 2)

    def test_manifests_structure(self):
        t = _dummy_tool("tool_a", "Does stuff.")
        r = _registry(t)
        manifests = r.manifests()
        self.assertEqual(len(manifests), 1)
        self.assertEqual(manifests[0]["name"], "tool_a")
        self.assertIn("description", manifests[0])
        self.assertIn("args_schema", manifests[0])

    def test_manifest_text_contains_tool_name(self):
        r = _registry(_dummy_tool("search_engine", "Searches the web."))
        text = r.manifest_text()
        self.assertIn("search_engine", text)
        self.assertIn("Searches the web.", text)

    def test_overwrite_on_double_register(self):
        t1 = _dummy_tool("dup")
        t2 = _dummy_tool("dup")
        r = ToolRegistry()
        r.register(t1)
        r.register(t2)
        self.assertIs(r.get("dup"), t2)
        self.assertEqual(len(r), 1)


# ─────────────────────── IntentClassifier ────────────────────────────────────

class TestIntentClassifier(unittest.TestCase):

    def test_classifies_chat(self):
        classifier = IntentClassifier(_mock_ollama("chat"))
        self.assertEqual(classifier.classify("Hello!"), IntentTier.CHAT)

    def test_classifies_web(self):
        classifier = IntentClassifier(_mock_ollama("web"))
        self.assertEqual(classifier.classify("Fetch this URL"), IntentTier.WEB)

    def test_classifies_browser(self):
        classifier = IntentClassifier(_mock_ollama("browser"))
        self.assertEqual(classifier.classify("Login to GitHub"), IntentTier.BROWSER)

    def test_classifies_desktop(self):
        classifier = IntentClassifier(_mock_ollama("desktop"))
        self.assertEqual(classifier.classify("Open Notepad"), IntentTier.DESKTOP)

    def test_classifies_memory(self):
        classifier = IntentClassifier(_mock_ollama("memory"))
        self.assertEqual(classifier.classify("Remember my name"), IntentTier.MEMORY)

    def test_classifies_complex(self):
        classifier = IntentClassifier(_mock_ollama("complex"))
        self.assertEqual(classifier.classify("Research and summarise"), IntentTier.COMPLEX)

    def test_fallback_on_ollama_error(self):
        client = MagicMock()
        client.generate_chat_response.side_effect = RuntimeError("timeout")
        classifier = IntentClassifier(client)
        result = classifier.classify("anything")
        self.assertEqual(result, IntentTier.COMPLEX)

    def test_strips_extra_whitespace(self):
        classifier = IntentClassifier(_mock_ollama("  chat\n"))
        self.assertEqual(classifier.classify("Hi"), IntentTier.CHAT)


# ─────────────────────── ReActEngine ─────────────────────────────────────────

class TestReActEngine(unittest.TestCase):

    def _engine(self, responses: list, registry: ToolRegistry = None) -> ReActEngine:
        client = MagicMock()
        client.generate_chat_response.side_effect = responses
        return ReActEngine(client, registry or ToolRegistry(), max_steps=4)

    def test_final_answer_on_first_step(self):
        resp = json.dumps({"thought": "I know this.", "final_answer": "42"})
        engine = self._engine([resp])
        steps = engine.run("What is 6x7?", "system prompt")
        self.assertEqual(len(steps), 1)
        self.assertTrue(steps[0].is_final)
        self.assertEqual(steps[0].final_answer, "42")

    def test_action_then_final_answer(self):
        action_resp = json.dumps({
            "thought": "I need to search.",
            "action": "web_scraper",
            "action_input": {"url": "https://example.com"}
        })
        final_resp = json.dumps({"thought": "Got it.", "final_answer": "Result found."})

        tool = _dummy_tool("web_scraper")
        tool.execute.return_value = ToolResult.ok("Page content here")
        r = _registry(tool)
        engine = self._engine([action_resp, final_resp], r)

        steps = engine.run("Get example.com", "sys")
        self.assertEqual(len(steps), 2)
        self.assertFalse(steps[0].is_final)
        self.assertEqual(steps[0].tool_name, "web_scraper")
        self.assertIn("Page content", steps[0].observation)
        self.assertTrue(steps[1].is_final)

    def test_unregistered_tool_observation_is_error(self):
        action_resp = json.dumps({
            "thought": "Using ghost tool.",
            "action": "ghost_tool",
            "action_input": {}
        })
        final_resp = json.dumps({"thought": "Hmm.", "final_answer": "Could not help."})
        engine = self._engine([action_resp, final_resp])
        steps = engine.run("Do something.", "sys")
        self.assertIn("ERROR", steps[0].observation)

    def test_max_steps_forces_final(self):
        # All responses are action steps — never final
        action_resp = json.dumps({
            "thought": "Still thinking.",
            "action": "web_scraper",
            "action_input": {}
        })
        tool = _dummy_tool("web_scraper")
        r = _registry(tool)
        engine = self._engine([action_resp] * 10, r)
        steps = engine.run("Loop forever.", "sys")
        # Last step must be forced final
        self.assertTrue(steps[-1].is_final)
        self.assertIn("maximum", steps[-1].final_answer.lower())

    def test_unparseable_json_treated_as_final(self):
        engine = self._engine(["NOT JSON AT ALL"])
        steps = engine.run("Q", "sys")
        self.assertTrue(steps[-1].is_final)

    def test_format_observation_truncates_long_string(self):
        long_data = "x" * 5000
        result = ToolResult.ok(long_data)
        obs = ReActEngine._format_observation(result)
        self.assertLessEqual(len(obs), 2001)

    def test_format_observation_error(self):
        result = ToolResult.fail("something broke")
        obs = ReActEngine._format_observation(result)
        self.assertIn("ERROR", obs)
        self.assertIn("something broke", obs)

    def test_format_observation_dict(self):
        result = ToolResult.ok({"key": "value"})
        obs = ReActEngine._format_observation(result)
        self.assertIn("key", obs)

    def test_parse_llm_json_valid(self):
        raw = '{"thought": "hi", "final_answer": "there"}'
        parsed = ReActEngine._parse_llm_json(raw)
        self.assertEqual(parsed["final_answer"], "there")

    def test_parse_llm_json_with_markdown_fence(self):
        raw = '```json\n{"thought": "t", "final_answer": "f"}\n```'
        parsed = ReActEngine._parse_llm_json(raw)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["final_answer"], "f")

    def test_parse_llm_json_invalid_returns_none(self):
        self.assertIsNone(ReActEngine._parse_llm_json("not json"))


# ─────────────────────── PlannerAgent ────────────────────────────────────────

class TestPlannerAgent(unittest.TestCase):

    def _make_planner(
        self,
        intent_response: str = "chat",
        llm_responses: list = None,
        tools: list = None,
    ) -> PlannerAgent:
        client = MagicMock()
        responses = [intent_response] + (llm_responses or ["chat answer"])
        client.generate_chat_response.side_effect = responses
        client.generate_chat_response_stream.return_value = iter(["streamed chunk"])
        r = ToolRegistry()
        for t in (tools or []):
            r.register(t)
        return PlannerAgent(client, r, max_react_steps=3)

    # ── CHAT intent ───────────────────────────────────────────────────────────

    def test_chat_intent_returns_direct_answer(self):
        planner = self._make_planner("chat", ["The sky is blue."])
        result = planner.plan("What colour is the sky?")
        self.assertEqual(result.intent, IntentTier.CHAT)
        self.assertEqual(result.final_answer, "The sky is blue.")
        self.assertTrue(result.success)

    def test_chat_step_marked_final(self):
        planner = self._make_planner("chat", ["Sure!"])
        result = planner.plan("Hello!")
        self.assertEqual(len(result.steps), 1)
        self.assertTrue(result.steps[0].is_final)

    # ── Single-tool routing ───────────────────────────────────────────────────

    def test_web_intent_routes_to_web_scraper(self):
        tool = _dummy_tool("web_scraper")
        tool.execute.return_value = ToolResult.ok("Page content")
        planner = self._make_planner(
            "web",
            ['{"url": "https://example.com"}', "Here is the summary."],
            tools=[tool],
        )
        result = planner.plan("Fetch https://example.com")
        self.assertEqual(result.intent, IntentTier.WEB)
        tool.execute.assert_called_once()

    def test_desktop_intent_routes_to_os_automation(self):
        tool = _dummy_tool("os_automation")
        planner = self._make_planner(
            "desktop",
            ['{"action": "open_app", "app_name": "notepad"}', "Opened Notepad."],
            tools=[tool],
        )
        result = planner.plan("Open Notepad")
        self.assertEqual(result.intent, IntentTier.DESKTOP)
        tool.execute.assert_called_once()

    def test_single_tool_missing_falls_back_to_react(self):
        # web intent but no web_scraper registered — should fall to COMPLEX ReAct
        final = json.dumps({"thought": "T", "final_answer": "Done via react."})
        planner = self._make_planner("web", [final])
        result = planner.plan("Fetch something")
        # ReAct ran since tool missing
        self.assertTrue(result.success)

    # ── COMPLEX / ReAct ───────────────────────────────────────────────────────

    def test_complex_uses_react_loop(self):
        action = json.dumps({
            "thought": "Need to search.",
            "action": "web_scraper",
            "action_input": {"url": "https://x.com"}
        })
        final = json.dumps({"thought": "Done.", "final_answer": "Complex answer."})
        tool = _dummy_tool("web_scraper")
        planner = self._make_planner("complex", [action, final], tools=[tool])
        result = planner.plan("Research something complex")
        self.assertEqual(result.intent, IntentTier.COMPLEX)
        self.assertEqual(result.final_answer, "Complex answer.")
        self.assertEqual(len(result.steps), 2)

    def test_complex_records_tool_observation(self):
        tool = _dummy_tool("web_scraper")
        tool.execute.return_value = ToolResult.ok("Scraped data.")
        action = json.dumps({
            "thought": "Searching.",
            "action": "web_scraper",
            "action_input": {"url": "https://x.com"}
        })
        final = json.dumps({"thought": "Done.", "final_answer": "Answer."})
        planner = self._make_planner("complex", [action, final], tools=[tool])
        result = planner.plan("Research X")
        self.assertIn("Scraped data", result.steps[0].observation)

    # ── Streaming ─────────────────────────────────────────────────────────────

    def test_stream_plan_yields_intent_line(self):
        planner = self._make_planner("chat")
        chunks = list(planner.plan_stream("Hello!"))
        full = "".join(chunks)
        self.assertIn("chat", full.lower())

    def test_stream_chat_yields_llm_content(self):
        planner = self._make_planner("chat")
        planner._ollama.generate_chat_response_stream.return_value = iter(["Hello", " there"])
        chunks = list(planner.plan_stream("Hi"))
        full = "".join(chunks)
        self.assertIn("Hello", full)

    # ── Edge cases ────────────────────────────────────────────────────────────

    def test_memory_context_included_in_system_prompt(self):
        planner = self._make_planner("chat", ["Yes."])
        planner._mem_ctx = "User likes Python."
        result = planner.plan("What do I like?")
        # The system prompt passed to ollama should contain the context
        call_kwargs = planner._ollama.generate_chat_response.call_args_list
        # Check second call (first is intent classification)
        system_used = call_kwargs[1][1].get("system_prompt", "")
        self.assertIn("Python", system_used)

    def test_planner_result_failure_on_tool_error(self):
        tool = _dummy_tool("web_scraper")
        tool.execute.return_value = ToolResult.fail("Network error")
        planner = self._make_planner(
            "web",
            ['{"url": "https://x.com"}', "Could not fetch."],
            tools=[tool],
        )
        result = planner.plan("Fetch https://x.com")
        self.assertFalse(result.success)
        self.assertIn("Network error", result.error)


if __name__ == "__main__":
    unittest.main()
