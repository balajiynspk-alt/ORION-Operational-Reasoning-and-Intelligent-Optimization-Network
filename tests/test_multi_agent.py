"""
tests/test_multi_agent.py — Unit tests for the Multi-Agent Collaboration System.
"""

import unittest

from src.agent.multi_agent_system import (
    AgentMessage,
    AgentRegistry,
    AgentRole,
    CodingAgent,
    MessageType,
    MultiAgentOrchestrator,
    SharedMemory,
)


class TestMultiAgentSystem(unittest.TestCase):

    def setUp(self):
        self.orchestrator = MultiAgentOrchestrator()

    def test_shared_memory_blackboard(self):
        """Verifies shared memory thread-safe storage."""
        mem = self.orchestrator.shared_memory
        mem.set("test_key", "test_value")
        self.assertEqual(mem.get("test_key"), "test_value")
        
        mem.delete("test_key")
        self.assertIsNone(mem.get("test_key"))

    def test_agent_registry_routing(self):
        """Checks registration and message delivery routing."""
        reg = self.orchestrator.registry
        
        # Dispatch command to Coding Agent
        msg = AgentMessage(
            sender=AgentRole.PLANNER,
            recipient=AgentRole.CODING,
            content="write a parsing helper script",
            message_type=MessageType.COMMAND
        )
        
        response = reg.send_message(msg)
        self.assertIsNotNone(response)
        self.assertEqual(response.sender, AgentRole.CODING)
        self.assertEqual(response.recipient, AgentRole.PLANNER)
        self.assertEqual(response.content, "Code written and posted to shared memory.")

        # Check compiled code was written to SharedMemory
        compiled = self.orchestrator.shared_memory.get("last_compiled_code")
        self.assertIn("def solve()", compiled)

    def test_orchestrator_delegation_loop(self):
        """Checks that Planner coordinates goals and delegates coding tasks."""
        # Goal containing 'script' triggers delegation to Coding Agent
        res = self.orchestrator.route_user_goal("Write a script to automate files.")
        self.assertIn("Code written and posted to shared memory.", res)

        # Generic goal should not delegate
        res_generic = self.orchestrator.route_user_goal("Research AI models.")
        self.assertIn("processed generic request", res_generic)

    def test_generic_agent_wrappers(self):
        """Validates communication protocols of Scraper, Vision, and Voice wrappers."""
        reg = self.orchestrator.registry
        
        roles = [AgentRole.MEMORY, AgentRole.BROWSER, AgentRole.SCRAPER, AgentRole.VISION, AgentRole.VOICE]
        for role in roles:
            msg = AgentMessage(
                sender=AgentRole.PLANNER,
                recipient=role,
                content="test check",
                message_type=MessageType.QUERY
            )
            res = reg.send_message(msg)
            self.assertIsNotNone(res)
            self.assertEqual(res.sender, role)
            self.assertIn("processed message successfully", res.content)


if __name__ == "__main__":
    unittest.main()
