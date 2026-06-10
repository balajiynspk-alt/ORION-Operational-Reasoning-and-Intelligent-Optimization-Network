"""
tests/test_ai_team.py — Unit tests for the AI Team Collaboration System.
"""

import unittest

from src.agent.ai_team import AITeamOrchestrator, TeamMessage, TeamMemberRole


class TestAITeamCollaboration(unittest.TestCase):

    def setUp(self):
        self.orchestrator = AITeamOrchestrator()

    def test_team_registration(self):
        """Checks registration of all 6 team roles."""
        reg = self.orchestrator.registry
        self.assertIsNotNone(reg._members.get(TeamMemberRole.CTO))
        self.assertIsNotNone(reg._members.get(TeamMemberRole.BACKEND))
        self.assertIsNotNone(reg._members.get(TeamMemberRole.FRONTEND))
        self.assertIsNotNone(reg._members.get(TeamMemberRole.QA))
        self.assertIsNotNone(reg._members.get(TeamMemberRole.DEVOPS))
        self.assertIsNotNone(reg._members.get(TeamMemberRole.ML_ENGINEER))

    def test_cto_task_delegation_loop(self):
        """Verifies project runs split tasks, and write development codes to shared blackboard."""
        artifacts = self.orchestrator.execute_team_project("Build client landing page API")
        
        # Check backend wrote FastAPI code
        self.assertIn("backend_code", artifacts)
        self.assertIn("fastapi", artifacts["backend_code"].lower())

        # Check frontend wrote app component HTML/JS
        self.assertIn("frontend_code", artifacts)
        self.assertIn("<h1>", artifacts["frontend_code"])

        # Check QA wrote assertions
        self.assertIn("qa_test_code", artifacts)
        self.assertIn("assert app.get", artifacts["qa_test_code"])

        # Check DevOps compiled deployment docker setups
        self.assertIn("devops_dockerfile", artifacts)
        self.assertIn("FROM python:3.13", artifacts["devops_dockerfile"])

    def test_inter_agent_direct_messaging(self):
        """Checks manual task delegation and outputs."""
        backend = self.orchestrator.backend
        
        # Backend requests ML pipeline
        res = backend.send_message(
            recipient=TeamMemberRole.ML_ENGINEER,
            content="Generate weights classifier model."
        )
        self.assertIsNotNone(res)
        self.assertEqual(res.sender, TeamMemberRole.ML_ENGINEER)
        
        # Verify ML code was generated in shared memory
        artifacts = self.orchestrator.shared_memory.get_all()
        self.assertIn("ml_code", artifacts)
        self.assertIn("torch", artifacts["ml_code"])


if __name__ == "__main__":
    unittest.main()
