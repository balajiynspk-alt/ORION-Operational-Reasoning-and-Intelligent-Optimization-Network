"""
src/agent/ai_team.py
──────────────────────────────────────────────────────────────────────────────
AI Team Collaboration System.
Implements specialized roles (CTO, ML, Backend, Frontend, QA, DevOps) working
together on software pipelines using a shared blackboard memory.
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from threading import Lock
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class TeamMemberRole(str, Enum):
    CTO = "cto"
    ML_ENGINEER = "ml_engineer"
    BACKEND = "backend"
    FRONTEND = "frontend"
    QA = "qa"
    DEVOPS = "devops"


@dataclass
class TeamMessage:
    sender: TeamMemberRole
    recipient: TeamMemberRole
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


class TeamSharedMemory:
    """Thread-safe team blackboard for sharing code blocks and design deliverables."""

    def __init__(self):
        self._lock = Lock()
        self._blackboard: Dict[str, Any] = {}

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._blackboard[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._blackboard.get(key, default)

    def get_all(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._blackboard)


class TeamRegistry:
    """Registers team members and dispatches organizational messages."""

    def __init__(self):
        self._members: Dict[TeamMemberRole, "BaseTeamMember"] = {}

    def register(self, role: TeamMemberRole, member: "BaseTeamMember") -> None:
        self._members[role] = member
        logger.info("Team member registered: %s", role)

    def send_message(self, message: TeamMessage) -> Optional[TeamMessage]:
        recipient = self._members.get(message.recipient)
        if not recipient:
            logger.warning("Recipient team member '%s' not registered.", message.recipient)
            return None
        return recipient.receive_message(message)


class BaseTeamMember(ABC):
    """Abstract base class for all collaborative team members."""

    def __init__(self, role: TeamMemberRole, registry: TeamRegistry, shared_memory: TeamSharedMemory):
        self.role = role
        self.registry = registry
        self.shared_memory = shared_memory
        self.registry.register(self.role, self)

    @abstractmethod
    def receive_message(self, message: TeamMessage) -> Optional[TeamMessage]:
        """Handles incoming work task. Can return a completion result."""
        pass

    def send_message(self, recipient: TeamMemberRole, content: str) -> Optional[TeamMessage]:
        """Sends a task to another team member."""
        msg = TeamMessage(sender=self.role, recipient=recipient, content=content)
        return self.registry.send_message(msg)


class CTOAgent(BaseTeamMember):
    """Orchestrator team member that breaks goals into dev/ops tasks and monitors progress."""

    def receive_message(self, message: TeamMessage) -> Optional[TeamMessage]:
        logger.info("CTO received goal: %s", message.content)
        
        # 1. Delegate Backend code
        self.send_message(
            recipient=TeamMemberRole.BACKEND,
            content="Build API server structure."
        )

        # 2. Delegate Frontend code
        self.send_message(
            recipient=TeamMemberRole.FRONTEND,
            content="Build client UI landing page."
        )

        # 3. Delegate QA validation
        self.send_message(
            recipient=TeamMemberRole.QA,
            content="Generate unit tests for API."
        )

        # 4. Delegate DevOps configs
        self.send_message(
            recipient=TeamMemberRole.DEVOPS,
            content="Create Dockerfile deployment configs."
        )

        return TeamMessage(
            sender=self.role,
            recipient=message.sender,
            content="CTO finished coordinating team tasks.",
            metadata={"status": "completed"}
        )


class BackendAgent(BaseTeamMember):
    """Writes REST server endpoints and db connections."""

    def receive_message(self, message: TeamMessage) -> Optional[TeamMessage]:
        logger.info("BackendAgent received task: %s", message.content)
        code = "from fastapi import FastAPI\napp = FastAPI()\n@app.get('/')\ndef index(): return 'Hello'"
        self.shared_memory.set("backend_code", code)
        return TeamMessage(
            sender=self.role,
            recipient=message.sender,
            content="Backend API written.",
            metadata={"status": "completed"}
        )


class FrontendAgent(BaseTeamMember):
    """Writes UI styling sheets and layouts."""

    def receive_message(self, message: TeamMessage) -> Optional[TeamMessage]:
        logger.info("FrontendAgent received task: %s", message.content)
        code = "const App = () => <h1>Welcome to Orion Center</h1>;"
        self.shared_memory.set("frontend_code", code)
        return TeamMessage(
            sender=self.role,
            recipient=message.sender,
            content="Frontend UI components written.",
            metadata={"status": "completed"}
        )


class QAAgent(BaseTeamMember):
    """Writes unit testing blocks matching developments."""

    def receive_message(self, message: TeamMessage) -> Optional[TeamMessage]:
        logger.info("QAAgent received task: %s", message.content)
        code = "def test_app(): assert app.get('/') == 'Hello'"
        self.shared_memory.set("qa_test_code", code)
        return TeamMessage(
            sender=self.role,
            recipient=message.sender,
            content="QA Test Suite written.",
            metadata={"status": "completed"}
        )


class DevOpsAgent(BaseTeamMember):
    """Writes Docker setups and deployment pipelines."""

    def receive_message(self, message: TeamMessage) -> Optional[TeamMessage]:
        logger.info("DevOpsAgent received task: %s", message.content)
        code = "FROM python:3.13\nCOPY . /app\nRUN pip install -r requirements.txt"
        self.shared_memory.set("devops_dockerfile", code)
        return TeamMessage(
            sender=self.role,
            recipient=message.sender,
            content="DevOps configuration compiled.",
            metadata={"status": "completed"}
        )


class MLEngineerAgent(BaseTeamMember):
    """Writes Machine Learning model setup files."""

    def receive_message(self, message: TeamMessage) -> Optional[TeamMessage]:
        logger.info("MLEngineerAgent received task: %s", message.content)
        code = "import torch\nmodel = torch.nn.Linear(10, 2)"
        self.shared_memory.set("ml_code", code)
        return TeamMessage(
            sender=self.role,
            recipient=message.sender,
            content="ML training pipeline generated.",
            metadata={"status": "completed"}
        )


class AITeamOrchestrator:
    """Entry coordinator that spins up the engineering team registry and runs product runs."""

    def __init__(self):
        self.registry = TeamRegistry()
        self.shared_memory = TeamSharedMemory()

        # Instantiate all 6 team member agents
        self.cto = CTOAgent(TeamMemberRole.CTO, self.registry, self.shared_memory)
        self.backend = BackendAgent(TeamMemberRole.BACKEND, self.registry, self.shared_memory)
        self.frontend = FrontendAgent(TeamMemberRole.FRONTEND, self.registry, self.shared_memory)
        self.qa = QAAgent(TeamMemberRole.QA, self.registry, self.shared_memory)
        self.devops = DevOpsAgent(TeamMemberRole.DEVOPS, self.registry, self.shared_memory)
        self.ml = MLEngineerAgent(TeamMemberRole.ML_ENGINEER, self.registry, self.shared_memory)

    def execute_team_project(self, project_goal: str) -> Dict[str, Any]:
        """CTO coordinates division of tasks, outputs results."""
        logger.info("Launching team project run: %s", project_goal)
        msg = TeamMessage(
            sender=TeamMemberRole.CTO, # trigger self coordination
            recipient=TeamMemberRole.CTO,
            content=project_goal
        )
        self.registry.send_message(msg)
        return self.shared_memory.get_all()
