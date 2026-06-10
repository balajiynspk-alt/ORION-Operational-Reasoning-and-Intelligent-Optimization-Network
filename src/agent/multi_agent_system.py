"""
src/agent/multi_agent_system.py
──────────────────────────────────────────────────────────────────────────────
ORION Multi-Agent Collaboration System.
Implements standardized message passing, blackboard shared memory,
and dynamic routing across specialized agents (Planner, Coding, Scraper, etc.).
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from threading import Lock
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class AgentRole(str, Enum):
    PLANNER = "planner"
    MEMORY = "memory"
    BROWSER = "browser"
    SCRAPER = "scraper"
    VISION = "vision"
    VOICE = "voice"
    CODING = "coding"


class MessageType(str, Enum):
    QUERY = "query"
    RESPONSE = "response"
    BROADCAST = "broadcast"
    COMMAND = "command"


@dataclass
class AgentMessage:
    sender: AgentRole
    recipient: AgentRole
    content: str
    message_type: MessageType
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


class SharedMemory:
    """Thread-safe blackboard memory accessible by all active agents."""

    def __init__(self):
        self._lock = Lock()
        self._data: Dict[str, Any] = {}

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def delete(self, key: str) -> None:
        with self._lock:
            if key in self._data:
                del self._data[key]

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


class AgentRegistry:
    """Manages active agent instances and handles postmaster message dispatching."""

    def __init__(self):
        self._agents: Dict[AgentRole, "BaseAgent"] = {}

    def register(self, role: AgentRole, agent: "BaseAgent") -> None:
        self._agents[role] = agent
        logger.info("Agent '%s' registered.", role)

    def unregister(self, role: AgentRole) -> None:
        if role in self._agents:
            del self._agents[role]
            logger.info("Agent '%s' unregistered.", role)

    def get_agent(self, role: AgentRole) -> Optional["BaseAgent"]:
        return self._agents.get(role)

    def send_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """Dispatches a message to the recipient and returns the response if generated."""
        recipient_agent = self.get_agent(message.recipient)
        if not recipient_agent:
            logger.warning("Recipient agent '%s' not registered.", message.recipient)
            return None
        return recipient_agent.receive_message(message)


class BaseAgent(ABC):
    """Abstract base class for all cooperative agents in ORION."""

    def __init__(self, role: AgentRole, registry: AgentRegistry, shared_memory: SharedMemory):
        self.role = role
        self.registry = registry
        self.shared_memory = shared_memory
        self.registry.register(self.role, self)

    @abstractmethod
    def receive_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """Handles incoming messages. Can return a response message."""
        pass

    def send_message(self, recipient: AgentRole, content: str, msg_type: MessageType) -> Optional[AgentMessage]:
        """Convenience method to dispatch messages through registry postmaster."""
        msg = AgentMessage(
            sender=self.role,
            recipient=recipient,
            content=content,
            message_type=msg_type
        )
        return self.registry.send_message(msg)


class CodingAgent(BaseAgent):
    """Specialist agent responsible for writing, testing, and debugging python scripts."""

    def receive_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        logger.info("CodingAgent received message from %s", message.sender)
        
        # In a real environment, this agent would prompt the LLM to generate script code,
        # run it in an isolated subprocess sandbox, catch stdout/errors, and reply.
        # Here we implement mock execution for unit tests and simple scripting tasks.
        if message.message_type == MessageType.COMMAND and "write" in message.content:
            # Simulate writing code
            code_snippet = (
                "def solve():\n"
                "    return 'Success output from script'\n"
            )
            self.shared_memory.set("last_compiled_code", code_snippet)
            return AgentMessage(
                sender=self.role,
                recipient=message.sender,
                content="Code written and posted to shared memory.",
                message_type=MessageType.RESPONSE
            )
        
        return AgentMessage(
            sender=self.role,
            recipient=message.sender,
            content=f"CodingAgent processed query: {message.content[:50]}...",
            message_type=MessageType.RESPONSE
        )


class PlannerAgentWrapper(BaseAgent):
    """Planner wrapper to act as coordinator routing goals to specialized agents."""

    def receive_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        logger.info("PlannerAgentWrapper received goal query from %s", message.sender)
        # Delegate tasks
        if "code" in message.content or "script" in message.content:
            res = self.send_message(
                recipient=AgentRole.CODING,
                content="Please write a python script to parse inputs.",
                msg_type=MessageType.COMMAND
            )
            return AgentMessage(
                sender=self.role,
                recipient=message.sender,
                content=f"Planner coordinated delegation. Coding Response: {res.content if res else 'None'}",
                message_type=MessageType.RESPONSE
            )
        
        return AgentMessage(
            sender=self.role,
            recipient=message.sender,
            content="PlannerAgentWrapper processed generic request.",
            message_type=MessageType.RESPONSE
        )


class GenericAgentWrapper(BaseAgent):
    """Generic wrapper for Memory, Browser, Scraper, Vision, and Voice wrappers."""

    def receive_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        logger.info("%s received message from %s", self.role, message.sender)
        return AgentMessage(
            sender=self.role,
            recipient=message.sender,
            content=f"{self.role} processed message successfully.",
            message_type=MessageType.RESPONSE
        )


class MultiAgentOrchestrator:
    """Manages the lifecycle and collaboration loops of the Multi-Agent System."""

    def __init__(self):
        self.registry = AgentRegistry()
        self.shared_memory = SharedMemory()
        
        # Instantiate and register all 7 required agents
        self.planner = PlannerAgentWrapper(AgentRole.PLANNER, self.registry, self.shared_memory)
        self.coding = CodingAgent(AgentRole.CODING, self.registry, self.shared_memory)
        
        self.memory = GenericAgentWrapper(AgentRole.MEMORY, self.registry, self.shared_memory)
        self.browser = GenericAgentWrapper(AgentRole.BROWSER, self.registry, self.shared_memory)
        self.scraper = GenericAgentWrapper(AgentRole.SCRAPER, self.registry, self.shared_memory)
        self.vision = GenericAgentWrapper(AgentRole.VISION, self.registry, self.shared_memory)
        self.voice = GenericAgentWrapper(AgentRole.VOICE, self.registry, self.shared_memory)

    def route_user_goal(self, goal: str) -> str:
        """Entry point routing the user goal to the Planner Coordinator."""
        logger.info("Routing user goal to multi-agent network: %s", goal)
        msg = AgentMessage(
            sender=AgentRole.VOICE,  # e.g., incoming voice or chat interface
            recipient=AgentRole.PLANNER,
            content=goal,
            message_type=MessageType.QUERY
        )
        response = self.registry.send_message(msg)
        return response.content if response else "No response generated by agent network."
