"""
src/tools/base.py
──────────────────────────────────────────────────────────────────────────────
Abstract base class for all agent-executable tools.

Every tool must expose:
  • name        — unique machine-readable identifier used by the orchestrator
  • description — plain-English explanation shown to the LLM for tool selection
  • args_schema  — JSON-Schema dict describing required/optional arguments
  • execute()   — the callable that performs the actual work

Returning a consistent ToolResult ensures the orchestrator never has to
understand the internal structure of individual tool outputs.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class ToolResult:
    """
    Standardised return type for all tool executions.

    Attributes:
        success:  False if the tool encountered a fatal error.
        data:     Arbitrary payload — text, list, dict, etc.
        error:    Human-readable error message when success=False.
        metadata: Extra context (e.g. source URL, element count, timing).
    """
    success: bool
    data: Any = None
    error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def ok(cls, data: Any, metadata: Dict[str, Any] = None) -> "ToolResult":
        """Convenience constructor for a successful result."""
        return cls(success=True, data=data, metadata=metadata or {})

    @classmethod
    def fail(cls, error: str, metadata: Dict[str, Any] = None) -> "ToolResult":
        """Convenience constructor for a failed result."""
        return cls(success=False, error=error, metadata=metadata or {})


class BaseTool(ABC):
    """Abstract interface that every agent tool must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique snake_case identifier for this tool."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Natural-language description shown to the LLM for tool selection."""

    @property
    @abstractmethod
    def args_schema(self) -> Dict[str, Any]:
        """
        JSON-Schema describing the arguments accepted by execute().
        Used by the orchestrator to validate inputs before dispatch.
        """

    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """
        Runs the tool with the provided keyword arguments.

        Returns:
            ToolResult — always returns rather than raising, so the
            orchestrator can gracefully handle failures in the ReAct loop.
        """
