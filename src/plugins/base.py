"""
src/plugins/base.py
──────────────────────────────────────────────────────────────────────────────
Core plugin interface and permission definitions for the ORION Skill System.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class Permission(str, Enum):
    """Execution permissions requested by plugins to protect host systems."""
    DATABASE_READ = "database_read"
    DATABASE_WRITE = "database_write"
    NETWORK = "network"
    SUBPROCESS = "subprocess"
    OS_CONTROL = "os_control"


@dataclass
class PluginMetadata:
    """Metadata detailing the plugin identity, requirements, and permissions."""
    name: str
    version: str
    author: str
    description: str
    permissions: List[Permission] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PluginMetadata":
        """Loads metadata from raw manifest dictionaries."""
        perms = [Permission(p) for p in data.get("permissions", [])]
        return cls(
            name=data.get("name", "Unknown"),
            version=data.get("version", "1.0.0"),
            author=data.get("author", "Anonymous"),
            description=data.get("description", ""),
            permissions=perms,
        )


@dataclass
class PluginContext:
    """System context injected into plugins during initialization."""
    db_manager: Any
    ollama_client: Any
    rag_engine: Optional[Any] = None
    config: Dict[str, Any] = field(default_factory=dict)


class BasePlugin(ABC):
    """
    Abstract Base Class for all ORION plugins / skills.
    Plugins must implement this class to be discoverable and loadable at runtime.
    """

    def __init__(self, metadata: PluginMetadata):
        self.metadata = metadata
        self.context: Optional[PluginContext] = None
        self._enabled = False

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def initialize(self, context: PluginContext) -> None:
        """Injects dependencies and runs the lifecycle on_load hook."""
        self.context = context
        try:
            self.on_load()
            self._enabled = True
        except Exception as exc:
            self._enabled = False
            raise RuntimeError(f"Failed to initialize plugin '{self.metadata.name}': {exc}") from exc

    def shutdown(self) -> None:
        """Runs the lifecycle cleanup hook."""
        if self._enabled:
            try:
                self.on_unload()
            except Exception:
                pass
            self._enabled = False

    @abstractmethod
    def on_load(self) -> None:
        """Lifecycle hook triggered during loading. Perform connections setup here."""
        pass

    @abstractmethod
    def execute(self, *args, **kwargs) -> Any:
        """Execute the skill core operation. Returns plugin execution results."""
        pass

    @abstractmethod
    def on_unload(self) -> None:
        """Lifecycle hook triggered during unloading. Release resources here."""
        pass
