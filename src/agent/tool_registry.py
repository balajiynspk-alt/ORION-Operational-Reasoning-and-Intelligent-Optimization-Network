"""
src/agent/tool_registry.py
──────────────────────────────────────────────────────────────────────────────
Central registry that holds every BaseTool instance available to the planner.

Responsibilities:
  • Register / deregister tools at runtime.
  • Look up tools by name.
  • Export tool manifests (name + description + schema) for LLM consumption.
"""

import logging
from typing import Dict, List, Optional

from src.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class ToolRegistry:
    """
    Key-value store mapping tool name → BaseTool instance.

    Usage:
        registry = ToolRegistry()
        registry.register(WebScraper())
        registry.register(WebBrowserTool())
        tool = registry.get("web_scraper")
        result = tool.execute(url="https://example.com")
    """

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Adds a tool to the registry (overwrites if same name)."""
        self._tools[tool.name] = tool
        logger.info("Registered tool: '%s'", tool.name)

    def deregister(self, name: str) -> None:
        """Removes a tool by name (silently ignores missing names)."""
        self._tools.pop(name, None)

    def get(self, name: str) -> Optional[BaseTool]:
        """Returns the tool instance for *name*, or None if not registered."""
        return self._tools.get(name)

    def execute(self, name: str, **kwargs) -> ToolResult:
        """
        Convenience: look up tool and call execute() in one step.
        Returns ToolResult.fail if the tool is not registered.
        """
        tool = self.get(name)
        if not tool:
            return ToolResult.fail(
                f"Tool '{name}' is not registered. "
                f"Available: {self.available_names()}"
            )
        return tool.execute(**kwargs)

    def available_names(self) -> List[str]:
        return list(self._tools.keys())

    def manifests(self) -> List[Dict]:
        """
        Returns a list of tool descriptor dicts for injection into the
        LLM system prompt so the planner knows what tools exist.
        """
        return [
            {
                "name": t.name,
                "description": t.description,
                "args_schema": t.args_schema,
            }
            for t in self._tools.values()
        ]

    def manifest_text(self) -> str:
        """
        Formats all tool manifests as a compact numbered text block
        suitable for a system prompt.
        """
        lines = ["Available Tools:"]
        for i, m in enumerate(self.manifests(), 1):
            lines.append(f"\n[{i}] {m['name']}")
            lines.append(f"    Description: {m['description']}")
            props = m["args_schema"].get("properties", {})
            required = m["args_schema"].get("required", [])
            arg_strs = []
            for k, v in props.items():
                suffix = " (required)" if k in required else ""
                arg_strs.append(f"{k}: {v.get('type','any')}{suffix}")
            if arg_strs:
                lines.append(f"    Args: {', '.join(arg_strs)}")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
