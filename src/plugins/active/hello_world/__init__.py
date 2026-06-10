"""
src/plugins/active/hello_world/__init__.py
──────────────────────────────────────────────────────────────────────────────
HelloWorldPlugin implementation.
"""

import logging
from src.plugins.base import BasePlugin

logger = logging.getLogger(__name__)


class HelloWorldPlugin(BasePlugin):
    """Simple plugin that prints messages and has basic execute returns."""

    def on_load(self) -> None:
        logger.info("HelloWorldPlugin on_load executed.")

    def execute(self, user_name: str = "User") -> str:
        logger.info("HelloWorldPlugin execute called with user_name=%s", user_name)
        return f"Hello, {user_name}! Greetings from the ORION plugin framework."

    def on_unload(self) -> None:
        logger.info("HelloWorldPlugin on_unload executed.")
