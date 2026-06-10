"""
src/plugins/__init__.py
──────────────────────────────────────────────────────────────────────────────
Exposes base plugin types and manager for easy importing.
"""

from src.plugins.base import BasePlugin, Permission, PluginContext, PluginMetadata
from src.plugins.manager import PluginManager
