"""
src/plugins/manager.py
──────────────────────────────────────────────────────────────────────────────
Plugin manager responsible for loading, unloading, safety checks, and hot-swaps.
"""

import importlib.util
import json
import logging
import os
import sys
from typing import Dict, List, Optional, Set

from src.plugins.base import BasePlugin, Permission, PluginContext, PluginMetadata

logger = logging.getLogger(__name__)


class PluginManager:
    """
    Handles discovery, security validation, runtime loading,
    and lifecycle management of ORION skills.
    """

    def __init__(
        self,
        context: PluginContext,
        allowed_permissions: Optional[Set[Permission]] = None,
        plugins_dir: str = "src/plugins/active",
    ):
        self.context = context
        self.plugins_dir = os.path.abspath(plugins_dir)
        # Defaults to allowing all permissions if not explicitly restricted
        self.allowed_permissions = (
            allowed_permissions
            if allowed_permissions is not None
            else set(Permission)
        )
        self.loaded_plugins: Dict[str, BasePlugin] = {}

    def discover_plugins(self) -> List[str]:
        """Scans the plugins directory and returns names of directories containing a manifest."""
        if not os.path.exists(self.plugins_dir):
            os.makedirs(self.plugins_dir, exist_ok=True)
            return []

        discovered = []
        for name in os.listdir(self.plugins_dir):
            path = os.path.join(self.plugins_dir, name)
            if os.path.isdir(path):
                manifest_path = os.path.join(path, "manifest.json")
                if os.path.exists(manifest_path):
                    discovered.append(name)
        return discovered

    def load_plugin(self, dir_name: str) -> Optional[BasePlugin]:
        """
        Dynamically imports, instantiates, and initializes a single plugin.
        Verifies permissions before execution.
        """
        plugin_path = os.path.join(self.plugins_dir, dir_name)
        manifest_file = os.path.join(plugin_path, "manifest.json")

        if not os.path.exists(manifest_file):
            logger.warning("Manifest not found for plugin '%s'. Skipping.", dir_name)
            return None

        try:
            # 1. Parse manifest
            with open(manifest_file, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
            metadata = PluginMetadata.from_dict(manifest_data)

            # 2. Check Permissions
            for perm in metadata.permissions:
                if perm not in self.allowed_permissions:
                    raise PermissionError(
                        f"Plugin '{metadata.name}' requests permission '{perm}' "
                        f"which is blocked by safety configuration."
                    )

            # 3. Dynamic Import
            # Locates the __init__.py file of the package
            init_file = os.path.join(plugin_path, "__init__.py")
            if not os.path.exists(init_file):
                logger.warning("No __init__.py in plugin '%s'. Skipping.", dir_name)
                return None

            module_name = f"src.plugins.active.{dir_name}"
            spec = importlib.util.spec_from_file_location(module_name, init_file)
            if not spec or not spec.loader:
                logger.warning("Failed to create module spec for '%s'.", dir_name)
                return None

            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)

            # 4. Instantiate and initialize
            # Search the module for subclasses of BasePlugin
            plugin_class = None
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if (
                    isinstance(attr, type)
                    and issubclass(attr, BasePlugin)
                    and attr is not BasePlugin
                ):
                    plugin_class = attr
                    break

            if not plugin_class:
                logger.warning("No BasePlugin subclass found in '%s'.", dir_name)
                return None

            # Instantiate plugin
            plugin_instance = plugin_class(metadata=metadata)
            plugin_instance.initialize(self.context)

            self.loaded_plugins[metadata.name] = plugin_instance
            logger.info("Plugin '%s' (v%s) loaded successfully.", metadata.name, metadata.version)
            return plugin_instance

        except Exception as exc:
            logger.error("Error loading plugin '%s': %s", dir_name, exc)
            return None

    def unload_plugin(self, name: str) -> bool:
        """Gracefully shuts down and removes a plugin from active memory."""
        plugin = self.loaded_plugins.get(name)
        if not plugin:
            return False

        try:
            plugin.shutdown()
            del self.loaded_plugins[name]
            logger.info("Plugin '%s' unloaded.", name)
            return True
        except Exception as exc:
            logger.error("Error unloading plugin '%s': %s", name, exc)
            return False

    def reload_plugin(self, name: str, dir_name: str) -> Optional[BasePlugin]:
        """Hot-reloads a plugin (unloads first, then re-loads from files)."""
        self.unload_plugin(name)
        return self.load_plugin(dir_name)

    def load_all(self) -> int:
        """Discovers and loads all plugins from the directory."""
        discovered = self.discover_plugins()
        loaded_count = 0
        for name in discovered:
            plugin = self.load_plugin(name)
            if plugin:
                loaded_count += 1
        return loaded_count

    def unload_all(self) -> None:
        """Unloads all currently loaded plugins."""
        names = list(self.loaded_plugins.keys())
        for name in names:
            self.unload_plugin(name)
