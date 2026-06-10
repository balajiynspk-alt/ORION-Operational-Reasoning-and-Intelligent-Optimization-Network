"""
tests/test_plugins.py — Unit tests for ORION Skills and Plugin Framework.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock

from src.plugins.base import Permission, PluginContext, PluginMetadata
from src.plugins.manager import PluginManager


class TestPluginSystem(unittest.TestCase):

    def setUp(self):
        # Create a mock context
        self.mock_db = MagicMock()
        self.mock_ollama = MagicMock()
        self.context = PluginContext(
            db_manager=self.mock_db,
            ollama_client=self.mock_ollama
        )
        # We can test the actual hello_world plugin in the active folder
        self.manager = PluginManager(
            context=self.context,
            plugins_dir="src/plugins/active"
        )

    def test_plugin_discovery(self):
        """Verifies that manager discovers subdirectories containing manifests."""
        discovered = self.manager.discover_plugins()
        self.assertIn("hello_world", discovered)

    def test_plugin_load_and_execute(self):
        """Checks loading a plugin, executing its body, and unloading."""
        plugin = self.manager.load_plugin("hello_world")
        self.assertIsNotNone(plugin)
        self.assertEqual(plugin.metadata.name, "HelloWorldPlugin")
        self.assertTrue(plugin.is_enabled)

        # Run execute
        res = plugin.execute(user_name="Alice")
        self.assertEqual(res, "Hello, Alice! Greetings from the ORION plugin framework.")

        # Unload
        success = self.manager.unload_plugin("HelloWorldPlugin")
        self.assertTrue(success)
        self.assertNotIn("HelloWorldPlugin", self.manager.loaded_plugins)

    def test_permission_guard_blocks_unauthorized_plugin(self):
        """Tests that manager raises PermissionError if a plugin requests an unallowed permission."""
        # Create a restricted manager that only allows OS_CONTROL
        restricted_manager = PluginManager(
            context=self.context,
            allowed_permissions={Permission.OS_CONTROL},
            plugins_dir="src/plugins/active"
        )
        
        # hello_world requires NETWORK ('network' permission)
        # This should raise a PermissionError or return None (caught inside load_plugin log)
        plugin = restricted_manager.load_plugin("hello_world")
        self.assertIsNone(plugin)

    def test_hot_reloading(self):
        """Checks that hot-reloading a plugin works correctly."""
        plugin1 = self.manager.load_plugin("hello_world")
        self.assertIsNotNone(plugin1)

        plugin2 = self.manager.reload_plugin("HelloWorldPlugin", "hello_world")
        self.assertIsNotNone(plugin2)
        self.assertTrue(plugin2.is_enabled)


if __name__ == "__main__":
    unittest.main()
