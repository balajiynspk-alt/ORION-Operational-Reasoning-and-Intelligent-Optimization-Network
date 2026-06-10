"""
src/agent/config_loader.py
──────────────────────────────────────────────────────────────────────────────
Loads config/config.yaml and exposes strongly-typed accessors,
providing safe defaults when a key is absent.
"""

import os
import yaml
from typing import Any, Optional

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "config", "config.yaml")

def _load_raw() -> dict:
    path = os.path.abspath(_CONFIG_PATH)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

_RAW: dict = _load_raw()

def get(section: str, key: str, default: Any = None) -> Any:
    """Fetches config[section][key] with a safe default."""
    return _RAW.get(section, {}).get(key, default)
