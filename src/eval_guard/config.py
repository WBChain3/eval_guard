"""Load benchmark configuration from config.yaml.

Provides a single source of truth for questions, thresholds, and baseline
values.  Changing the YAML does not require code edits.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


_CONFIG_CACHE: dict[str, Any] | None = None


def load_config(force_reload: bool = False) -> dict[str, Any]:
    """Return the parsed config.yaml as a dict.

    Loads once and caches.  Pass ``force_reload=True`` to invalidate.
    """
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None and not force_reload:
        return _CONFIG_CACHE

    path = Path(__file__).with_name("config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        _CONFIG_CACHE = yaml.safe_load(f)
    return _CONFIG_CACHE
