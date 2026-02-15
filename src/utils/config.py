"""
Configuration loading utilities.

Loads YAML configuration files and merges with CLI overrides.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "default.yaml"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to a YAML config file. If None, loads the default config.

    Returns:
        Dictionary of configuration values.
    """
    path = config_path or DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    logger.debug("Loaded configuration from %s", path)
    return config or {}


def merge_config(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge two configuration dictionaries.

    Values in `overrides` take precedence. Nested dicts are merged recursively.

    Args:
        base: Base configuration dictionary.
        overrides: Override values to apply on top.

    Returns:
        Merged configuration dictionary.
    """
    merged = base.copy()
    for key, value in overrides.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged
