"""Tests for configuration loading."""

from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import load_config, merge_config


class TestLoadConfig:
    """Tests for load_config."""

    def test_load_default_config(self):
        config = load_config()
        assert isinstance(config, dict)
        assert "conversion" in config
        assert "merge" in config

    def test_load_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_config(Path("/nonexistent/config.yaml"))


class TestMergeConfig:
    """Tests for merge_config."""

    def test_simple_merge(self):
        base = {"a": 1, "b": 2}
        overrides = {"b": 3, "c": 4}
        result = merge_config(base, overrides)
        assert result == {"a": 1, "b": 3, "c": 4}

    def test_nested_merge(self):
        base = {"outer": {"a": 1, "b": 2}}
        overrides = {"outer": {"b": 3, "c": 4}}
        result = merge_config(base, overrides)
        assert result == {"outer": {"a": 1, "b": 3, "c": 4}}

    def test_override_replaces_non_dict(self):
        base = {"a": {"nested": 1}}
        overrides = {"a": "flat"}
        result = merge_config(base, overrides)
        assert result == {"a": "flat"}
