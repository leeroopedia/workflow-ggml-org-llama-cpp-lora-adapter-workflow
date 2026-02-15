"""Tests for adapter validation utilities."""

import json
import tempfile
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.validation import validate_adapter_directory, validate_gguf_file


class TestValidateAdapterDirectory:
    """Tests for validate_adapter_directory."""

    def test_missing_directory(self):
        with pytest.raises(FileNotFoundError, match="does not exist"):
            validate_adapter_directory(Path("/nonexistent/path"))

    def test_missing_config(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="adapter_config.json"):
            validate_adapter_directory(tmp_path)

    def test_missing_required_fields(self, tmp_path):
        config = {"some_field": "value"}
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))
        with pytest.raises(ValueError, match="missing required field"):
            validate_adapter_directory(tmp_path)

    def test_missing_weights(self, tmp_path):
        config = {"r": 16, "lora_alpha": 32}
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))
        with pytest.raises(FileNotFoundError, match="No adapter weights"):
            validate_adapter_directory(tmp_path)

    def test_valid_safetensors_adapter(self, tmp_path):
        config = {
            "r": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "v_proj"],
        }
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))
        (tmp_path / "adapter_model.safetensors").write_bytes(b"fake")

        result = validate_adapter_directory(tmp_path)
        assert result["r"] == 16
        assert result["lora_alpha"] == 32

    def test_valid_bin_adapter(self, tmp_path):
        config = {"r": 8, "lora_alpha": 16}
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))
        (tmp_path / "adapter_model.bin").write_bytes(b"fake")

        result = validate_adapter_directory(tmp_path)
        assert result["r"] == 8


class TestValidateGgufFile:
    """Tests for validate_gguf_file."""

    def test_missing_file(self):
        assert validate_gguf_file(Path("/nonexistent/file.gguf")) is False

    def test_invalid_magic(self, tmp_path):
        f = tmp_path / "bad.gguf"
        f.write_bytes(b"BAAD")
        assert validate_gguf_file(f) is False

    def test_valid_magic(self, tmp_path):
        f = tmp_path / "good.gguf"
        f.write_bytes(b"GGUF" + b"\x00" * 100)
        assert validate_gguf_file(f) is True
