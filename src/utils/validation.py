"""
Validation helpers for adapter files and model compatibility.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def validate_adapter_directory(adapter_dir: Path) -> dict[str, Any]:
    """Validate that a directory contains a valid LoRA adapter.

    Checks for the presence of required files and reads adapter configuration.

    Args:
        adapter_dir: Path to the adapter directory.

    Returns:
        Parsed adapter_config.json as a dictionary.

    Raises:
        FileNotFoundError: If required files are missing.
        ValueError: If the adapter config is malformed.
    """
    adapter_dir = Path(adapter_dir)
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter_dir}")

    config_path = adapter_dir / "adapter_config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"adapter_config.json not found in {adapter_dir}. "
            "Ensure this is a valid PEFT LoRA adapter directory."
        )

    with open(config_path, "r") as f:
        config = json.load(f)

    # Check required fields
    required_fields = ["r", "lora_alpha"]
    for field in required_fields:
        if field not in config:
            raise ValueError(
                f"adapter_config.json is missing required field '{field}'"
            )

    # Check for weight files
    safetensors_path = adapter_dir / "adapter_model.safetensors"
    bin_path = adapter_dir / "adapter_model.bin"
    if not safetensors_path.exists() and not bin_path.exists():
        raise FileNotFoundError(
            f"No adapter weights found in {adapter_dir}. "
            "Expected adapter_model.safetensors or adapter_model.bin"
        )

    weight_format = "safetensors" if safetensors_path.exists() else "bin"
    logger.info(
        "Valid adapter found: rank=%d, alpha=%s, format=%s",
        config["r"],
        config["lora_alpha"],
        weight_format,
    )

    return config


def validate_gguf_file(gguf_path: Path) -> bool:
    """Check if a file is a valid GGUF file by reading its magic bytes.

    Args:
        gguf_path: Path to the potential GGUF file.

    Returns:
        True if the file has a valid GGUF header.
    """
    gguf_path = Path(gguf_path)
    if not gguf_path.exists():
        logger.error("File does not exist: %s", gguf_path)
        return False

    with open(gguf_path, "rb") as f:
        magic = f.read(4)

    # GGUF magic bytes: "GGUF" in little-endian
    if magic == b"GGUF":
        logger.debug("Valid GGUF file: %s", gguf_path)
        return True

    logger.error(
        "Not a valid GGUF file: %s (magic bytes: %s)", gguf_path, magic.hex()
    )
    return False
