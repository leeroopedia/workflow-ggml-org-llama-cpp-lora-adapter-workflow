"""
Step 1: Obtain LoRA Adapter

Download a LoRA adapter from HuggingFace Hub or validate a local adapter directory.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def download_adapter(
    adapter_id: str,
    output_dir: Path | None = None,
    allow_patterns: list[str] | None = None,
) -> Path:
    """Download a LoRA adapter from HuggingFace Hub.

    Args:
        adapter_id: HuggingFace model/adapter ID (e.g., "username/my-lora-adapter").
        output_dir: Directory to save the adapter. If None, uses HF cache.
        allow_patterns: File patterns to download. Defaults to adapter config and weights.

    Returns:
        Path to the downloaded adapter directory.

    Raises:
        ImportError: If huggingface_hub is not installed.
        RuntimeError: If download fails.

    Example:
        >>> adapter_dir = download_adapter("username/my-lora-adapter")
        >>> print(adapter_dir)
        /home/user/.cache/huggingface/hub/models--username--my-lora-adapter/...
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError(
            "huggingface_hub is required to download adapters. "
            "Install it with: pip install huggingface_hub"
        )

    if allow_patterns is None:
        allow_patterns = [
            "adapter_config.json",
            "adapter_model.safetensors",
            "adapter_model.bin",
            "tokenizer*",
            "special_tokens_map.json",
        ]

    logger.info("Downloading adapter '%s' from HuggingFace Hub...", adapter_id)

    kwargs: dict[str, Any] = {
        "repo_id": adapter_id,
        "allow_patterns": allow_patterns,
    }
    if output_dir is not None:
        kwargs["local_dir"] = str(output_dir)

    try:
        local_path = snapshot_download(**kwargs)
    except Exception as e:
        raise RuntimeError(f"Failed to download adapter '{adapter_id}': {e}") from e

    adapter_dir = Path(local_path)
    logger.info("Adapter downloaded to: %s", adapter_dir)
    return adapter_dir


def resolve_adapter_path(
    adapter_id: str | None = None,
    local_path: str | Path | None = None,
    allow_patterns: list[str] | None = None,
) -> Path:
    """Resolve an adapter to a local directory, downloading if necessary.

    Exactly one of adapter_id or local_path must be provided.

    Args:
        adapter_id: HuggingFace model/adapter ID.
        local_path: Path to a local adapter directory.
        allow_patterns: File patterns for HF download.

    Returns:
        Path to the local adapter directory.

    Raises:
        ValueError: If neither or both arguments are provided.
        FileNotFoundError: If local_path does not exist.
    """
    if adapter_id and local_path:
        raise ValueError("Provide either adapter_id or local_path, not both.")
    if not adapter_id and not local_path:
        raise ValueError("Must provide either adapter_id or local_path.")

    if local_path:
        path = Path(local_path)
        if not path.is_dir():
            raise FileNotFoundError(f"Local adapter path does not exist: {path}")
        logger.info("Using local adapter: %s", path)
        return path

    assert adapter_id is not None
    return download_adapter(adapter_id, allow_patterns=allow_patterns)
