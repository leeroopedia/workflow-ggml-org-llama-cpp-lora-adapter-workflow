"""
Step 2: Convert LoRA to GGUF

Convert a HuggingFace PEFT LoRA adapter into GGUF format compatible with llama.cpp.
This wraps the upstream convert_lora_to_gguf.py script from the llama.cpp repository.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Supported output types for conversion
SUPPORTED_OUTPUT_TYPES = {"f32", "f16", "bf16", "q8_0", "auto"}


def find_convert_script() -> Path | None:
    """Locate the convert_lora_to_gguf.py script from llama.cpp.

    Searches common locations where the llama.cpp repository may be installed.

    Returns:
        Path to the conversion script, or None if not found.
    """
    search_paths = [
        Path("convert_lora_to_gguf.py"),
        Path("llama.cpp") / "convert_lora_to_gguf.py",
        Path.home() / "llama.cpp" / "convert_lora_to_gguf.py",
        Path("/opt/llama.cpp") / "convert_lora_to_gguf.py",
    ]

    for path in search_paths:
        if path.exists():
            logger.debug("Found conversion script at: %s", path)
            return path

    return None


def convert_lora_to_gguf(
    adapter_dir: Path,
    output_file: Path | None = None,
    output_type: str = "f16",
    base_model_path: Path | None = None,
    base_model_id: str | None = None,
    convert_script: Path | None = None,
    verbose: bool = False,
) -> Path:
    """Convert a HuggingFace LoRA adapter to GGUF format.

    This function calls the llama.cpp `convert_lora_to_gguf.py` script to perform
    the conversion. The script maps adapter tensor names to llama.cpp conventions
    and packages the A and B matrices with rank metadata into a GGUF file.

    Args:
        adapter_dir: Path to the HuggingFace adapter directory containing
            adapter_config.json and adapter_model.safetensors (or .bin).
        output_file: Path for the output GGUF file. If None, writes to adapter_dir.
        output_type: Output data type. One of: f32, f16, bf16, q8_0, auto.
        base_model_path: Path to the base model directory (config.json + tokenizer).
            If None, resolved from adapter_config.json.
        base_model_id: HuggingFace model ID for the base model. Overrides base_model_path.
        convert_script: Path to convert_lora_to_gguf.py. Auto-detected if None.
        verbose: Enable verbose logging from the conversion script.

    Returns:
        Path to the generated GGUF file.

    Raises:
        FileNotFoundError: If the adapter directory or conversion script is not found.
        ValueError: If the output type is invalid.
        RuntimeError: If the conversion process fails.

    Example:
        >>> gguf_path = convert_lora_to_gguf(
        ...     adapter_dir=Path("./my-adapter"),
        ...     output_type="f16",
        ...     base_model_id="meta-llama/Llama-3.2-1B-Instruct",
        ... )
    """
    adapter_dir = Path(adapter_dir)
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    if output_type not in SUPPORTED_OUTPUT_TYPES:
        raise ValueError(
            f"Unsupported output type '{output_type}'. "
            f"Supported types: {SUPPORTED_OUTPUT_TYPES}"
        )

    # Find the conversion script
    if convert_script is None:
        convert_script = find_convert_script()
    if convert_script is None or not convert_script.exists():
        raise FileNotFoundError(
            "Could not find convert_lora_to_gguf.py. "
            "Please clone llama.cpp and provide the path via --convert-script, "
            "or ensure it is in the current directory or ~/llama.cpp/."
        )

    # Read adapter config for logging
    config_path = adapter_dir / "adapter_config.json"
    if config_path.exists():
        with open(config_path, "r") as f:
            adapter_config: dict[str, Any] = json.load(f)
        logger.info(
            "Adapter config: rank=%s, alpha=%s, target_modules=%s",
            adapter_config.get("r", "unknown"),
            adapter_config.get("lora_alpha", "unknown"),
            adapter_config.get("target_modules", "unknown"),
        )

    # Build command
    cmd = [sys.executable, str(convert_script)]
    cmd.append(str(adapter_dir))
    cmd.extend(["--outtype", output_type])

    if output_file is not None:
        cmd.extend(["--outfile", str(output_file)])

    if base_model_id is not None:
        cmd.extend(["--base-model-id", base_model_id])
    elif base_model_path is not None:
        cmd.extend(["--base", str(base_model_path)])

    if verbose:
        cmd.append("--verbose")

    logger.info("Running conversion: %s", " ".join(cmd))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        logger.error("Conversion stderr:\n%s", result.stderr)
        raise RuntimeError(
            f"LoRA to GGUF conversion failed (exit code {result.returncode}):\n"
            f"{result.stderr}"
        )

    if result.stdout:
        logger.info("Conversion output:\n%s", result.stdout.strip())

    # Determine output path
    if output_file is not None:
        out_path = Path(output_file)
    else:
        # The script writes to the adapter directory by default
        # Look for the generated GGUF file
        gguf_files = sorted(adapter_dir.glob("*.gguf"), key=lambda p: p.stat().st_mtime)
        if gguf_files:
            out_path = gguf_files[-1]
        else:
            raise RuntimeError(
                "Conversion completed but no GGUF file found in output directory."
            )

    logger.info("Conversion complete: %s", out_path)
    return out_path
