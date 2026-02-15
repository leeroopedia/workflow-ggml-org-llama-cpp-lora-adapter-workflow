"""
Step 4 (Option B): Merge LoRA Adapter into Base Model

Permanently merge one or more GGUF LoRA adapters into a base GGUF model,
producing a new standalone GGUF file. This uses the llama-export-lora tool
from llama.cpp.

The merge computes:
    output_weight = base_weight + scale * (alpha / rank) * (lora_B @ lora_A)
for each adapted layer. Token embeddings use the transposed form:
    output_weight = base_weight + scale * (alpha / rank) * (lora_B @ lora_A)
with the A matrix already transposed in the GGUF adapter file.

The output is always in F16 format and can be further quantized.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class MergeAdapterSpec:
    """Specification for a LoRA adapter to merge."""

    path: Path
    scale: float = 1.0

    def __post_init__(self) -> None:
        self.path = Path(self.path)


def find_export_lora_tool() -> Path | None:
    """Locate the llama-export-lora binary.

    Returns:
        Path to the binary, or None if not found.
    """
    for name in ["llama-export-lora"]:
        path = shutil.which(name)
        if path:
            return Path(path)

    search_dirs = [
        Path("build/bin"),
        Path("llama.cpp/build/bin"),
        Path.home() / "llama.cpp" / "build" / "bin",
        Path("/opt/llama.cpp/build/bin"),
    ]
    for search_dir in search_dirs:
        candidate = search_dir / name
        if candidate.exists():
            return candidate

    return None


def merge_lora_adapters(
    base_model_path: Path,
    adapters: list[MergeAdapterSpec],
    output_file: Path,
    n_threads: int = 4,
    export_lora_tool: Path | None = None,
) -> Path:
    """Merge one or more LoRA adapters into a base GGUF model.

    Uses the llama-export-lora tool to compute the merged weights and write
    a new GGUF file. Multiple adapters can be merged simultaneously with
    independent scaling factors.

    The merge formula for each adapted layer is:
        merged = base + sum(scale_i * alpha_i / rank_i * (B_i^T @ A_i))

    Args:
        base_model_path: Path to the base GGUF model file.
        adapters: List of adapter specifications (path + scale).
        output_file: Path for the output merged GGUF model.
        n_threads: Number of CPU threads for merge computation.
        export_lora_tool: Path to the llama-export-lora binary. Auto-detected if None.

    Returns:
        Path to the merged GGUF file.

    Raises:
        FileNotFoundError: If the base model, adapters, or tool are not found.
        RuntimeError: If the merge process fails.
        ValueError: If no adapters are provided.

    Example:
        >>> merged = merge_lora_adapters(
        ...     base_model_path=Path("base-model-f16.gguf"),
        ...     adapters=[
        ...         MergeAdapterSpec(path=Path("adapter1.gguf"), scale=1.0),
        ...         MergeAdapterSpec(path=Path("adapter2.gguf"), scale=0.5),
        ...     ],
        ...     output_file=Path("merged-model-f16.gguf"),
        ... )
    """
    if not adapters:
        raise ValueError("At least one adapter must be provided for merging.")

    base_model_path = Path(base_model_path)
    output_file = Path(output_file)

    if not base_model_path.exists():
        raise FileNotFoundError(f"Base model not found: {base_model_path}")

    for adapter in adapters:
        if not adapter.path.exists():
            raise FileNotFoundError(f"Adapter not found: {adapter.path}")

    # Find the merge tool
    if export_lora_tool is None:
        export_lora_tool = find_export_lora_tool()
    if export_lora_tool is None:
        raise FileNotFoundError(
            "Could not find llama-export-lora binary. "
            "Please build llama.cpp with: cmake --build build --target llama-export-lora"
        )

    # Build command
    cmd = [
        str(export_lora_tool),
        "-m", str(base_model_path),
        "-o", str(output_file),
        "-t", str(n_threads),
    ]

    for adapter in adapters:
        cmd.extend(["--lora", str(adapter.path)])
        if adapter.scale != 1.0:
            cmd.extend(["--lora-scaled", str(adapter.path), str(adapter.scale)])

    logger.info("Running merge: %s", " ".join(cmd))
    logger.info(
        "Merging %d adapter(s) into base model (%s)",
        len(adapters),
        base_model_path.name,
    )

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        logger.error("Merge stderr:\n%s", result.stderr)
        raise RuntimeError(
            f"LoRA merge failed (exit code {result.returncode}):\n{result.stderr}"
        )

    if result.stdout:
        logger.info("Merge output:\n%s", result.stdout.strip())

    if not output_file.exists():
        raise RuntimeError(
            f"Merge completed but output file not found: {output_file}"
        )

    size_mb = output_file.stat().st_size / (1024 * 1024)
    logger.info("Merge complete: %s (%.1f MB)", output_file, size_mb)
    return output_file
