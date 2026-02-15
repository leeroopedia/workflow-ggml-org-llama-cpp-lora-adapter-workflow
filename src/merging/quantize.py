"""
Step 5: Quantize Merged Model

After merging a LoRA adapter into a base model (Step 4), the resulting F16
model can be quantized to reduce size for deployment. This wraps the
llama-quantize tool from llama.cpp.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

# Commonly used quantization types.
# Full list at: https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/quantize.cpp
QUANT_TYPES = [
    "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
    "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L",
    "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M",
    "Q6_K", "Q8_K",
    "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ3_XS",
    "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS",
    "F16", "BF16", "F32",
]


def find_quantize_tool() -> Path | None:
    """Locate the llama-quantize binary.

    Returns:
        Path to the binary, or None if not found.
    """
    path = shutil.which("llama-quantize")
    if path:
        return Path(path)

    search_dirs = [
        Path("build/bin"),
        Path("llama.cpp/build/bin"),
        Path.home() / "llama.cpp" / "build" / "bin",
        Path("/opt/llama.cpp/build/bin"),
    ]
    for search_dir in search_dirs:
        candidate = search_dir / "llama-quantize"
        if candidate.exists():
            return candidate

    return None


def quantize_model(
    input_file: Path,
    output_file: Path,
    quant_type: str = "Q4_K_M",
    imatrix: Path | None = None,
    quantize_tool: Path | None = None,
) -> Path:
    """Quantize a GGUF model to a smaller representation.

    Typically used after merging a LoRA adapter to reduce the F16 merged
    model to a more deployment-friendly size (e.g., Q4_K_M).

    Args:
        input_file: Path to the input GGUF model (typically F16 from merge step).
        output_file: Path for the quantized output GGUF model.
        quant_type: Quantization type string (e.g., "Q4_K_M", "Q5_K_M", "Q8_0").
        imatrix: Optional path to an importance matrix file for improved quality.
        quantize_tool: Path to the llama-quantize binary. Auto-detected if None.

    Returns:
        Path to the quantized GGUF file.

    Raises:
        FileNotFoundError: If the input file or quantize tool is not found.
        ValueError: If the quantization type is not recognized.
        RuntimeError: If quantization fails.

    Example:
        >>> quantized = quantize_model(
        ...     input_file=Path("merged-model-f16.gguf"),
        ...     output_file=Path("merged-model-Q4_K_M.gguf"),
        ...     quant_type="Q4_K_M",
        ... )
    """
    input_file = Path(input_file)
    output_file = Path(output_file)

    if not input_file.exists():
        raise FileNotFoundError(f"Input model not found: {input_file}")

    if quant_type.upper() not in [q.upper() for q in QUANT_TYPES]:
        raise ValueError(
            f"Unknown quantization type '{quant_type}'. "
            f"Common types: Q4_K_M, Q5_K_M, Q8_0, Q4_0"
        )

    if imatrix is not None:
        imatrix = Path(imatrix)
        if not imatrix.exists():
            raise FileNotFoundError(f"Importance matrix not found: {imatrix}")

    # Find the quantize tool
    if quantize_tool is None:
        quantize_tool = find_quantize_tool()
    if quantize_tool is None:
        raise FileNotFoundError(
            "Could not find llama-quantize binary. "
            "Please build llama.cpp with: cmake --build build --target llama-quantize"
        )

    # Build command
    cmd = [str(quantize_tool)]

    if imatrix is not None:
        cmd.extend(["--imatrix", str(imatrix)])

    cmd.extend([
        str(input_file),
        str(output_file),
        quant_type,
    ])

    logger.info("Running quantization: %s", " ".join(cmd))
    logger.info("Quantizing %s -> %s (%s)", input_file.name, output_file.name, quant_type)

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        logger.error("Quantization stderr:\n%s", result.stderr)
        raise RuntimeError(
            f"Quantization failed (exit code {result.returncode}):\n{result.stderr}"
        )

    if result.stdout:
        logger.info("Quantization output:\n%s", result.stdout.strip())

    if not output_file.exists():
        raise RuntimeError(
            f"Quantization completed but output file not found: {output_file}"
        )

    size_mb = output_file.stat().st_size / (1024 * 1024)
    logger.info("Quantization complete: %s (%.1f MB)", output_file, size_mb)
    return output_file
