"""
Step 3 (Option A): Apply LoRA Adapter at Inference Time

Load a GGUF LoRA adapter alongside a base GGUF model and run inference.
The adapter weights are applied on-the-fly via llama.cpp's runtime adapter
loading (llama_adapter_lora_init / llama_set_adapters_lora).

This module wraps the llama-cli tool which supports --lora flags natively.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class AdapterSpec:
    """Specification for a single LoRA adapter to apply at inference time."""

    path: Path
    scale: float = 1.0

    def __post_init__(self) -> None:
        self.path = Path(self.path)


@dataclass
class InferenceConfig:
    """Configuration for inference with LoRA adapter(s)."""

    model_path: Path
    adapters: list[AdapterSpec] = field(default_factory=list)
    prompt: str = "Hello, how are you?"
    n_predict: int = 128
    n_gpu_layers: int = -1
    n_ctx: int = 2048
    temperature: float = 0.8
    top_p: float = 0.95
    seed: int = -1

    def __post_init__(self) -> None:
        self.model_path = Path(self.model_path)


def find_llama_cli() -> Path | None:
    """Locate the llama-cli (or llama-simple) binary.

    Returns:
        Path to the binary, or None if not found.
    """
    for name in ["llama-cli", "llama-simple", "main"]:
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
        for name in ["llama-cli", "llama-simple", "main"]:
            candidate = search_dir / name
            if candidate.exists():
                return candidate

    return None


def run_inference_with_adapter(config: InferenceConfig) -> str:
    """Run text generation with one or more LoRA adapters applied at runtime.

    Uses llama.cpp's CLI tool (llama-cli) which natively supports the --lora flag
    for runtime adapter loading. The adapter is loaded via llama_adapter_lora_init()
    internally and applied during each forward pass.

    Key characteristics of runtime adapter application:
    - Minimal memory overhead (adapters are typically <1% of base model size)
    - Multiple adapters can be loaded simultaneously with independent scaling
    - Base model weights remain unmodified
    - Adapter can be swapped without reloading the base model

    Args:
        config: Inference configuration including model, adapter(s), and generation params.

    Returns:
        Generated text output.

    Raises:
        FileNotFoundError: If the model, adapter, or CLI tool is not found.
        RuntimeError: If inference fails.

    Example:
        >>> config = InferenceConfig(
        ...     model_path=Path("base-model.gguf"),
        ...     adapters=[AdapterSpec(path=Path("adapter.gguf"), scale=1.0)],
        ...     prompt="Explain quantum computing:",
        ...     n_predict=256,
        ... )
        >>> output = run_inference_with_adapter(config)
        >>> print(output)
    """
    # Validate paths
    if not config.model_path.exists():
        raise FileNotFoundError(f"Base model not found: {config.model_path}")

    for adapter in config.adapters:
        if not adapter.path.exists():
            raise FileNotFoundError(f"Adapter not found: {adapter.path}")

    # Find CLI binary
    cli_path = find_llama_cli()
    if cli_path is None:
        raise FileNotFoundError(
            "Could not find llama-cli binary. "
            "Please build llama.cpp and ensure llama-cli is in your PATH, "
            "or install it in ~/llama.cpp/build/bin/."
        )

    # Build command
    cmd = [
        str(cli_path),
        "-m", str(config.model_path),
        "-p", config.prompt,
        "-n", str(config.n_predict),
        "-ngl", str(config.n_gpu_layers),
        "-c", str(config.n_ctx),
        "--temp", str(config.temperature),
        "--top-p", str(config.top_p),
    ]

    if config.seed >= 0:
        cmd.extend(["-s", str(config.seed)])

    # Add adapter flags
    for adapter in config.adapters:
        cmd.extend(["--lora", str(adapter.path)])
        if adapter.scale != 1.0:
            cmd.extend(["--lora-scaled", str(adapter.path), str(adapter.scale)])

    logger.info("Running inference: %s", " ".join(cmd))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        logger.error("Inference stderr:\n%s", result.stderr)
        raise RuntimeError(
            f"Inference failed (exit code {result.returncode}):\n{result.stderr}"
        )

    output = result.stdout.strip()
    logger.info("Generation complete (%d chars)", len(output))
    return output
