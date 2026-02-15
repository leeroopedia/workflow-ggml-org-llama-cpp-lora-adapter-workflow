#!/usr/bin/env python3
"""
Run the full LoRA Adapter Workflow end-to-end.

Orchestrates all steps of the workflow based on a YAML configuration file:
  1. Obtain LoRA adapter (download or local)
  2. Convert LoRA to GGUF format
  3. Apply adapter at inference (Option A) OR merge into base model (Option B)
  4. (Optional) Quantize merged model

Usage:
    # Run with default config
    python scripts/run_workflow.py --config config/default.yaml

    # Override mode on command line
    python scripts/run_workflow.py --config config/default.yaml --mode merge

    python scripts/run_workflow.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_obtain_step(config: dict) -> Path:
    """Step 1: Obtain the LoRA adapter."""
    from src.conversion.obtain_adapter import resolve_adapter_path
    from src.utils.validation import validate_adapter_directory

    obtain_cfg = config.get("obtain", {})
    adapter_dir = resolve_adapter_path(
        adapter_id=obtain_cfg.get("adapter_id"),
        local_path=obtain_cfg.get("local_path"),
        allow_patterns=obtain_cfg.get("allow_patterns"),
    )
    validate_adapter_directory(adapter_dir)
    return adapter_dir


def run_convert_step(config: dict, adapter_dir: Path) -> Path:
    """Step 2: Convert LoRA adapter to GGUF."""
    from src.conversion.convert_to_gguf import convert_lora_to_gguf

    conv_cfg = config.get("conversion", {})
    output_file = conv_cfg.get("output_file")
    if output_file:
        output_file = Path(output_file)

    return convert_lora_to_gguf(
        adapter_dir=adapter_dir,
        output_file=output_file,
        output_type=conv_cfg.get("output_type", "f16"),
        base_model_path=Path(conv_cfg["base_model_path"]) if conv_cfg.get("base_model_path") else None,
        base_model_id=conv_cfg.get("base_model_id"),
    )


def run_inference_step(config: dict, adapter_gguf: Path) -> None:
    """Step 3 (Option A): Apply adapter at inference time."""
    from src.inference.apply_adapter import AdapterSpec, InferenceConfig, run_inference_with_adapter

    inf_cfg = config.get("inference", {})
    model_path = inf_cfg.get("model_path")
    if not model_path:
        logger.error("inference.model_path must be set in config")
        sys.exit(1)

    adapter_path = inf_cfg.get("adapter_path", str(adapter_gguf))

    inference_config = InferenceConfig(
        model_path=Path(model_path),
        adapters=[
            AdapterSpec(
                path=Path(adapter_path),
                scale=inf_cfg.get("adapter_scale", 1.0),
            )
        ],
        prompt=inf_cfg.get("prompt", "Hello, how are you?"),
        n_predict=inf_cfg.get("n_predict", 128),
        n_gpu_layers=inf_cfg.get("n_gpu_layers", -1),
        n_ctx=inf_cfg.get("n_ctx", 2048),
        temperature=inf_cfg.get("temperature", 0.8),
        top_p=inf_cfg.get("top_p", 0.95),
    )

    output = run_inference_with_adapter(inference_config)
    print(output)


def run_merge_step(config: dict, adapter_gguf: Path) -> Path:
    """Step 4 (Option B): Merge adapter into base model."""
    from src.merging.merge_adapter import MergeAdapterSpec, merge_lora_adapters

    merge_cfg = config.get("merge", {})
    base_model_path = merge_cfg.get("base_model_path")
    if not base_model_path:
        logger.error("merge.base_model_path must be set in config")
        sys.exit(1)

    # Build adapter list from config or use the just-converted adapter
    adapter_configs = merge_cfg.get("adapters", [])
    adapter_specs = []
    for a in adapter_configs:
        path = a.get("path")
        if path:
            adapter_specs.append(MergeAdapterSpec(path=Path(path), scale=a.get("scale", 1.0)))

    if not adapter_specs:
        adapter_specs = [MergeAdapterSpec(path=adapter_gguf, scale=1.0)]

    return merge_lora_adapters(
        base_model_path=Path(base_model_path),
        adapters=adapter_specs,
        output_file=Path(merge_cfg.get("output_file", "merged-model-f16.gguf")),
        n_threads=merge_cfg.get("n_threads", 4),
    )


def run_quantize_step(config: dict, merged_path: Path) -> Path:
    """Step 5: Quantize the merged model."""
    from src.merging.quantize import quantize_model

    quant_cfg = config.get("quantize", {})
    quant_type = quant_cfg.get("quant_type", "Q4_K_M")

    output_file = quant_cfg.get("output_file")
    if not output_file:
        stem = merged_path.stem.replace("-f16", "").replace("-F16", "")
        output_file = str(merged_path.parent / f"{stem}-{quant_type}.gguf")

    imatrix = quant_cfg.get("imatrix")
    if imatrix:
        imatrix = Path(imatrix)

    return quantize_model(
        input_file=merged_path,
        output_file=Path(output_file),
        quant_type=quant_type,
        imatrix=imatrix,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c",
        type=Path,
        default=Path("config/default.yaml"),
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["inference", "merge"],
        default=None,
        help="Override workflow mode from config",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        config = load_config(args.config)
        mode = args.mode or config.get("mode", "merge")

        # Step 1: Obtain adapter
        logger.info("=" * 60)
        logger.info("Step 1: Obtaining LoRA adapter...")
        logger.info("=" * 60)
        adapter_dir = run_obtain_step(config)

        # Step 2: Convert to GGUF
        logger.info("=" * 60)
        logger.info("Step 2: Converting LoRA adapter to GGUF...")
        logger.info("=" * 60)
        adapter_gguf = run_convert_step(config, adapter_dir)

        if mode == "inference":
            # Step 3: Apply at inference time
            logger.info("=" * 60)
            logger.info("Step 3: Applying adapter at inference time...")
            logger.info("=" * 60)
            run_inference_step(config, adapter_gguf)

        elif mode == "merge":
            # Step 4: Merge into base model
            logger.info("=" * 60)
            logger.info("Step 4: Merging adapter into base model...")
            logger.info("=" * 60)
            merged_path = run_merge_step(config, adapter_gguf)

            # Step 5: Quantize (optional)
            quant_cfg = config.get("quantize", {})
            if quant_cfg.get("enabled", False):
                logger.info("=" * 60)
                logger.info("Step 5: Quantizing merged model...")
                logger.info("=" * 60)
                run_quantize_step(config, merged_path)

        logger.info("=" * 60)
        logger.info("Workflow complete!")
        logger.info("=" * 60)
        return 0

    except FileNotFoundError as e:
        logger.error("File not found: %s", e)
        return 1
    except ValueError as e:
        logger.error("Invalid configuration: %s", e)
        return 1
    except RuntimeError as e:
        logger.error("Operation failed: %s", e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
