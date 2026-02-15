#!/usr/bin/env python3
"""
Run inference with a LoRA adapter applied at runtime.

This script handles Step 3 (Option A) of the LoRA Adapter Workflow:
  3. Apply adapter at inference time without modifying the base model

Usage:
    # Basic inference with a LoRA adapter
    python scripts/run_inference.py \\
        --model base-model.gguf \\
        --adapter adapter.gguf \\
        --prompt "Explain quantum computing:"

    # Multiple adapters with custom scales and generation params
    python scripts/run_inference.py \\
        --model base-model.gguf \\
        --adapter adapter1.gguf --adapter-scale 1.0 \\
        --adapter adapter2.gguf --adapter-scale 0.5 \\
        --prompt "Write a poem about AI:" \\
        --n-predict 256 --temperature 0.9

    python scripts/run_inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.apply_adapter import (
    AdapterSpec,
    InferenceConfig,
    run_inference_with_adapter,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class AdapterAction(argparse.Action):
    """Custom argparse action to collect multiple --adapter / --adapter-scale pairs."""

    def __call__(self, parser, namespace, values, option_string=None):
        adapters = getattr(namespace, "adapters_list", None) or []
        if option_string == "--adapter":
            adapters.append({"path": values, "scale": 1.0})
        elif option_string == "--adapter-scale":
            if not adapters:
                parser.error("--adapter-scale must follow an --adapter flag")
            adapters[-1]["scale"] = float(values)
        setattr(namespace, "adapters_list", adapters)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required
    parser.add_argument(
        "--model", "-m",
        type=Path,
        required=True,
        help="Path to the base GGUF model file",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        action=AdapterAction,
        help="Path to a GGUF LoRA adapter (can be specified multiple times)",
    )
    parser.add_argument(
        "--adapter-scale",
        type=float,
        action=AdapterAction,
        help="Scaling factor for the preceding adapter (default: 1.0)",
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        default="Hello, how are you?",
        help="Input prompt for text generation",
    )

    # Generation parameters
    parser.add_argument(
        "--n-predict", "-n",
        type=int,
        default=128,
        help="Maximum number of tokens to generate (default: 128)",
    )
    parser.add_argument(
        "--n-gpu-layers", "-ngl",
        type=int,
        default=-1,
        help="Number of GPU layers to offload (-1 = all, default: -1)",
    )
    parser.add_argument(
        "--n-ctx", "-c",
        type=int,
        default=2048,
        help="Context window size (default: 2048)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (default: 0.8)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p (nucleus) sampling threshold (default: 0.95)",
    )
    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=-1,
        help="Random seed (-1 = random, default: -1)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Collect adapters
    adapters_list = getattr(args, "adapters_list", None) or []
    if not adapters_list:
        logger.error("At least one --adapter is required")
        parser.print_usage()
        return 1

    try:
        adapter_specs = [
            AdapterSpec(path=Path(a["path"]), scale=a["scale"])
            for a in adapters_list
        ]

        config = InferenceConfig(
            model_path=args.model,
            adapters=adapter_specs,
            prompt=args.prompt,
            n_predict=args.n_predict,
            n_gpu_layers=args.n_gpu_layers,
            n_ctx=args.n_ctx,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
        )

        logger.info("Step 3: Running inference with LoRA adapter(s)...")
        logger.info("  Model: %s", config.model_path)
        for spec in adapter_specs:
            logger.info("  Adapter: %s (scale=%.2f)", spec.path, spec.scale)
        logger.info("  Prompt: %s", config.prompt[:80] + ("..." if len(config.prompt) > 80 else ""))

        output = run_inference_with_adapter(config)
        print(output)
        return 0

    except FileNotFoundError as e:
        logger.error("File not found: %s", e)
        return 1
    except RuntimeError as e:
        logger.error("Inference failed: %s", e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
