#!/usr/bin/env python3
"""
Merge LoRA adapter(s) into a base GGUF model.

This script handles Steps 4-5 of the LoRA Adapter Workflow:
  4. Merge adapter into base model (produces F16 GGUF)
  5. Optionally quantize the merged model

Usage:
    # Merge a single adapter
    python scripts/merge_adapter.py \\
        --base-model base-model.gguf \\
        --adapter adapter.gguf \\
        --output merged-model-f16.gguf

    # Merge multiple adapters with custom scales
    python scripts/merge_adapter.py \\
        --base-model base-model.gguf \\
        --adapter adapter1.gguf --adapter-scale 1.0 \\
        --adapter adapter2.gguf --adapter-scale 0.5 \\
        --output merged-model-f16.gguf

    # Merge and quantize in one step
    python scripts/merge_adapter.py \\
        --base-model base-model.gguf \\
        --adapter adapter.gguf \\
        --output merged-model-f16.gguf \\
        --quantize Q4_K_M \\
        --quantize-output merged-model-Q4_K_M.gguf

    python scripts/merge_adapter.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.merging.merge_adapter import MergeAdapterSpec, merge_lora_adapters
from src.merging.quantize import quantize_model
from src.utils.validation import validate_gguf_file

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
        "--base-model", "-m",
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
        "--output", "-o",
        type=Path,
        default=Path("merged-model-f16.gguf"),
        help="Output path for the merged model (default: merged-model-f16.gguf)",
    )

    # Merge options
    parser.add_argument(
        "--threads", "-t",
        type=int,
        default=4,
        help="Number of CPU threads for merge computation (default: 4)",
    )
    parser.add_argument(
        "--export-lora-tool",
        type=Path,
        default=None,
        help="Path to llama-export-lora binary (auto-detected if not set)",
    )

    # Quantization options
    parser.add_argument(
        "--quantize", "-q",
        type=str,
        default=None,
        metavar="TYPE",
        help="Quantize the merged model (e.g., Q4_K_M, Q5_K_M, Q8_0)",
    )
    parser.add_argument(
        "--quantize-output",
        type=Path,
        default=None,
        help="Output path for quantized model (default: auto-generated from quant type)",
    )
    parser.add_argument(
        "--imatrix",
        type=Path,
        default=None,
        help="Path to importance matrix file for quantization",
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
        # Validate inputs
        if not validate_gguf_file(args.base_model):
            logger.error("Base model is not a valid GGUF file: %s", args.base_model)
            return 1

        adapter_specs = []
        for a in adapters_list:
            path = Path(a["path"])
            if not validate_gguf_file(path):
                logger.error("Adapter is not a valid GGUF file: %s", path)
                return 1
            adapter_specs.append(MergeAdapterSpec(path=path, scale=a["scale"]))

        # Step 4: Merge
        logger.info("Step 4: Merging %d adapter(s) into base model...", len(adapter_specs))
        for spec in adapter_specs:
            logger.info("  Adapter: %s (scale=%.2f)", spec.path, spec.scale)

        merged_path = merge_lora_adapters(
            base_model_path=args.base_model,
            adapters=adapter_specs,
            output_file=args.output,
            n_threads=args.threads,
            export_lora_tool=args.export_lora_tool,
        )

        logger.info("Merge complete: %s", merged_path)

        # Step 5: Quantize (optional)
        if args.quantize:
            logger.info("Step 5: Quantizing merged model to %s...", args.quantize)

            quant_output = args.quantize_output
            if quant_output is None:
                stem = merged_path.stem.replace("-f16", "").replace("-F16", "")
                quant_output = merged_path.parent / f"{stem}-{args.quantize}.gguf"

            quantized_path = quantize_model(
                input_file=merged_path,
                output_file=quant_output,
                quant_type=args.quantize,
                imatrix=args.imatrix,
            )

            logger.info("Quantization complete: %s", quantized_path)

        logger.info("Workflow complete!")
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
