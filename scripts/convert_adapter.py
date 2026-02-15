#!/usr/bin/env python3
"""
Convert a HuggingFace LoRA adapter to GGUF format.

This script handles Steps 1-2 of the LoRA Adapter Workflow:
  1. Obtain the adapter (download from HF Hub or use local path)
  2. Convert to GGUF format for use with llama.cpp

Usage:
    # Convert a local adapter (base model resolved from adapter config)
    python scripts/convert_adapter.py --adapter-path ./my-lora-adapter

    # Download from HuggingFace and convert
    python scripts/convert_adapter.py --adapter-id username/my-lora-adapter

    # Specify base model and output type
    python scripts/convert_adapter.py \\
        --adapter-path ./my-lora-adapter \\
        --base-model-id meta-llama/Llama-3.2-1B-Instruct \\
        --output-type f16

    python scripts/convert_adapter.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.conversion.obtain_adapter import resolve_adapter_path
from src.conversion.convert_to_gguf import convert_lora_to_gguf
from src.utils.validation import validate_adapter_directory

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Adapter source (mutually exclusive)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--adapter-id",
        type=str,
        help="HuggingFace adapter ID to download (e.g., 'username/my-lora-adapter')",
    )
    source.add_argument(
        "--adapter-path",
        type=Path,
        help="Path to local adapter directory",
    )

    # Conversion options
    parser.add_argument(
        "--output-file", "-o",
        type=Path,
        default=None,
        help="Output GGUF file path (default: same directory as adapter)",
    )
    parser.add_argument(
        "--output-type",
        type=str,
        choices=["f32", "f16", "bf16", "q8_0", "auto"],
        default="f16",
        help="Output data type (default: f16)",
    )
    parser.add_argument(
        "--base-model-path",
        type=Path,
        default=None,
        help="Path to base model directory (config.json + tokenizer files)",
    )
    parser.add_argument(
        "--base-model-id",
        type=str,
        default=None,
        help="HuggingFace model ID for the base model (overrides --base-model-path)",
    )
    parser.add_argument(
        "--convert-script",
        type=Path,
        default=None,
        help="Path to llama.cpp's convert_lora_to_gguf.py script",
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
        # Step 1: Obtain adapter
        logger.info("Step 1: Obtaining LoRA adapter...")
        adapter_dir = resolve_adapter_path(
            adapter_id=args.adapter_id,
            local_path=args.adapter_path,
        )

        # Validate adapter
        adapter_config = validate_adapter_directory(adapter_dir)
        logger.info(
            "Adapter: rank=%d, alpha=%s, modules=%s",
            adapter_config["r"],
            adapter_config.get("lora_alpha", "N/A"),
            adapter_config.get("target_modules", "N/A"),
        )

        # Step 2: Convert to GGUF
        logger.info("Step 2: Converting LoRA adapter to GGUF...")
        gguf_path = convert_lora_to_gguf(
            adapter_dir=adapter_dir,
            output_file=args.output_file,
            output_type=args.output_type,
            base_model_path=args.base_model_path,
            base_model_id=args.base_model_id,
            convert_script=args.convert_script,
            verbose=args.verbose,
        )

        logger.info("Conversion successful!")
        logger.info("Output GGUF file: %s", gguf_path)
        return 0

    except FileNotFoundError as e:
        logger.error("File not found: %s", e)
        return 1
    except ValueError as e:
        logger.error("Invalid configuration: %s", e)
        return 1
    except RuntimeError as e:
        logger.error("Conversion failed: %s", e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
