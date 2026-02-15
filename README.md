# llama.cpp LoRA Adapter Workflow

> End-to-end pipeline for converting, applying, and merging LoRA adapters with GGUF models used by llama.cpp.

## Overview

### What is this?

This workflow automates the process of taking a LoRA (Low-Rank Adaptation) adapter -- the small set of additional weights produced when you fine-tune a large language model -- and making it usable with [llama.cpp](https://github.com/ggml-org/llama.cpp). It covers every step from downloading the adapter to producing a ready-to-deploy model.

### Why use this?

Fine-tuning produces LoRA adapters in HuggingFace format (safetensors/bin), but llama.cpp requires its own GGUF format. Getting from one to the other involves several conversion, merging, and quantization steps, each with its own tools and flags. This workflow wraps those steps into a single, reproducible pipeline so you don't have to piece the toolchain together yourself.

### When to use this?

Use this workflow when you:

- Have a LoRA adapter trained with PEFT, Unsloth, Axolotl, or LLaMA-Factory and want to use it with llama.cpp
- Want to permanently merge one or more adapters into a base model for simpler deployment
- Need to blend multiple LoRA adapters with different scaling factors
- Want to quantize a merged model (e.g., to Q4_K_M) for efficient inference

**Example use cases:**
- Convert a fine-tuned chat adapter from HuggingFace to GGUF and run inference locally
- Merge a domain-specific adapter into a base model and quantize for production deployment
- Combine a style adapter and a knowledge adapter at different strengths into one model

---

## Quick Start

### Prerequisites

- Python 3.10+
- [llama.cpp](https://github.com/ggml-org/llama.cpp) cloned and built (for conversion, merge, and inference tools)
- A GGUF base model and a HuggingFace-format LoRA adapter

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-ggml-org-llama-cpp-lora-adapter-workflow.git
cd workflow-ggml-org-llama-cpp-lora-adapter-workflow
pip install -r requirements.txt
```

### Basic Usage

**Convert a local adapter to GGUF:**

```bash
python scripts/convert_adapter.py \
    --adapter-path ./my-lora-adapter \
    --output-type f16 \
    --convert-script ~/llama.cpp/convert_lora_to_gguf.py
```

**Merge an adapter into a base model:**

```bash
python scripts/merge_adapter.py \
    --base-model base-model-f16.gguf \
    --adapter adapter.gguf \
    --output merged-model-f16.gguf \
    --quantize Q4_K_M
```

**Run inference with a runtime adapter:**

```bash
python scripts/run_inference.py \
    --model base-model.gguf \
    --adapter adapter.gguf \
    --prompt "Explain quantum computing:" \
    --n-predict 256
```

---

## Project Structure

```
workflow-ggml-org-llama-cpp-lora-adapter-workflow/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default workflow configuration
├── src/
│   ├── __init__.py
│   ├── conversion/               # Steps 1-2: Obtain & convert adapter
│   │   ├── __init__.py
│   │   ├── obtain_adapter.py     # Download from HuggingFace Hub
│   │   └── convert_to_gguf.py    # Convert HF adapter to GGUF format
│   ├── inference/                # Step 3: Runtime adapter application
│   │   ├── __init__.py
│   │   └── apply_adapter.py      # Inference with adapter via llama-cli
│   ├── merging/                  # Steps 4-5: Merge & quantize
│   │   ├── __init__.py
│   │   ├── merge_adapter.py      # Merge adapter into base model
│   │   └── quantize.py           # Post-merge quantization
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading
│       └── validation.py         # File and adapter validation
├── scripts/
│   ├── convert_adapter.py        # CLI: convert adapter (Steps 1-2)
│   ├── merge_adapter.py          # CLI: merge + quantize (Steps 4-5)
│   ├── run_inference.py          # CLI: inference with adapter (Step 3)
│   └── run_workflow.py           # CLI: full end-to-end pipeline
└── tests/
    ├── __init__.py
    ├── test_config.py
    └── test_validation.py
```

**Why this structure?** The workflow has a clear pipeline with branching paths (runtime adapter vs. permanent merge), so the code is organized by responsibility: `conversion/` for the HF-to-GGUF path, `inference/` for runtime adapter use, and `merging/` for permanent adapter integration. Each `scripts/` entry point corresponds to one or more workflow steps, and the full pipeline orchestrator (`run_workflow.py`) ties them together via configuration.

---

## Configuration

All parameters can be set in `config/default.yaml` or overridden via CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `obtain.adapter_id` | HuggingFace adapter ID to download | `null` |
| `obtain.local_path` | Path to local adapter directory | `null` |
| `conversion.output_type` | GGUF output type (f32, f16, bf16, q8_0, auto) | `f16` |
| `conversion.base_model_id` | HF ID for base model config | `null` |
| `mode` | Workflow mode: `inference` or `merge` | `merge` |
| `inference.adapter_scale` | Runtime adapter strength (0.0 - 1.0+) | `1.0` |
| `merge.output_file` | Merged model output path | `merged-model-f16.gguf` |
| `merge.n_threads` | CPU threads for merge computation | `4` |
| `quantize.enabled` | Whether to quantize after merge | `false` |
| `quantize.quant_type` | Quantization type (e.g., Q4_K_M) | `Q4_K_M` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Obtain LoRA Adapter

Download from HuggingFace or use a local adapter directory:

```bash
# From HuggingFace
python scripts/convert_adapter.py --adapter-id username/my-lora-adapter

# From local directory
python scripts/convert_adapter.py --adapter-path ./my-adapter
```

The adapter directory must contain:
- `adapter_config.json` with `r` (rank) and `lora_alpha` fields
- `adapter_model.safetensors` or `adapter_model.bin`

#### Step 2: Convert to GGUF

The conversion maps HuggingFace tensor names to llama.cpp conventions and packages the LoRA A and B matrices into a GGUF file:

```bash
python scripts/convert_adapter.py \
    --adapter-path ./my-adapter \
    --base-model-id meta-llama/Llama-3.2-1B-Instruct \
    --output-type f16 \
    --output-file adapter.gguf \
    --convert-script ~/llama.cpp/convert_lora_to_gguf.py
```

#### Step 3 (Option A): Runtime Adapter

Apply the adapter at inference time without modifying the base model. The adapter is loaded via `llama_adapter_lora_init()` and applied during each forward pass:

```bash
python scripts/run_inference.py \
    --model base-model-Q4_K_M.gguf \
    --adapter adapter.gguf \
    --prompt "Write a haiku about machine learning:" \
    --n-predict 64
```

Multiple adapters can be combined:

```bash
python scripts/run_inference.py \
    --model base.gguf \
    --adapter style.gguf --adapter-scale 0.8 \
    --adapter knowledge.gguf --adapter-scale 1.0 \
    --prompt "Explain transformers:"
```

#### Step 4 (Option B): Merge into Base Model

Permanently merge the adapter into the base model. The merge computes `base + scale * (alpha/rank) * (B @ A)` for each adapted layer:

```bash
python scripts/merge_adapter.py \
    --base-model base-model-f16.gguf \
    --adapter adapter.gguf \
    --output merged-f16.gguf
```

#### Step 5: Quantize (Optional)

Quantize the merged F16 model for deployment:

```bash
python scripts/merge_adapter.py \
    --base-model base-model-f16.gguf \
    --adapter adapter.gguf \
    --output merged-f16.gguf \
    --quantize Q4_K_M \
    --quantize-output merged-Q4_K_M.gguf
```

### Full Pipeline

Run all steps from a single config file:

```bash
python scripts/run_workflow.py --config config/default.yaml --mode merge
```

### Advanced Options

- **Multiple adapter merge**: Pass multiple `--adapter` flags with `--adapter-scale` to blend adapters
- **Importance matrix**: Use `--imatrix` during quantization for higher quality at low bit widths
- **Custom convert script**: Point to your llama.cpp checkout with `--convert-script`

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python type hints and follows PEP 8 conventions.

---

## References

- [llama.cpp repository](https://github.com/ggml-org/llama.cpp) -- the upstream project
- [llama.cpp LoRA export tool](https://github.com/ggml-org/llama.cpp/tree/master/tools/export-lora) -- `llama-export-lora` documentation
- [PEFT library](https://github.com/huggingface/peft) -- HuggingFace PEFT for LoRA training
- [LoRA paper](https://arxiv.org/abs/2106.09685) -- "LoRA: Low-Rank Adaptation of Large Language Models"

---

## License

MIT License
