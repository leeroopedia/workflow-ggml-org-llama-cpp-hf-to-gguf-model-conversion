# HuggingFace to GGUF Model Conversion

> Convert HuggingFace transformer models to the GGUF format for efficient inference with llama.cpp.

## Overview

### What is this?

This workflow converts pre-trained language models stored in HuggingFace format (safetensors/PyTorch) into GGUF (GGML Universal File) format. GGUF is the standard file format used by [llama.cpp](https://github.com/ggml-org/llama.cpp), enabling fast CPU and GPU inference on consumer hardware without Python dependencies at runtime.

### Why use this?

Running large language models typically requires heavy frameworks like PyTorch with significant memory and compute overhead. GGUF files are self-contained binaries that bundle model weights, tokenizer data, and metadata into a single portable file. Converting to GGUF unlocks:

- **Efficient inference** via llama.cpp on CPUs, Apple Silicon, CUDA, Vulkan, and more
- **Quantization** to 4-bit, 5-bit, or 8-bit precision for dramatically reduced model size
- **Deployment flexibility** as a single file with no Python runtime needed
- **Broad compatibility** with the llama.cpp ecosystem (servers, chat, embeddings, etc.)

### When to use this?

Use this workflow when you have a model on the HuggingFace Hub (or downloaded locally) and want to run it with llama.cpp or any GGUF-compatible tool. This is the foundational step before quantization, inference, or deployment.

**Example use cases:**

- Converting a fine-tuned LLaMA, Mistral, or Qwen model for local inference
- Preparing a model for quantization with `llama-quantize`
- Packaging a model for deployment with `llama-server`
- Extracting a multimodal projector for vision-language models

**Supported architectures:** LLaMA, Mistral, Qwen, Gemma, Phi, RWKV, Mamba, DeepSeek, Falcon, GPT-2, GPT-NeoX, Starcoder, and 80+ others.

---

## Quick Start

### Prerequisites

- Python 3.10+
- A [llama.cpp](https://github.com/ggml-org/llama.cpp) checkout (contains the core `convert_hf_to_gguf.py` script)
- Sufficient RAM for the model being converted (roughly 2x the model size in FP16)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-ggml-org-llama-cpp-hf-to-gguf-model-conversion.git
cd workflow-ggml-org-llama-cpp-hf-to-gguf-model-conversion
pip install -r requirements.txt
```

### Basic Usage

```bash
# Convert a local HuggingFace model to FP16 GGUF
python scripts/convert.py \
    --model ./models/Llama-3.2-1B \
    --outtype f16 \
    --llama-cpp-dir /path/to/llama.cpp

# Convert a remote model directly from HuggingFace Hub
python scripts/convert.py \
    --model meta-llama/Llama-3.2-1B \
    --remote \
    --outtype f16 \
    --llama-cpp-dir /path/to/llama.cpp
```

---

## Project Structure

```
workflow-ggml-org-llama-cpp-hf-to-gguf-model-conversion/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── .gitignore
├── config/
│   └── default.yaml                   # Default pipeline configuration
├── src/
│   ├── __init__.py
│   ├── conversion/                    # Core conversion logic
│   │   ├── __init__.py
│   │   ├── converter.py               # HFToGGUFConverter class
│   │   └── model_downloader.py        # HuggingFace Hub download
│   ├── inspection/                    # Pre-conversion model inspection
│   │   ├── __init__.py
│   │   └── inspector.py               # Tensor structure analysis
│   ├── verification/                  # Post-conversion validation
│   │   ├── __init__.py
│   │   └── logit_comparator.py        # Logit comparison metrics
│   └── upload/                        # HuggingFace Hub upload
│       ├── __init__.py
│       └── uploader.py                # GGUF upload to HF
├── scripts/
│   ├── convert.py                     # Single-step conversion entry point
│   ├── inspect_model.py               # Inspect model tensors
│   ├── verify.py                      # Verify conversion accuracy
│   ├── upload.py                      # Upload GGUF to HuggingFace
│   └── run_pipeline.py                # Full end-to-end pipeline
└── tests/
    ├── __init__.py
    ├── test_converter.py              # Converter unit tests
    └── test_inspector.py              # Inspector unit tests
```

**Why this structure?** The workflow is a model conversion pipeline with distinct stages (download, inspect, convert, verify, upload). Each stage is separated into its own `src/` submodule, making it easy to use individual steps independently or compose them via the `run_pipeline.py` orchestrator. The `scripts/` directory provides CLI entry points for each stage.

---

## Configuration

The pipeline can be configured via CLI flags, environment variables, or a YAML file.

### YAML Configuration

```bash
python scripts/convert.py --config config/default.yaml --model ./models/my-model
```

### Key Parameters

| Parameter | CLI Flag | Description | Default |
|-----------|----------|-------------|---------|
| Model path | `--model` | HuggingFace model ID or local directory | (required) |
| Output type | `--outtype` | Weight precision: `f32`, `f16`, `bf16`, `q8_0`, `auto` | `f16` |
| Remote download | `--remote` | Download model from HuggingFace Hub | `false` |
| Output file | `--outfile` | Explicit GGUF output path | auto-generated |
| Model name | `--model-name` | Custom name in GGUF metadata | from directory |
| Vocabulary only | `--vocab-only` | Export tokenizer without weights | `false` |
| Multimodal projector | `--mmproj` | Extract vision projector | `false` |
| Dry run | `--dry-run` | Validate without writing | `false` |
| Split by tensors | `--split-max-tensors` | Max tensors per output file | `0` (no split) |
| Split by size | `--split-max-size` | Max output file size (e.g., `4G`) | (no split) |
| llama.cpp path | `--llama-cpp-dir` | Path to llama.cpp checkout | auto-detect |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `MODEL_PATH` | Fallback for `--model-path` in inspection/verification scripts |
| `CONVERTED_MODEL` | Path to converted GGUF for verification scripts |
| `HF_TOKEN` | HuggingFace API token for gated models and uploads |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Inspect the Source Model

Before converting, examine the model's tensor structure:

```bash
python scripts/inspect_model.py --model-path ./models/Llama-3.2-1B
```

This outputs tensor names, shapes, and dtypes, helping you verify compatibility with the converter.

#### 2. Run the Conversion

```bash
python scripts/convert.py \
    --model ./models/Llama-3.2-1B \
    --outtype f16 \
    --llama-cpp-dir ~/llama.cpp
```

#### 3. Verify the Output

After conversion, compare logits between the original and converted models:

```bash
# Generate logits from both models first (using llama.cpp tools),
# then compare:
python scripts/verify.py \
    --pytorch-logits data/pytorch-model.bin \
    --llamacpp-logits data/llamacpp-model.bin
```

#### 4. Upload to HuggingFace (Optional)

```bash
python scripts/upload.py \
    --gguf-model-path ./models/Llama-3.2-1B-F16.gguf \
    --repo-id username/Llama-3.2-1B-GGUF
```

#### Full Pipeline

Run all steps in sequence with a single command:

```bash
python scripts/run_pipeline.py \
    --model meta-llama/Llama-3.2-1B \
    --remote \
    --outtype f16 \
    --llama-cpp-dir ~/llama.cpp \
    --upload-repo username/Llama-3.2-1B-GGUF
```

### Advanced Options

**Big-endian output** (for s390x or other big-endian platforms):
```bash
python scripts/convert.py --model ./my-model --bigendian --llama-cpp-dir ~/llama.cpp
```

**Split large models** into multiple files:
```bash
python scripts/convert.py \
    --model ./models/Llama-3.1-70B \
    --outtype f16 \
    --split-max-size 4G \
    --llama-cpp-dir ~/llama.cpp
```

**Extract multimodal projector** from vision-language models:
```bash
python scripts/convert.py \
    --model ./models/llava-v1.5-7b \
    --mmproj \
    --llama-cpp-dir ~/llama.cpp
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project uses standard Python conventions with type hints. Format with:

```bash
# Optional: install dev tools
pip install black ruff
black src/ scripts/ tests/
ruff check src/ scripts/ tests/
```

---

## References

- [llama.cpp repository](https://github.com/ggml-org/llama.cpp) - Source of the conversion script and GGUF ecosystem
- [Model Conversion Guide](https://github.com/ggml-org/llama.cpp/tree/master/examples/model-conversion) - Official conversion documentation
- [GGUF Format Specification](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md) - File format details
- [HuggingFace Hub](https://huggingface.co/) - Model hosting platform

---

## License

This project is provided under the MIT License. The underlying `convert_hf_to_gguf.py` script is part of [llama.cpp](https://github.com/ggml-org/llama.cpp) and is licensed under the MIT License.
