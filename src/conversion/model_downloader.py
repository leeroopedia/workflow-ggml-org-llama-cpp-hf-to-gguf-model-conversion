"""
Download HuggingFace models for conversion.

Handles fetching model files (config, tokenizer, weights) from the
HuggingFace Hub so they can be fed into the GGUF conversion pipeline.

Reference:
    convert_hf_to_gguf.py lines 11841-11851 (snapshot_download usage)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# File patterns that the conversion script needs
DEFAULT_ALLOW_PATTERNS = [
    "LICENSE",
    "*.json",
    "*.md",
    "*.txt",
    "tokenizer.model",
    "*.safetensors",
]


def download_model(
    repo_id: str,
    local_dir: Optional[str] = None,
    allow_patterns: Optional[list[str]] = None,
    token: Optional[str] = None,
) -> Path:
    """Download a model from the HuggingFace Hub.

    Args:
        repo_id:        HuggingFace repository identifier
                        (e.g., ``"meta-llama/Llama-3.2-1B"``).
        local_dir:      Directory to store downloaded files.  If ``None``,
                        the HuggingFace cache is used.
        allow_patterns: Shell glob patterns selecting which files to download.
                        Defaults to config, tokenizer, and weight files.
        token:          HuggingFace API token for gated models.

    Returns:
        Path to the local directory containing the downloaded model files.

    Raises:
        ImportError: If ``huggingface_hub`` is not installed.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required for downloading models. "
            "Install it with: pip install huggingface_hub"
        ) from exc

    patterns = allow_patterns or DEFAULT_ALLOW_PATTERNS

    logger.info("Downloading model '%s' from HuggingFace Hub...", repo_id)
    logger.info("Allow patterns: %s", patterns)

    local_path = snapshot_download(
        repo_id=repo_id,
        allow_patterns=patterns,
        local_dir=local_dir,
        token=token,
    )

    local_path = Path(local_path)
    logger.info("Model downloaded to: %s", local_path)
    return local_path


def validate_model_directory(model_dir: Path) -> None:
    """Check that a local directory contains the expected model files.

    Args:
        model_dir: Path to the model directory.

    Raises:
        FileNotFoundError: If the directory is missing or lacks a config.json.
    """
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    config_file = model_dir / "config.json"
    if not config_file.is_file():
        raise FileNotFoundError(
            f"config.json not found in {model_dir}. "
            "Ensure this is a valid HuggingFace model directory."
        )

    # Check for weight files
    safetensors = list(model_dir.glob("*.safetensors"))
    bin_files = list(model_dir.glob("*.bin"))
    if not safetensors and not bin_files:
        logger.warning(
            "No weight files (.safetensors or .bin) found in %s. "
            "The model may only be usable for vocab-only export.",
            model_dir,
        )

    logger.info(
        "Model directory validated: %s (config.json found, %d weight files)",
        model_dir,
        len(safetensors) + len(bin_files),
    )
