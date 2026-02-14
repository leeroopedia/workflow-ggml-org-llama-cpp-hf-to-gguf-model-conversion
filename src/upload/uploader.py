"""
Upload converted GGUF models to HuggingFace Hub.

Wraps the ``huggingface_hub`` API to push GGUF files to a model repository,
making them available for download by llama.cpp users.

Reference:
    llama.cpp/examples/model-conversion/scripts/utils/hf-upload-gguf-model.py
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def upload_gguf(
    local_path: str | Path,
    repo_id: str,
    filename: Optional[str] = None,
    token: Optional[str] = None,
) -> str:
    """Upload a GGUF file to HuggingFace Hub.

    Args:
        local_path: Local path to the GGUF file.
        repo_id:    HuggingFace repository ID
                    (e.g., ``"username/model-name-GGUF"``).
        filename:   Filename to use in the repository.
                    Defaults to the local filename.
        token:      HuggingFace API token.  Falls back to ``$HF_TOKEN``.

    Returns:
        URL of the uploaded file on HuggingFace Hub.

    Raises:
        ImportError:       If ``huggingface_hub`` is not installed.
        FileNotFoundError: If the local GGUF file does not exist.
        ValueError:        If ``repo_id`` is empty.
    """
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required for uploading. "
            "Install it with: pip install huggingface_hub"
        ) from exc

    local_path = Path(local_path)
    if not local_path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {local_path}")
    if not repo_id:
        raise ValueError("repo_id is required for uploading")

    resolved_token = token or os.environ.get("HF_TOKEN")
    if not resolved_token:
        logger.warning(
            "No HuggingFace token provided. Upload may fail for private repos."
        )

    repo_filename = filename or local_path.name

    logger.info(
        "Uploading %s to %s/%s ...",
        local_path,
        repo_id,
        repo_filename,
    )

    api = HfApi(token=resolved_token)
    url = api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=repo_filename,
        repo_id=repo_id,
        repo_type="model",
    )

    logger.info("Upload complete: %s", url)
    return str(url)
