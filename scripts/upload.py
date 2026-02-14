#!/usr/bin/env python3
"""
Upload a converted GGUF model to HuggingFace Hub.

Usage:
    python scripts/upload.py \\
        --gguf-model-path ./models/my-model-F16.gguf \\
        --repo-id username/my-model-GGUF

    # With a custom filename in the repository
    python scripts/upload.py \\
        -m ./models/my-model-F16.gguf \\
        -r username/my-model-GGUF \\
        -o my-model-fp16.gguf
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.upload.uploader import upload_gguf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--gguf-model-path", "-m",
        type=str,
        required=True,
        help="Local path to the GGUF file to upload",
    )
    parser.add_argument(
        "--repo-id", "-r",
        type=str,
        required=True,
        help="Target HuggingFace repository ID (e.g., 'username/model-GGUF')",
    )
    parser.add_argument(
        "--name", "-o",
        type=str,
        default=None,
        help="Custom filename in the HuggingFace repository",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="HuggingFace API token (or set HF_TOKEN env var)",
    )

    args = parser.parse_args()

    logger.info("Uploading GGUF model to HuggingFace Hub")
    logger.info("  Local file: %s", args.gguf_model_path)
    logger.info("  Repository: %s", args.repo_id)

    url = upload_gguf(
        local_path=args.gguf_model_path,
        repo_id=args.repo_id,
        filename=args.name,
        token=args.token,
    )

    print(f"\nUpload successful!\nURL: {url}")


if __name__ == "__main__":
    main()
