#!/usr/bin/env python3
"""
Inspect the tensor structure of a HuggingFace model.

Displays tensor names, shapes, and data types from safetensors files.
Use this before conversion to verify model compatibility.

Usage:
    python scripts/inspect_model.py --model-path ./models/Llama-3.2-1B
    python scripts/inspect_model.py -m ./models/Llama-3.2-1B
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inspection.inspector import format_tensor_report, inspect_model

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
        "--model-path", "-m",
        type=str,
        default=os.environ.get("MODEL_PATH", ""),
        help="Path to the HuggingFace model directory (or set MODEL_PATH env var)",
    )

    args = parser.parse_args()

    if not args.model_path:
        parser.error(
            "--model-path is required (or set the MODEL_PATH environment variable)"
        )

    model_path = Path(args.model_path)
    logger.info("Inspecting model at: %s", model_path)

    tensors = inspect_model(model_path)
    report = format_tensor_report(tensors)
    print(report)


if __name__ == "__main__":
    main()
