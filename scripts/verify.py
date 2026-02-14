#!/usr/bin/env python3
"""
Verify a converted GGUF model by comparing logits against the original.

Reads binary logit dumps produced by the PyTorch model and llama.cpp,
then computes difference metrics to ensure the conversion is numerically
accurate.

Usage:
    python scripts/verify.py \\
        --pytorch-logits data/pytorch-model.bin \\
        --llamacpp-logits data/llamacpp-model.bin

    # With environment variables (compatible with llama.cpp scripts)
    MODEL_PATH=./models/my-model CONVERTED_MODEL=./models/my-model.gguf \\
        python scripts/verify.py
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.verification.logit_comparator import compare_logits

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _resolve_logit_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    """Resolve logit file paths from arguments or environment variables."""
    if args.pytorch_logits and args.llamacpp_logits:
        return Path(args.pytorch_logits), Path(args.llamacpp_logits)

    model_path = os.environ.get("MODEL_PATH", "")
    converted_model = os.environ.get("CONVERTED_MODEL", "")

    if model_path and converted_model:
        model_name = Path(model_path).name
        converted_name = Path(converted_model).stem
        pt_logits = Path("data") / f"pytorch-{model_name}.bin"
        lc_logits = Path("data") / f"llamacpp-{converted_name}.bin"
        return pt_logits, lc_logits

    raise ValueError(
        "Provide --pytorch-logits and --llamacpp-logits, "
        "or set MODEL_PATH and CONVERTED_MODEL environment variables."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--pytorch-logits",
        type=str,
        default=None,
        help="Path to PyTorch logits binary file",
    )
    parser.add_argument(
        "--llamacpp-logits",
        type=str,
        default=None,
        help="Path to llama.cpp logits binary file",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.01,
        help="Maximum acceptable absolute difference (default: 0.01)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top predictions to compare (default: 10)",
    )

    args = parser.parse_args()

    pt_path, lc_path = _resolve_logit_paths(args)

    logger.info("Comparing logits:")
    logger.info("  PyTorch:   %s", pt_path)
    logger.info("  llama.cpp: %s", lc_path)
    logger.info("  Threshold: %s", args.threshold)

    result = compare_logits(
        pytorch_logits_path=pt_path,
        llamacpp_logits_path=lc_path,
        max_abs_diff_threshold=args.threshold,
        top_k=args.top_k,
    )

    print("\n" + result.details)

    if not result.passed:
        logger.error("Verification FAILED")
        sys.exit(1)
    else:
        logger.info("Verification PASSED")


if __name__ == "__main__":
    main()
