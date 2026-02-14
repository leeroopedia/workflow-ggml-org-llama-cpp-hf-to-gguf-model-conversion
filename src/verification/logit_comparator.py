"""
Compare logits between PyTorch and GGUF-converted models.

After converting a model to GGUF, it is important to verify that the
converted model produces the same (or very similar) outputs as the
original.  This module loads binary logit dumps from both runtimes and
computes difference metrics.

Reference:
    llama.cpp/examples/model-conversion/scripts/causal/compare-logits.py
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ComparisonResult:
    """Result of a logit comparison between two models.

    Attributes:
        passed:            Whether the comparison passed the tolerance check.
        max_abs_diff:      Maximum absolute difference across all logit values.
        mean_abs_diff:     Mean absolute difference across all logit values.
        top_k_match_rate:  Fraction of positions where the top-K predictions
                           agree between the two models.
        num_tokens:        Number of tokens compared.
        details:           Human-readable summary.
    """

    passed: bool
    max_abs_diff: float
    mean_abs_diff: float
    top_k_match_rate: float
    num_tokens: int
    details: str


def compare_logits(
    pytorch_logits_path: Path,
    llamacpp_logits_path: Path,
    max_abs_diff_threshold: float = 0.01,
    top_k: int = 10,
) -> ComparisonResult:
    """Compare logit outputs from PyTorch and llama.cpp.

    Both files are expected to be raw binary dumps of float32 logit arrays
    produced by the respective runtimes.

    Args:
        pytorch_logits_path:   Path to the PyTorch logits binary file.
        llamacpp_logits_path:  Path to the llama.cpp logits binary file.
        max_abs_diff_threshold: Maximum tolerable absolute difference.
        top_k:                 Number of top predictions to compare.

    Returns:
        A :class:`ComparisonResult` with pass/fail status and metrics.

    Raises:
        FileNotFoundError: If either logit file does not exist.
        ValueError:        If the logit arrays have incompatible shapes.
    """
    pytorch_logits_path = Path(pytorch_logits_path)
    llamacpp_logits_path = Path(llamacpp_logits_path)

    if not pytorch_logits_path.is_file():
        raise FileNotFoundError(
            f"PyTorch logits file not found: {pytorch_logits_path}"
        )
    if not llamacpp_logits_path.is_file():
        raise FileNotFoundError(
            f"llama.cpp logits file not found: {llamacpp_logits_path}"
        )

    logger.info("Loading PyTorch logits from %s", pytorch_logits_path)
    pt_logits = np.fromfile(str(pytorch_logits_path), dtype=np.float32)

    logger.info("Loading llama.cpp logits from %s", llamacpp_logits_path)
    lc_logits = np.fromfile(str(llamacpp_logits_path), dtype=np.float32)

    if pt_logits.shape != lc_logits.shape:
        raise ValueError(
            f"Logit array shape mismatch: "
            f"PyTorch={pt_logits.shape}, llama.cpp={lc_logits.shape}"
        )

    # Compute difference metrics
    abs_diff = np.abs(pt_logits - lc_logits)
    max_abs = float(np.max(abs_diff))
    mean_abs = float(np.mean(abs_diff))

    # If the logits are 2D (tokens x vocab), compute top-K match rate
    # Heuristic: assume square-root-ish vocab size for reshaping
    num_elements = pt_logits.shape[0]
    top_k_match = _compute_top_k_match(pt_logits, lc_logits, top_k)

    passed = max_abs <= max_abs_diff_threshold

    status = "PASSED" if passed else "FAILED"
    details = (
        f"Logit comparison {status}\n"
        f"  Max absolute difference:  {max_abs:.6f}\n"
        f"  Mean absolute difference: {mean_abs:.6f}\n"
        f"  Top-{top_k} match rate:       {top_k_match:.2%}\n"
        f"  Threshold:                {max_abs_diff_threshold}\n"
        f"  Total values compared:    {num_elements}"
    )

    logger.info(details)
    return ComparisonResult(
        passed=passed,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        top_k_match_rate=top_k_match,
        num_tokens=num_elements,
        details=details,
    )


def _compute_top_k_match(
    logits_a: np.ndarray,
    logits_b: np.ndarray,
    k: int,
) -> float:
    """Compute the fraction of positions where top-K predictions agree.

    If the logits are 1-D (flat), reshaping is attempted using a common
    vocabulary size.  Falls back to 1.0 if reshaping fails.
    """
    if logits_a.ndim == 1:
        # Try common vocab sizes
        for vocab_size in [32000, 32001, 128256, 128000, 50257, 50304, 65536]:
            if logits_a.shape[0] % vocab_size == 0:
                n_tokens = logits_a.shape[0] // vocab_size
                logits_a = logits_a.reshape(n_tokens, vocab_size)
                logits_b = logits_b.reshape(n_tokens, vocab_size)
                break
        else:
            logger.warning(
                "Cannot determine vocab size for top-K comparison; skipping."
            )
            return 1.0

    n_tokens = logits_a.shape[0]
    matches = 0
    for i in range(n_tokens):
        top_a = set(np.argsort(logits_a[i])[-k:])
        top_b = set(np.argsort(logits_b[i])[-k:])
        if top_a == top_b:
            matches += 1

    return matches / n_tokens if n_tokens > 0 else 1.0
