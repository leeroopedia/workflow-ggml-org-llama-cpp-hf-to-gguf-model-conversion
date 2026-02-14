"""
Inspect HuggingFace model tensor structure before conversion.

Reads safetensors files (single or sharded) and reports tensor names,
shapes, and dtypes.  This is useful for verifying model compatibility
and understanding the architecture before running the GGUF converter.

Reference:
    llama.cpp/examples/model-conversion/scripts/utils/inspect-org-model.py
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class TensorInfo:
    """Metadata about a single tensor in the model."""

    name: str
    shape: list[int]
    dtype: str
    file: Optional[str] = None


def inspect_model(model_path: Path) -> list[TensorInfo]:
    """Inspect the tensor structure of a HuggingFace model.

    Handles both single-file (``model.safetensors``) and sharded
    (``model.safetensors.index.json``) layouts.

    Args:
        model_path: Path to the model directory.

    Returns:
        A list of :class:`TensorInfo` describing every tensor in the model.

    Raises:
        FileNotFoundError: If no safetensors files are found.
        ImportError:       If the ``safetensors`` package is not installed.
    """
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(
            "safetensors is required for model inspection. "
            "Install it with: pip install safetensors"
        ) from exc

    model_path = Path(model_path)
    index_file = model_path / "model.safetensors.index.json"
    single_file = model_path / "model.safetensors"

    if index_file.is_file():
        return _inspect_sharded(model_path, index_file, safe_open)
    elif single_file.is_file():
        return _inspect_single(single_file, safe_open)
    else:
        # Try any safetensors file present
        st_files = sorted(model_path.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(
                f"No safetensors files found in {model_path}"
            )
        results: list[TensorInfo] = []
        for st_file in st_files:
            results.extend(_inspect_single(st_file, safe_open))
        return results


def _inspect_single(filepath: Path, safe_open) -> list[TensorInfo]:
    """Inspect a single safetensors file."""
    tensors: list[TensorInfo] = []
    with safe_open(str(filepath), framework="pt", device="cpu") as f:
        for name in sorted(f.keys()):
            tensor = f.get_tensor(name)
            tensors.append(
                TensorInfo(
                    name=name,
                    shape=list(tensor.shape),
                    dtype=str(tensor.dtype),
                    file=filepath.name,
                )
            )
    logger.info("Inspected %d tensors from %s", len(tensors), filepath.name)
    return tensors


def _inspect_sharded(
    model_path: Path, index_file: Path, safe_open
) -> list[TensorInfo]:
    """Inspect a sharded model via its index file."""
    with open(index_file) as f:
        index = json.load(f)

    weight_map: dict[str, str] = index.get("weight_map", {})

    # Group tensors by shard file
    shard_tensors: dict[str, list[str]] = {}
    for tensor_name, shard_file in weight_map.items():
        shard_tensors.setdefault(shard_file, []).append(tensor_name)

    tensors: list[TensorInfo] = []
    for shard_file, tensor_names in sorted(shard_tensors.items()):
        shard_path = model_path / shard_file
        if not shard_path.is_file():
            logger.warning("Shard file not found: %s", shard_path)
            continue
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for name in sorted(tensor_names):
                tensor = f.get_tensor(name)
                tensors.append(
                    TensorInfo(
                        name=name,
                        shape=list(tensor.shape),
                        dtype=str(tensor.dtype),
                        file=shard_file,
                    )
                )

    logger.info(
        "Inspected %d tensors from %d shards",
        len(tensors),
        len(shard_tensors),
    )
    return tensors


def format_tensor_report(tensors: list[TensorInfo]) -> str:
    """Format tensor information as a human-readable report.

    Args:
        tensors: List of tensor metadata from :func:`inspect_model`.

    Returns:
        A formatted string with one line per tensor.
    """
    if not tensors:
        return "No tensors found."

    lines: list[str] = []
    lines.append(f"{'Tensor Name':<60} {'Shape':<25} {'Dtype':<15} {'File'}")
    lines.append("-" * 120)

    for t in tensors:
        shape_str = str(t.shape)
        file_str = t.file or ""
        lines.append(f"{t.name:<60} {shape_str:<25} {t.dtype:<15} {file_str}")

    lines.append(f"\nTotal: {len(tensors)} tensors")
    return "\n".join(lines)
