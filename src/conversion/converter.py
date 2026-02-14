"""
Core conversion logic: wraps llama.cpp's convert_hf_to_gguf.py.

This module provides a Python API around the conversion script shipped with
llama.cpp.  It locates the script, validates inputs, and runs the conversion
as a subprocess so that the caller does not need to manage command-line
arguments directly.

Reference implementation:
    https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py
"""

from __future__ import annotations

import logging
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Supported output types for the conversion
SUPPORTED_OUTPUT_TYPES = ("f32", "f16", "bf16", "q8_0", "tq1_0", "tq2_0", "auto")


@dataclass
class ConversionConfig:
    """Configuration for a single HF-to-GGUF conversion run.

    Attributes:
        model_path:       Local directory or HuggingFace model ID.
        output_type:      Weight precision in the GGUF file.
        output_file:      Explicit path for the GGUF output.
        model_name:       Custom model name embedded in GGUF metadata.
        remote:           If True, download the model from HuggingFace Hub.
        vocab_only:       Export vocabulary without weight tensors.
        mmproj:           Extract the multimodal projector instead of the
                          text model.
        big_endian:       Write GGUF in big-endian byte order.
        use_temp_file:    Write to a temp file first, then rename.
        no_lazy:          Disable lazy tensor loading.
        dry_run:          Validate without writing any files.
        split_max_tensors: Split the output by tensor count.
        split_max_size:   Split the output by file size (e.g. "4G").
        metadata_file:    Optional JSON file with metadata overrides.
        llama_cpp_dir:    Path to the llama.cpp checkout that contains
                          convert_hf_to_gguf.py.  If ``None`` the converter
                          will try to find the script on ``$PATH``.
    """

    model_path: str = ""
    output_type: str = "f16"
    output_file: Optional[str] = None
    model_name: Optional[str] = None
    remote: bool = False
    vocab_only: bool = False
    mmproj: bool = False
    big_endian: bool = False
    use_temp_file: bool = False
    no_lazy: bool = False
    dry_run: bool = False
    split_max_tensors: int = 0
    split_max_size: Optional[str] = None
    metadata_file: Optional[str] = None
    llama_cpp_dir: Optional[str] = None


class HFToGGUFConverter:
    """Orchestrates the HuggingFace-to-GGUF conversion.

    Example::

        converter = HFToGGUFConverter(ConversionConfig(
            model_path="meta-llama/Llama-3.2-1B",
            output_type="f16",
            remote=True,
        ))
        output_path = converter.run()
    """

    def __init__(self, config: ConversionConfig) -> None:
        self.config = config
        self._validate_config()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> Path:
        """Execute the conversion and return the output GGUF path.

        Raises:
            FileNotFoundError: If the conversion script cannot be located.
            RuntimeError:      If the conversion subprocess exits with a
                               non-zero return code.
        """
        script = self._locate_script()
        cmd = self._build_command(script)

        logger.info("Running conversion: %s", " ".join(str(c) for c in cmd))
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
        )

        if result.stdout:
            for line in result.stdout.splitlines():
                logger.info("[convert] %s", line)
        if result.stderr:
            for line in result.stderr.splitlines():
                logger.warning("[convert] %s", line)

        if result.returncode != 0:
            raise RuntimeError(
                f"Conversion failed (exit code {result.returncode}).\n"
                f"stderr:\n{result.stderr}"
            )

        output_path = self._resolve_output_path()
        logger.info("Conversion complete: %s", output_path)
        return output_path

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_config(self) -> None:
        cfg = self.config
        if not cfg.model_path:
            raise ValueError("model_path is required")
        if cfg.output_type not in SUPPORTED_OUTPUT_TYPES:
            raise ValueError(
                f"Unsupported output_type '{cfg.output_type}'. "
                f"Must be one of: {', '.join(SUPPORTED_OUTPUT_TYPES)}"
            )

    def _locate_script(self) -> Path:
        """Find convert_hf_to_gguf.py in the llama.cpp directory."""
        if self.config.llama_cpp_dir:
            script = Path(self.config.llama_cpp_dir) / "convert_hf_to_gguf.py"
            if script.is_file():
                return script
            raise FileNotFoundError(
                f"convert_hf_to_gguf.py not found in {self.config.llama_cpp_dir}"
            )

        # Fallback: check common locations
        candidates = [
            Path("convert_hf_to_gguf.py"),
            Path.home() / "llama.cpp" / "convert_hf_to_gguf.py",
            Path("/opt/llama.cpp/convert_hf_to_gguf.py"),
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate

        raise FileNotFoundError(
            "convert_hf_to_gguf.py not found. Set llama_cpp_dir in the "
            "configuration or clone llama.cpp to a standard location."
        )

    def _build_command(self, script: Path) -> list[str]:
        """Assemble the subprocess command list."""
        cfg = self.config
        cmd: list[str] = [sys.executable, str(script)]

        cmd.extend(["--outtype", cfg.output_type])

        if cfg.output_file:
            cmd.extend(["--outfile", cfg.output_file])
        if cfg.model_name:
            cmd.extend(["--model-name", cfg.model_name])
        if cfg.remote:
            cmd.append("--remote")
        if cfg.vocab_only:
            cmd.append("--vocab-only")
        if cfg.mmproj:
            cmd.append("--mmproj")
        if cfg.big_endian:
            cmd.append("--bigendian")
        if cfg.use_temp_file:
            cmd.append("--use-temp-file")
        if cfg.no_lazy:
            cmd.append("--no-lazy")
        if cfg.dry_run:
            cmd.append("--dry-run")
        if cfg.split_max_tensors > 0:
            cmd.extend(["--split-max-tensors", str(cfg.split_max_tensors)])
        if cfg.split_max_size:
            cmd.extend(["--split-max-size", cfg.split_max_size])
        if cfg.metadata_file:
            cmd.extend(["--metadata", cfg.metadata_file])

        # Model path is the positional argument
        cmd.append(cfg.model_path)

        return cmd

    def _resolve_output_path(self) -> Path:
        """Determine where the output GGUF was written."""
        if self.config.output_file:
            return Path(self.config.output_file)

        # Default naming convention used by convert_hf_to_gguf.py
        model_dir = Path(self.config.model_path)
        name = model_dir.name if model_dir.is_dir() else model_dir.stem
        suffix = f"-{self.config.output_type.upper()}.gguf"
        return model_dir.parent / f"{name}{suffix}"
