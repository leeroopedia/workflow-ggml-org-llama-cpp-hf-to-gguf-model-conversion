#!/usr/bin/env python3
"""
Convert a HuggingFace model to GGUF format.

This is the main entry point for the conversion pipeline.  It wraps
llama.cpp's convert_hf_to_gguf.py with a friendlier interface and
optional YAML configuration.

Usage:
    # Convert a local model to FP16 GGUF
    python scripts/convert.py --model ./models/Llama-3.2-1B --outtype f16

    # Convert a remote HuggingFace model
    python scripts/convert.py --model meta-llama/Llama-3.2-1B --remote --outtype f16

    # Use a configuration file
    python scripts/convert.py --config config/default.yaml --model ./models/my-model

    # Dry run (validate without writing)
    python scripts/convert.py --model ./models/my-model --dry-run

    # See all options
    python scripts/convert.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.conversion.converter import ConversionConfig, HFToGGUFConverter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_yaml_config(config_path: str) -> dict:
    """Load a YAML configuration file."""
    try:
        import yaml
    except ImportError:
        logger.warning("pyyaml not installed; ignoring --config flag")
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def build_config(args: argparse.Namespace) -> ConversionConfig:
    """Merge CLI arguments and optional YAML config into a ConversionConfig."""
    yaml_cfg: dict = {}
    if args.config:
        yaml_cfg = load_yaml_config(args.config)

    # CLI arguments take precedence over YAML
    model_cfg = yaml_cfg.get("model", {})
    conv_cfg = yaml_cfg.get("conversion", {})
    out_cfg = yaml_cfg.get("output", {})

    return ConversionConfig(
        model_path=args.model or model_cfg.get("source", ""),
        output_type=args.outtype or conv_cfg.get("output_type", "f16"),
        output_file=args.outfile or out_cfg.get("file") or None,
        model_name=args.model_name or out_cfg.get("model_name") or None,
        remote=args.remote or model_cfg.get("remote", False),
        vocab_only=args.vocab_only or conv_cfg.get("vocab_only", False),
        mmproj=args.mmproj or conv_cfg.get("mmproj", False),
        big_endian=args.bigendian or conv_cfg.get("big_endian", False),
        use_temp_file=args.use_temp_file or conv_cfg.get("use_temp_file", False),
        no_lazy=args.no_lazy or conv_cfg.get("no_lazy", False),
        dry_run=args.dry_run or conv_cfg.get("dry_run", False),
        split_max_tensors=args.split_max_tensors or out_cfg.get("split_max_tensors", 0),
        split_max_size=args.split_max_size or out_cfg.get("split_max_size") or None,
        metadata_file=args.metadata,
        llama_cpp_dir=args.llama_cpp_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model source
    parser.add_argument(
        "--model", type=str, default="",
        help="HuggingFace model ID or local directory path",
    )
    parser.add_argument(
        "--remote", action="store_true",
        help="Download the model from HuggingFace Hub",
    )

    # Conversion
    parser.add_argument(
        "--outtype", type=str, default=None,
        choices=["f32", "f16", "bf16", "q8_0", "tq1_0", "tq2_0", "auto"],
        help="Output weight precision (default: f16)",
    )
    parser.add_argument(
        "--vocab-only", action="store_true",
        help="Export only the vocabulary, no weights",
    )
    parser.add_argument(
        "--mmproj", action="store_true",
        help="Extract the multimodal projector",
    )
    parser.add_argument(
        "--bigendian", action="store_true",
        help="Write GGUF in big-endian byte order",
    )
    parser.add_argument(
        "--use-temp-file", action="store_true",
        help="Write to a temp file first for crash safety",
    )
    parser.add_argument(
        "--no-lazy", action="store_true",
        help="Disable lazy tensor loading",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate without writing any output",
    )

    # Output
    parser.add_argument(
        "--outfile", type=str, default=None,
        help="Explicit output GGUF file path",
    )
    parser.add_argument(
        "--model-name", type=str, default=None,
        help="Custom model name for GGUF metadata",
    )
    parser.add_argument(
        "--split-max-tensors", type=int, default=0,
        help="Split output by max tensors per file",
    )
    parser.add_argument(
        "--split-max-size", type=str, default=None,
        help="Split output by max file size (e.g., '4G')",
    )
    parser.add_argument(
        "--metadata", type=str, default=None,
        help="JSON file with metadata overrides",
    )

    # Environment
    parser.add_argument(
        "--llama-cpp-dir", type=str, default=None,
        help="Path to llama.cpp checkout containing convert_hf_to_gguf.py",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable debug-level logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    config = build_config(args)

    if not config.model_path:
        parser.error("--model is required (or set model.source in config YAML)")

    logger.info("Starting HF-to-GGUF conversion")
    logger.info("  Model:       %s", config.model_path)
    logger.info("  Output type: %s", config.output_type)
    logger.info("  Remote:      %s", config.remote)
    if config.output_file:
        logger.info("  Output file: %s", config.output_file)

    converter = HFToGGUFConverter(config)
    output_path = converter.run()

    logger.info("Conversion complete! Output: %s", output_path)


if __name__ == "__main__":
    main()
