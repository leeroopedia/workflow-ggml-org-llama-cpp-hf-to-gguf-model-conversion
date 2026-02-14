#!/usr/bin/env python3
"""
Run the full HF-to-GGUF conversion pipeline end-to-end.

Orchestrates all steps:
  1. (Optional) Download model from HuggingFace Hub
  2. Inspect the source model
  3. Convert to GGUF
  4. (Optional) Upload to HuggingFace Hub

Usage:
    # Full pipeline with a local model
    python scripts/run_pipeline.py --model ./models/Llama-3.2-1B --outtype f16

    # Full pipeline with remote download
    python scripts/run_pipeline.py \\
        --model meta-llama/Llama-3.2-1B \\
        --remote \\
        --outtype f16

    # Full pipeline with upload
    python scripts/run_pipeline.py \\
        --model meta-llama/Llama-3.2-1B \\
        --remote \\
        --outtype f16 \\
        --upload-repo username/Llama-3.2-1B-GGUF

    # Use YAML config
    python scripts/run_pipeline.py --config config/default.yaml --model ./models/my-model
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.conversion.converter import ConversionConfig, HFToGGUFConverter
from src.conversion.model_downloader import download_model, validate_model_directory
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

    # Model source
    parser.add_argument(
        "--model", type=str, required=True,
        help="HuggingFace model ID or local directory path",
    )
    parser.add_argument(
        "--remote", action="store_true",
        help="Download model from HuggingFace Hub first",
    )
    parser.add_argument(
        "--download-dir", type=str, default=None,
        help="Directory to store downloaded model files",
    )

    # Conversion
    parser.add_argument(
        "--outtype", type=str, default="f16",
        choices=["f32", "f16", "bf16", "q8_0", "tq1_0", "tq2_0", "auto"],
        help="Output weight precision (default: f16)",
    )
    parser.add_argument(
        "--outfile", type=str, default=None,
        help="Explicit output GGUF file path",
    )
    parser.add_argument(
        "--model-name", type=str, default=None,
        help="Custom model name for GGUF metadata",
    )
    parser.add_argument(
        "--vocab-only", action="store_true",
        help="Export only the vocabulary",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate without writing output",
    )

    # Upload
    parser.add_argument(
        "--upload-repo", type=str, default=None,
        help="HuggingFace repo ID to upload the GGUF file to",
    )
    parser.add_argument(
        "--upload-filename", type=str, default=None,
        help="Custom filename for the uploaded GGUF file",
    )

    # Environment
    parser.add_argument(
        "--llama-cpp-dir", type=str, default=None,
        help="Path to llama.cpp checkout",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--skip-inspect", action="store_true",
        help="Skip the model inspection step",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable debug-level logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    model_path = args.model

    # Step 1: Download model if --remote
    if args.remote:
        logger.info("=" * 60)
        logger.info("Step 1: Downloading model from HuggingFace Hub")
        logger.info("=" * 60)
        local_dir = download_model(
            repo_id=args.model,
            local_dir=args.download_dir,
        )
        model_path = str(local_dir)
    else:
        logger.info("=" * 60)
        logger.info("Step 1: Validating local model directory")
        logger.info("=" * 60)
        validate_model_directory(Path(model_path))

    # Step 2: Inspect model
    if not args.skip_inspect:
        logger.info("=" * 60)
        logger.info("Step 2: Inspecting source model")
        logger.info("=" * 60)
        try:
            tensors = inspect_model(Path(model_path))
            report = format_tensor_report(tensors)
            logger.info("Tensor report:\n%s", report)
        except Exception as exc:
            logger.warning("Model inspection failed: %s", exc)
            logger.warning("Continuing with conversion anyway...")
    else:
        logger.info("Step 2: Skipping model inspection (--skip-inspect)")

    # Step 3: Convert to GGUF
    logger.info("=" * 60)
    logger.info("Step 3: Converting to GGUF format")
    logger.info("=" * 60)
    config = ConversionConfig(
        model_path=model_path,
        output_type=args.outtype,
        output_file=args.outfile,
        model_name=args.model_name,
        vocab_only=args.vocab_only,
        dry_run=args.dry_run,
        llama_cpp_dir=args.llama_cpp_dir,
    )
    converter = HFToGGUFConverter(config)
    output_path = converter.run()
    logger.info("GGUF file written to: %s", output_path)

    # Step 4: Upload (optional)
    if args.upload_repo and not args.dry_run:
        logger.info("=" * 60)
        logger.info("Step 4: Uploading to HuggingFace Hub")
        logger.info("=" * 60)
        from src.upload.uploader import upload_gguf

        url = upload_gguf(
            local_path=output_path,
            repo_id=args.upload_repo,
            filename=args.upload_filename,
        )
        logger.info("Uploaded to: %s", url)
    else:
        logger.info("Step 4: Upload skipped")

    logger.info("=" * 60)
    logger.info("Pipeline complete!")
    logger.info("  Output: %s", output_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
