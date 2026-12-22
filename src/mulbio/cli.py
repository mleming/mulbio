"""Command-line interface for listing and downloading MulBio pretrained models."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from mulbio.hub import MODEL_REGISTRY, ModelID, download_weights


def build_parser() -> argparse.ArgumentParser:
    """Construct the `mulbio` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="mulbio",
        description="Download and inspect pretrained MulBio JEPA models from Hugging Face Hub.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available MulBio JEPA models and training datasets.")

    dl = sub.add_parser("download", help="Download a pretrained MulBio checkpoint from Hugging Face.")
    dl.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Registered MulBio model identifier.",
    )
    dl.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional local cache directory.",
    )
    dl.add_argument(
        "--revision",
        type=str,
        default="main",
        help="Hugging Face git revision (default: main).",
    )
    return parser

def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `mulbio` console script.

    Args:
        argv: Optional sequence of CLI arguments (defaults to `sys.argv[1:]`).

    Returns:
        POSIX exit code (`0` on success).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        print("Available MulBio Models on Hugging Face Hub:")
        for reg_id, spec in MODEL_REGISTRY.items():
            cohorts = ", ".join(spec.training_datasets)
            print(f"  - {reg_id:<26} -> hf://{spec.repo_id} [{spec.modality}] (Trained on: {cohorts})")
        return 0

    if args.command == "download":
        selected_model: ModelID = args.model
        path = download_weights(
            model_id=selected_model,
            revision=args.revision,
            cache_dir=args.cache_dir,
        )
        print(f"Downloaded {selected_model} checkpoint to: {path}")
        return 0

    return 1

if __name__ == "__main__":
    sys.exit(main())
