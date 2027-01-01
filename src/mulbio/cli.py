"""Command-line interface for listing, downloading, and running MulBio models."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from mulbio.hub import MODEL_REGISTRY, ModelID, download_weights
from mulbio.runner import main as run_inference_cli
from mulbio.submit import main as run_submit_cli
from mulbio.view.cli import main as run_view_cli


def build_parser() -> argparse.ArgumentParser:
    """Construct the `mulbio` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="mulbio",
        description="Download, inspect, and run MulBio JEPA models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "list", help="List available MulBio JEPA models and training datasets."
    )

    dl = sub.add_parser(
        "download", help="Download pretrained MulBio checkpoints from Hugging Face (all by default)."
    )
    dl.add_argument(
        "models",
        nargs="*",
        default=[],
        metavar="MODEL",
        help="Optional model ID(s) to download. Omit to download all registered models.",
    )
    dl.add_argument(
        "--model",
        dest="model_flag",
        type=str,
        required=False,
        default=None,
        choices=list(MODEL_REGISTRY.keys()),
        help="Optional single model ID (positional args also work).",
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

    run_p = sub.add_parser(
        "run",
        add_help=False,
        help="Generate, encode or translate modalities (`mulbio run --help`).",
    )
    run_p.add_argument("api_args", nargs=argparse.REMAINDER)

    view_p = sub.add_parser(
        "view",
        add_help=False,
        help="Inspect medical imaging or genomic files (`mulbio-view --help`).",
    )
    view_p.add_argument("view_args", nargs=argparse.REMAINDER)

    submit_p = sub.add_parser(
        "submit",
        add_help=False,
        help="Launch or monitor detached training and download jobs (`mulbio-submit --help`).",
    )
    submit_p.add_argument("submit_args", nargs=argparse.REMAINDER)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `mulbio` console script.

    Args:
        argv: Optional sequence of CLI arguments (defaults to `sys.argv[1:]`).

    Returns:
        POSIX exit code (`0` on success).
    """
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # `mulbio run ...` forwards everything after `run` untouched. argparse's REMAINDER
    # does not shield `--help` from the top-level parser, so the split happens here.
    if raw_argv and raw_argv[0] == "submit":
        forwarded = raw_argv[1:]
        if forwarded and forwarded[0] == "--":
            forwarded = forwarded[1:]
        return run_submit_cli(forwarded)

    if raw_argv and raw_argv[0] == "view":
        forwarded = raw_argv[1:]
        if forwarded and forwarded[0] == "--":
            forwarded = forwarded[1:]
        return run_view_cli(forwarded)

    if raw_argv and raw_argv[0] == "run":
        forwarded = raw_argv[1:]
        if forwarded and forwarded[0] == "--":
            forwarded = forwarded[1:]
        return run_inference_cli(forwarded)

    # Any leading inference flag means the user skipped the subcommand entirely.
    if raw_argv and raw_argv[0].startswith("-") and raw_argv[0] not in {"-h", "--help"}:
        return run_inference_cli(raw_argv)

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if args.command == "list":
        encoders = {
            k: v
            for k, v in MODEL_REGISTRY.items()
            if not v.modality.endswith("_decoder")
        }
        decoders = {
            k: v for k, v in MODEL_REGISTRY.items() if v.modality.endswith("_decoder")
        }
        for title, group in (
            ("Encoders & heads", encoders),
            ("Conditioned decoders", decoders),
        ):
            print(f"\n{title}:")
            for reg_id, spec in group.items():
                cohorts = ", ".join(spec.training_datasets) or "—"
                print(f"  {reg_id:<28} hf://{spec.repo_id:<28} [{spec.modality}]")
                print(f"  {'':<28} trained on: {cohorts}")
        print("\nDownload all:  mulbio download [--cache-dir DIR]")
        print("Download one:  mulbio download <id> [--cache-dir DIR]")
        print("Run inference: mulbio --help")
        return 0

    if args.command == "download":
        targets: list[str] = list(args.models or [])
        if args.model_flag and args.model_flag not in targets:
            targets.append(args.model_flag)
        valid_choices: list[str] = list(MODEL_REGISTRY.keys())
        invalid = [m for m in targets if m not in valid_choices]
        if invalid:
            raise SystemExit(
                f"Unknown model(s): {', '.join(invalid)}. "
                f"Choose from: {', '.join(valid_choices)}"
            )
        if not targets:
            targets.extend(valid_choices)
        for model_id in targets:
            selected_model: ModelID = model_id  # type: ignore[assignment]
            path = download_weights(
                model_id=selected_model,
                revision=args.revision,
                cache_dir=args.cache_dir,
            )
            print(f"Downloaded {selected_model} checkpoint to: {path}")
        return 0

    if args.command == "run":
        forwarded = list(args.api_args)
        if forwarded and forwarded[0] == "--":
            forwarded = forwarded[1:]
        return run_inference_cli(forwarded)

    return 1


if __name__ == "__main__":
    sys.exit(main())
