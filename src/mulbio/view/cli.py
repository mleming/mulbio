"""Unified `mulbio-view` CLI dispatcher for medical imaging and genomics inspection."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from mulbio.view import genomics, medical

ViewMode = Literal["medical", "genomics"]

MEDICAL_SUBCOMMANDS = frozenset({"im", "image", "imaging", "medical"})
GENOMICS_SUBCOMMANDS = frozenset({"gen", "genome", "genomics", "vcf"})

GENOMICS_ONLY_FLAGS = frozenset(
    {
        "--sample",
        "--region",
        "--grammar",
        "--catalog",
        "--student-p-split",
        "--student-p-ntv3",
        "--max-vcf-sites",
    }
)
MEDICAL_ONLY_FLAGS = frozenset({"--rg", "--rand", "--title", "--gui"})

FLAGS_TAKING_VALUE = frozenset(
    {
        "--title",
        "--sample",
        "--region",
        "--grammar",
        "--catalog",
        "--student-p-split",
        "--student-p-ntv3",
        "--max-vcf-sites",
    }
)

MEDICAL_EXTS = (
    ".nii",
    ".nii.gz",
    ".dcm",
    ".dicom",
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".npy",
)
GENOMICS_EXTS = (".vcf", ".vcf.gz")


class AmbiguousViewTargetError(RuntimeError):
    """Raised when a multimodal subject directory holds both `im/` and `gen/` artifacts."""


def _extract_positionals(argv: Sequence[str]) -> list[str]:
    pos: list[str] = []
    skip_next = False
    for tok in argv:
        if skip_next:
            skip_next = False
            continue
        if tok == "--":
            continue
        if tok.startswith("-"):
            flag_name = tok.split("=", 1)[0]
            if "=" not in tok and flag_name in FLAGS_TAKING_VALUE:
                skip_next = True
            continue
        pos.append(tok)
    return pos


def _directory_has_genomics(directory: Path) -> bool:
    for rel in (
        Path("gen") / "static_gen.pt",
        Path("static_gen.pt"),
        Path("gen") / "static_variants.npz",
        Path("static_variants.npz"),
    ):
        if (directory / rel).is_file():
            return True
    return any(directory.glob("*.vcf.gz")) or any(directory.glob("*.vcf"))


def _directory_has_medical(directory: Path) -> bool:
    if medical.discover_subject_imaging_file(directory) is not None:
        return True
    return any(
        p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower()
        not in {".json", ".txt", ".csv", ".tsv", ".gz", ".pt", ".npz", ".vcf"}
        for p in directory.iterdir()
    )


def _inspect_pt_mode(pt_path: Path) -> ViewMode:
    low = pt_path.name.lower()
    if (
        low in {"static_gen.pt", "gen_grammar_compiled.pt"}
        or pt_path.parent.name == "gen"
    ):
        return "genomics"
    try:
        obj = torch.load(pt_path, map_location="cpu", weights_only=True)
    except Exception:
        obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        if "common_window_ids" in obj or ("positions" in obj and "dosages" in obj):
            return "genomics"
    return "medical"


def _inspect_npz_mode(npz_path: Path) -> ViewMode:
    if npz_path.name.lower() == "static_variants.npz" or npz_path.parent.name == "gen":
        return "genomics"
    with np.load(npz_path) as data:
        keys = set(data.files)
    if {"chrom_id", "pos"}.issubset(keys) or "allele_hash" in keys:
        return "genomics"
    return "medical"


def detect_view_mode(argv: Sequence[str]) -> tuple[ViewMode, list[str]]:
    """Resolve `('medical' | 'genomics', forwarded_argv)` from CLI arguments and target inspection."""
    tokens = list(argv)
    if tokens:
        head = tokens[0].lower()
        if head in MEDICAL_SUBCOMMANDS:
            return "medical", tokens[1:]
        if head in GENOMICS_SUBCOMMANDS:
            return "genomics", tokens[1:]

    cleaned: list[str] = []
    explicit_mode: ViewMode | None = None
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--mode" and i + 1 < len(tokens):
            val = tokens[i + 1].lower()
            i += 2
        elif tok.startswith("--mode="):
            val = tok.split("=", 1)[1].lower()
            i += 1
        else:
            cleaned.append(tok)
            i += 1
            continue

        if val in MEDICAL_SUBCOMMANDS:
            explicit_mode = "medical"
        elif val in GENOMICS_SUBCOMMANDS:
            explicit_mode = "genomics"
        else:
            raise ValueError(
                f"Unknown --mode {val!r}; expected 'im'/'medical' or 'gen'/'genomics'."
            )

    if explicit_mode is not None:
        return explicit_mode, cleaned

    flag_names = {t.split("=", 1)[0] for t in cleaned if t.startswith("-")}
    if flag_names & GENOMICS_ONLY_FLAGS:
        return "genomics", cleaned
    if flag_names & MEDICAL_ONLY_FLAGS:
        return "medical", cleaned

    positionals = _extract_positionals(cleaned)
    if len(positionals) != 1:
        return "medical", cleaned

    target = Path(positionals[0])
    lower = target.name.lower()
    if lower.endswith(GENOMICS_EXTS):
        return "genomics", cleaned
    if lower.endswith(MEDICAL_EXTS):
        return "medical", cleaned

    if target.is_dir():
        has_gen = _directory_has_genomics(target)
        has_im = _directory_has_medical(target)
        if has_gen and has_im:
            raise AmbiguousViewTargetError(
                f"Subject directory `{target}` contains both medical imaging (`im/`) and "
                "genomic (`gen/`) data.\n"
                f"  View imaging : mulbio-view im {positionals[0]}\n"
                f"  View genomics: mulbio-view gen {positionals[0]}"
            )
        if has_gen:
            return "genomics", cleaned
        return "medical", cleaned

    if target.is_file():
        if lower.endswith((".pt", ".pth")):
            return _inspect_pt_mode(target), cleaned
        if lower.endswith(".npz"):
            return _inspect_npz_mode(target), cleaned

    return "medical", cleaned


def _print_top_help() -> None:
    print(
        "usage: mulbio-view [im|gen] <path> [options]\n\n"
        "Unified in-terminal (and optional GUI) viewer for MulBio medical imaging and genomics.\n"
        "Automatically detects imaging vs. genomic files/directories, or accepts an explicit mode:\n\n"
        "  mulbio-view <scan.nii.gz | scan.pt | cxr.jpg | dicom_dir/> [--rg] [--gui] [--summary]\n"
        "  mulbio-view <sample.vcf.gz | static_variants.npz | static_gen.pt | subject_dir/> [--region CHR:START-END] [--summary]\n\n"
        "Explicit subcommands:\n"
        "  mulbio-view im  <image ...>   Medical slice viewer (`mulbio-view im --help` for full flags)\n"
        "  mulbio-view gen <target>      Genomics VCF & Set-BPE explorer (`mulbio-view gen --help` for full flags)"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `mulbio-view` console executable."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw in (["-h"], ["--help"]):
        _print_top_help()
        return 0

    try:
        mode, forwarded = detect_view_mode(raw)
    except (AmbiguousViewTargetError, ValueError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2

    if mode == "genomics":
        return genomics.main(forwarded, prog="mulbio-view")
    return medical.main(forwarded, prog="mulbio-view")


if __name__ == "__main__":
    raise SystemExit(main())
