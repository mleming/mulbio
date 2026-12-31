"""Unified `mulbio-view` CLI dispatcher for imaging (`im`), genomics (`gen`), tabular (`tab`), and notes (`txt`)."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from mulbio.view import genomics, medical, tabular, text

ViewMode = Literal["medical", "genomics", "tabular", "text"]

MEDICAL_SUBCOMMANDS = frozenset({"im", "image", "imaging", "medical"})
GENOMICS_SUBCOMMANDS = frozenset({"gen", "genome", "genomics", "vcf"})
TABULAR_SUBCOMMANDS = frozenset({"tab", "tabular", "ehr", "ehr_tab"})
TEXT_SUBCOMMANDS = frozenset({"txt", "text", "note", "notes", "ehr_txt"})

GENOMICS_ONLY_FLAGS = frozenset(
    {
        "--sample",
        "--region",
        "--variant",
        "--grammar",
        "--catalog",
        "--cadd",
        "--student-p-split",
        "--student-p-ntv3",
        "--max-vcf-sites",
    }
)
MEDICAL_ONLY_FLAGS = frozenset({"--rg", "--rand", "--title", "--gui"})
TABULAR_ONLY_FLAGS = frozenset({"--filter"})
TEXT_ONLY_FLAGS = frozenset({"--search"})

FLAGS_TAKING_VALUE = frozenset(
    {
        "--title",
        "--sample",
        "--region",
        "--variant",
        "--grammar",
        "--catalog",
        "--cadd",
        "--student-p-split",
        "--student-p-ntv3",
        "--max-vcf-sites",
        "--filter",
        "--search",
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
TABULAR_EXTS = (".csv", ".tsv")


class AmbiguousViewTargetError(RuntimeError):
    """Raised when a subject directory holds multiple viewable modalities (`im/`, `gen/`, `ehr_tab/`, `ehr_txt/`)."""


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


def _directory_has_tabular(directory: Path) -> bool:
    if directory.name == "ehr_tab":
        return any(directory.glob("*.npz")) or any(directory.glob("*.pt")) or any(directory.glob("*.csv"))
    ehr_dir = directory / "ehr_tab"
    if ehr_dir.is_dir():
        return any(ehr_dir.glob("*.npz")) or any(ehr_dir.glob("*.pt")) or any(ehr_dir.glob("*.csv"))
    return (directory / "visits.npz").is_file() or (directory / "visits.pt").is_file()


def _directory_has_text(directory: Path) -> bool:
    if directory.name == "ehr_txt":
        return any(
            p.is_file() and not p.name.startswith(".") and p.suffix.lower() in {".json", ".pt", ".txt"}
            for p in directory.iterdir()
        )
    txt_dir = directory / "ehr_txt"
    if txt_dir.is_dir():
        return any(
            p.is_file() and not p.name.startswith(".") and p.suffix.lower() in {".json", ".pt", ".txt"}
            for p in txt_dir.iterdir()
        )
    return False


def _inspect_pt_mode(pt_path: Path) -> ViewMode:
    low = pt_path.name.lower()
    if low in {"static_gen.pt", "gen_grammar_compiled.pt"} or pt_path.parent.name == "gen":
        return "genomics"
    if low in {"visits.pt", "static.pt"} or pt_path.parent.name == "ehr_tab":
        return "tabular"
    if pt_path.parent.name == "ehr_txt":
        return "text"
    try:
        obj = torch.load(pt_path, map_location="cpu", weights_only=True)
    except Exception:
        obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        if "common_window_ids" in obj or ("positions" in obj and "dosages" in obj):
            return "genomics"
        if "input_ids" in obj and ("tokenizer" in obj or "note_category" in obj or "attention_mask" in obj):
            return "text"
        if "values" in obj and ("obs_mask" in obj or "code_ids" in obj or "feature_names" in obj):
            return "tabular"
    return "medical"


def _inspect_npz_mode(npz_path: Path) -> ViewMode:
    low = npz_path.name.lower()
    if low == "static_variants.npz" or npz_path.parent.name == "gen":
        return "genomics"
    if low in {"visits.npz", "static.npz"} or npz_path.parent.name == "ehr_tab":
        return "tabular"
    with np.load(npz_path, allow_pickle=False) as data:
        keys = set(data.files)
    if {"chrom_id", "pos"}.issubset(keys) or "allele_hash" in keys:
        return "genomics"
    if "values" in keys and ({"obs_mask", "dates_iso", "days_from_t0", "timestamps_hours"} & keys):
        return "tabular"
    return "medical"


def _is_note_json(json_path: Path) -> bool:
    if json_path.parent.name == "ehr_txt":
        return True
    try:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        return isinstance(raw, dict) and ("text" in raw and ("charttime_iso" in raw or "note_category" in raw))
    except Exception:
        return False


def detect_view_mode(argv: Sequence[str]) -> tuple[ViewMode, list[str]]:
    tokens = list(argv)
    if tokens:
        head = tokens[0].lower()
        if head in MEDICAL_SUBCOMMANDS:
            return "medical", tokens[1:]
        if head in GENOMICS_SUBCOMMANDS:
            return "genomics", tokens[1:]
        if head in TABULAR_SUBCOMMANDS:
            return "tabular", tokens[1:]
        if head in TEXT_SUBCOMMANDS:
            return "text", tokens[1:]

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
        elif val in TABULAR_SUBCOMMANDS:
            explicit_mode = "tabular"
        elif val in TEXT_SUBCOMMANDS:
            explicit_mode = "text"
        else:
            raise ValueError(
                f"Unknown --mode {val!r}; expected 'im', 'gen', 'tab', or 'txt'."
            )

    if explicit_mode is not None:
        return explicit_mode, cleaned

    flag_names = {t.split("=", 1)[0] for t in cleaned if t.startswith("-")}
    if flag_names & GENOMICS_ONLY_FLAGS:
        return "genomics", cleaned
    if flag_names & TABULAR_ONLY_FLAGS:
        return "tabular", cleaned
    if flag_names & TEXT_ONLY_FLAGS:
        return "text", cleaned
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
    if lower.endswith(TABULAR_EXTS):
        return "tabular", cleaned

    if target.is_dir():
        has_im = _directory_has_medical(target)
        has_gen = _directory_has_genomics(target)
        has_tab = _directory_has_tabular(target)
        has_txt = _directory_has_text(target)
        present = [
            m
            for m, flag in (("im", has_im), ("gen", has_gen), ("tab", has_tab), ("txt", has_txt))
            if flag
        ]
        if len(present) > 1:
            hints: list[str] = []
            if has_im:
                hints.append(f"  View imaging : mulbio-view im  {positionals[0]}")
            if has_gen:
                hints.append(f"  View genomics: mulbio-view gen {positionals[0]}")
            if has_tab:
                hints.append(f"  View tabular : mulbio-view tab {positionals[0]}")
            if has_txt:
                hints.append(f"  View notes   : mulbio-view txt {positionals[0]}")
            dir_names = {"im": "im", "gen": "gen", "tab": "ehr_tab", "txt": "ehr_txt"}
            mod_list = ", ".join(f"`{dir_names[m]}/`" for m in present)
            raise AmbiguousViewTargetError(
                f"Subject directory `{target}` contains multiple modalities ({mod_list}).\n"
                + "\n".join(hints)
            )
        if has_gen:
            return "genomics", cleaned
        if has_tab:
            return "tabular", cleaned
        if has_txt:
            return "text", cleaned
        return "medical", cleaned

    if target.is_file():
        if lower.endswith((".pt", ".pth")):
            return _inspect_pt_mode(target), cleaned
        if lower.endswith(".npz"):
            return _inspect_npz_mode(target), cleaned
        if lower.endswith(".json") and _is_note_json(target):
            return "text", cleaned
        if lower.endswith(".txt"):
            return "text", cleaned

    return "medical", cleaned


def _print_top_help() -> None:
    print(
        "usage: mulbio-view [im|gen|tab|txt] <path> [options]\n\n"
        "Unified in-terminal (and optional GUI) viewer for MulBio imaging, genomics, tabular EHR, and clinical notes.\n\n"
        "  mulbio-view <scan.nii.gz | scan.pt | cxr.jpg | dicom_dir/> [--rg] [--gui] [--summary]\n"
        "  mulbio-view <sample.vcf.gz | static_variants.npz | static_gen.pt | subject_dir/> [--variant QUERY] [--region CHR:START-END]\n"
        "  mulbio-view <visits.npz | visits.pt | encounter.csv | subject_dir/> [--filter FEATURE] [--summary]\n"
        "  mulbio-view <note.json | note.pt | ehr_txt/ | subject_dir/> [--search KEYWORD] [--summary]\n\n"
        "Explicit subcommands:\n"
        "  mulbio-view im  <image ...>   Medical slice viewer (`mulbio-view im --help`)\n"
        "  mulbio-view gen <target>      Genomics VCF, variant search & Set-BPE explorer (`mulbio-view gen --help`)\n"
        "  mulbio-view tab <target>      Tabular longitudinal EHR & survival viewer (`mulbio-view tab --help`)\n"
        "  mulbio-view txt <target>      Clinical & pathology notes reader (`mulbio-view txt --help`)"
    )


def main(argv: Sequence[str] | None = None) -> int:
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
    if mode == "tabular":
        return tabular.main(forwarded, prog="mulbio-view")
    if mode == "text":
        return text.main(forwarded, prog="mulbio-view")
    return medical.main(forwarded, prog="mulbio-view")


if __name__ == "__main__":
    raise SystemExit(main())
