#!/usr/bin/env python3
"""
datasets/oasis/2_preprocess.py

Harmonizes raw OASIS neuroimaging archives from `datasets/oasis/1_raw/` into
standardized, canonical RAS+ 3D NIfTI-1 volumes under `im/<body_part>/`:
    datasets/oasis/2_preprocessed/<subject_id>/im/brain/<YYYY-MM-DD>_d+<NNNNN>_<series>.nii.gz
    datasets/oasis/2_preprocessed/<subject_id>/subject_timeline.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np
from nibabel.spatialimages import SpatialImage

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mulbio.data.demographics import covariates_for_subject, scan_demographics  # noqa: E402
from mulbio.data.imaging import CANONICAL_BODY_PARTS, normalize_body_part  # noqa: E402
from mulbio.data.utils import write_subject_timeline  # noqa: E402

COHORT_DIR = Path(__file__).resolve().parent
RAW_DIR = COHORT_DIR / "1_raw"
PREPROC_DIR = COHORT_DIR / "2_preprocessed"

MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))
ANCHOR_EPOCH = date(2000, 1, 1)

SUBJECT_ID_RE = re.compile(r"(OAS[12]_\d{4}|OAS[34]\d{4,5})")
SESSION_ID_RE = re.compile(r"(OAS[12]_\d{4}_MR\d+|OAS[34]\d{4,5}_MR_d\d+)")
OASIS3_DAY_RE = re.compile(r"(?:_MR_d|ses-d|_d)(\d{3,5})\b")
OASIS_MR_VISIT_RE = re.compile(r"_MR(\d+)\b")
EXCLUDE_MASK_RE = re.compile(
    r"(?:^|[/._-])(fsl_seg|fseg|dseg|aseg|aparc|seg|label|probmask|brainmask)(?:$|[/._-])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RawScanCandidate:
    path: Path
    subject_id: str
    session_id: str
    raw_study_day: int
    series_tag: str
    modality_subtype: str


def ensure_local_space(target_dir: Path, min_free_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"[DISK GUARDRAIL] {free_gb:.2f} GB free in {target_dir} < {min_free_gb:.1f} GB required."
        )


def maybe_convert_dicom_dirs(raw_dir: Path) -> None:
    dcm_dirs = {
        dcm_file.parent
        for dcm_file in raw_dir.rglob("*.dcm")
        if not any(dcm_file.parent.glob("*.nii*"))
    }
    if not dcm_dirs or shutil.which("dcm2niix") is None:
        return
    for ddir in sorted(dcm_dirs):
        subprocess.run(
            [
                "dcm2niix",
                "-z",
                "y",
                "-b",
                "y",
                "-f",
                "%p_%s",
                "-o",
                str(ddir),
                str(ddir),
            ],
            check=False,
        )


def load_optional_mr_delays(raw_dir: Path) -> dict[str, int]:
    delays: dict[str, int] = {}
    for csv_path in sorted(raw_dir.rglob("*.csv")):
        try:
            with open(csv_path, encoding="utf-8", errors="ignore") as fh:
                reader = csv.DictReader(fh)
                if (
                    not reader.fieldnames
                    or "MRI ID" not in reader.fieldnames
                    or "MR Delay" not in reader.fieldnames
                ):
                    continue
                for row in reader:
                    mri_id = (row.get("MRI ID") or "").strip()
                    delay_str = (row.get("MR Delay") or "").strip()
                    if mri_id and delay_str.lstrip("-").isdigit():
                        delays[mri_id] = max(0, int(delay_str))
        except OSError:
            continue
    return delays


def _strip_scan_ext(name: str) -> str:
    for ext in (".nifti.img", ".nifti.hdr", ".nii.gz", ".nii", ".img", ".hdr"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return Path(name).stem


def _infer_modality_subtype(path_str: str) -> str:
    low = path_str.lower()
    if "flair" in low:
        return "FLAIR"
    if "t2star" in low or "t2_gre" in low or "swi" in low:
        return "T2star"
    if "t2w" in low or "_t2_" in low:
        return "T2w"
    if "t1w" in low or "mpr" in low:
        return "T1w"
    return "MRI"


def _sanitize_tag(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_") or "scan"


def discover_raw_scans(
    raw_dir: Path,
    oasis1_variant: str = "raw",
    mr_delays: dict[str, int] | None = None,
) -> dict[str, list[RawScanCandidate]]:
    mr_delays = mr_delays or {}
    found: list[Path] = []
    for ext in ("*.nii.gz", "*.nii", "*.img"):
        for p in raw_dir.rglob(ext):
            if p.name.startswith((".", "._", ".tmp_")):
                continue
            if EXCLUDE_MASK_RE.search(str(p.relative_to(raw_dir))):
                continue
            if p.suffix.lower() == ".img":
                if not p.with_suffix(".hdr").is_file():
                    continue
                if (
                    p.with_suffix(".nii").is_file()
                    or p.with_suffix(".nii.gz").is_file()
                ):
                    continue
            found.append(p)

    by_session: dict[str, list[Path]] = {}
    for p in sorted(set(found)):
        joined = "/".join(p.parts)
        sm = SESSION_ID_RE.search(joined)
        subm = SUBJECT_ID_RE.search(joined)
        sess_key = (
            sm.group(1) if sm else (subm.group(1) if subm else _strip_scan_ext(p.name))
        )
        by_session.setdefault(sess_key, []).append(p)

    by_subject: dict[str, list[RawScanCandidate]] = {}
    for sess_id, paths in sorted(by_session.items()):
        raw_sub = [p for p in paths if "RAW" in p.parts]
        subj111_sub = [p for p in paths if "SUBJ_111" in p.parts]
        t88_sub = [
            p for p in paths if "T88_111" in p.parts and "masked" not in p.name.lower()
        ]
        if oasis1_variant == "raw" and raw_sub:
            chosen = raw_sub
        elif oasis1_variant == "subj111" and subj111_sub:
            chosen = subj111_sub
        elif oasis1_variant == "t88" and t88_sub:
            chosen = t88_sub
        else:
            chosen = raw_sub or subj111_sub or paths

        for idx, p in enumerate(chosen, start=1):
            joined = "/".join(p.parts)
            subm = SUBJECT_ID_RE.search(joined)
            subject_id = subm.group(1) if subm else sess_id.split("_")[0]
            day_match = OASIS3_DAY_RE.search(joined)
            mr_match = OASIS_MR_VISIT_RE.search(sess_id) or OASIS_MR_VISIT_RE.search(
                joined
            )
            if sess_id in mr_delays:
                study_day = mr_delays[sess_id]
            elif day_match:
                study_day = int(day_match.group(1))
            elif mr_match:
                study_day = max(0, (int(mr_match.group(1)) - 1) * 365)
            else:
                study_day = 0

            stem = _strip_scan_ext(p.name)
            short_stem = (
                stem[len(subject_id) :].lstrip("_")
                if stem.startswith(subject_id)
                else stem
            )
            parent_hint = (
                p.parent.name
                if p.parent.name not in {"RAW", "anat", "im", sess_id}
                else ""
            )
            raw_tag = (
                f"{parent_hint}_{short_stem}"
                if parent_hint and parent_hint not in short_stem
                else short_stem
            )
            if len(chosen) > 1 and raw_tag == sess_id:
                raw_tag = f"{raw_tag}_s{idx}"
            by_subject.setdefault(subject_id, []).append(
                RawScanCandidate(
                    path=p,
                    subject_id=subject_id,
                    session_id=sess_id,
                    raw_study_day=study_day,
                    series_tag=_sanitize_tag(raw_tag),
                    modality_subtype=_infer_modality_subtype(joined),
                )
            )
    return by_subject


def canonicalize_to_nifti(
    src_path: Path, dst_nii_gz: Path
) -> tuple[list[int], list[float]]:
    img_ras = nib.as_closest_canonical(nib.load(str(src_path)))
    arr = np.asarray(img_ras.get_fdata(dtype=np.float32), dtype=np.float32)
    while arr.ndim > 3:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3D anatomical volume in {src_path}, got shape {arr.shape}."
        )
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    spacing = [
        float(z) if float(z) > 0 else 1.0 for z in img_ras.header.get_zooms()[:3]
    ]
    while len(spacing) < 3:
        spacing.append(1.0)
    affine = np.asarray(img_ras.affine, dtype=np.float32)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0]).astype(np.float32)

    out_img = nib.Nifti1Image(arr, affine)
    out_img.header.set_zooms(tuple(spacing[:3]))
    out_img.set_qform(affine, code=1)
    out_img.set_sform(affine, code=1)

    tmp_nii = dst_nii_gz.parent / f".tmp_{dst_nii_gz.name}"
    nib.save(out_img, str(tmp_nii))
    tmp_nii.replace(dst_nii_gz)
    return [int(x) for x in arr.shape], [round(s, 6) for s in spacing[:3]]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess OASIS 1_raw scans into 2_preprocessed/<sid>/im/brain/."
    )
    parser.add_argument("--body-part", default="brain", choices=CANONICAL_BODY_PARTS)
    parser.add_argument(
        "--oasis1-variant", choices=["raw", "subj111", "t88"], default="raw"
    )
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    body_part = normalize_body_part(args.body_part)
    if not RAW_DIR.is_dir():
        raise FileNotFoundError(
            f"{RAW_DIR} does not exist. Run datasets/oasis/1_download.py first."
        )

    maybe_convert_dicom_dirs(RAW_DIR)
    by_subject = discover_raw_scans(
        RAW_DIR,
        oasis1_variant=args.oasis1_variant,
        mr_delays=load_optional_mr_delays(RAW_DIR),
    )
    # Age / sex / CDR from whichever OASIS clinical sheets were staged. Scanned once
    # here rather than per subject, and empty when only MRIs were downloaded.
    demographics = scan_demographics(RAW_DIR)
    if demographics:
        print(
            f"[2_preprocess] demographics for {len(demographics)} subject(s) from 1_raw CSVs"
        )
    else:
        print(
            "[2_preprocess] no clinical CSVs found in 1_raw: static_covariates will be "
            "empty, so brain-age, sex and diagnosis probes cannot run on this cohort.",
            file=sys.stderr,
        )
    if not by_subject:
        raise FileNotFoundError(
            f"No anatomical NIfTI or Analyze (.hdr/.img) scans found in {RAW_DIR}."
        )

    subject_ids = (
        sorted(by_subject)[: args.max_subjects]
        if args.max_subjects
        else sorted(by_subject)
    )
    PREPROC_DIR.mkdir(parents=True, exist_ok=True)
    written = skipped = 0

    for sid in subject_ids:
        cands = sorted(
            by_subject[sid], key=lambda c: (c.raw_study_day, c.series_tag, str(c.path))
        )
        t0_day = min(c.raw_study_day for c in cands)
        subj_dir = PREPROC_DIR / sid
        im_bp_dir = subj_dir / "im" / body_part
        im_bp_dir.mkdir(parents=True, exist_ok=True)

        seen_stems: set[str] = set()
        timeline_events: list[dict[str, object]] = []
        for cand in cands:
            ensure_local_space(PREPROC_DIR, args.min_free_gb)
            rel_day = max(0, cand.raw_study_day - t0_day)
            acq_iso = (ANCHOR_EPOCH + timedelta(days=rel_day)).isoformat()
            stem = f"{acq_iso}_d+{rel_day:05d}_{cand.series_tag}"
            if stem in seen_stems:
                rep = 2
                while f"{stem}_r{rep}" in seen_stems:
                    rep += 1
                stem = f"{stem}_r{rep}"
            seen_stems.add(stem)

            out_nii = im_bp_dir / f"{stem}.nii.gz"
            if out_nii.is_file() and not args.overwrite:
                # nib.load is typed as returning the base FileBasedImage; the NIfTI
                # it actually returns is a SpatialImage, which carries .shape/.header.
                img = cast(SpatialImage, nib.load(str(out_nii)))
                native_shape = [int(x) for x in img.shape[:3]]
                spacing = [round(float(z), 6) for z in img.header.get_zooms()[:3]]
                skipped += 1
            else:
                native_shape, spacing = canonicalize_to_nifti(cand.path, out_nii)
                written += 1

            timeline_events.append(
                {
                    "modality": "im",
                    "body_part": body_part,
                    "rel_path": f"im/{body_part}/{out_nii.name}",
                    "acq_date_iso": acq_iso,
                    "days_from_t0": rel_day,
                    "series_description": cand.series_tag,
                    "modality_subtype": cand.modality_subtype,
                    "session_id": cand.session_id,
                    "native_shape": native_shape,
                    "voxel_spacing_mm": spacing,
                    "source_raw_rel_path": str(cand.path.relative_to(RAW_DIR)),
                }
            )

        # Write through the canonical writer rather than hand-rolling the payload:
        # the hand-rolled version omitted t0_source, date_shift_note,
        # modalities_present, static_covariates and censoring, so OASIS timelines
        # did not match the schema every downstream consumer expects.
        write_subject_timeline(
            dataset="oasis",
            tier="2_preprocessed",
            subject_id=sid,
            t0_iso=ANCHOR_EPOCH.isoformat(),
            t0_source="oasis_fixed_anchor_epoch",
            date_shift_note=(
                "OASIS releases scan delays rather than calendar dates; all subjects "
                "are anchored to a shared synthetic epoch and offset by MR Delay."
            ),
            static_covariates=covariates_for_subject(demographics, sid),
            modalities_present=["im"],
        )
        # `events` is OASIS-specific provenance the canonical schema has no slot for.
        tl_path = subj_dir / "subject_timeline.json"
        tl_doc = json.loads(tl_path.read_text(encoding="utf-8"))
        tl_doc["num_events"] = len(timeline_events)
        tl_doc["events"] = timeline_events
        tmp_tl = subj_dir / ".tmp_subject_timeline.json"
        tmp_tl.write_text(json.dumps(tl_doc, indent=2) + "\n", encoding="utf-8")
        tmp_tl.replace(tl_path)
        print(
            f"[2_preprocess] {sid}: {len(timeline_events)} RAS+ volume(s) -> {im_bp_dir}"
        )

    print(
        f"[DONE] OASIS 2_preprocessed ready in {PREPROC_DIR} | subjects={len(subject_ids)} | written={written}, skipped={skipped}"
    )


if __name__ == "__main__":
    main()
