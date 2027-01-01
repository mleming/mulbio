#!/usr/bin/env python3
"""
datasets/openneuro/1_download.py

Downloads public BIDS neuroimaging datasets (`dsXXXXXX`) from OpenNeuro's anonymous
AWS S3 bucket (`s3://openneuro.org`, region `us-east-1`, path-style HTTPS
`https://s3.amazonaws.com/openneuro.org`) or via `openneuro-py` into
`datasets/openneuro/1_raw/<ds_id>/`.

Zero-argument execution (`python3 datasets/openneuro/1_download.py` or via `submit_job.py`)
downloads the curated 7-study longitudinal & multi-contrast human structural brain MRI pack
(`ds007116`, `ds006169`, `ds001894`, `ds005012`, `ds004712`, `ds008825`, `ds003592`)
filtered to 3D `anat` (`T1w`, `T2w`, `FLAIR`) volumes and BIDS metadata.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DATASETS_DIR = Path(__file__).resolve().parents[1]
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

try:
    from _download_utils import cohort_raw_dir
except ImportError:

    def cohort_raw_dir(script_file: str | Path, override: Path | None = None) -> Path:
        return (
            override.resolve()
            if override is not None
            else Path(script_file).resolve().parent / "1_raw"
        )


S3_BUCKET = "openneuro.org"
S3_REGION = "us-east-1"
S3_HTTPS_BASE = f"https://s3.amazonaws.com/{S3_BUCKET}"
MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))

DEFAULT_OPENNEURO_DATASETS: tuple[str, ...] = (
    "ds007116",
    "ds006169",
    "ds001894",
    "ds005012",
    "ds004712",
    "ds008825",
    "ds003592",
)
DEFAULT_STRUCTURAL_SUFFIXES: tuple[str, ...] = ("T1w", "T2w", "FLAIR")

ACCESSION_RE = re.compile(r"^ds\d{6}$")
BIDS_DATATYPES = (
    "anat",
    "func",
    "dwi",
    "fmap",
    "perf",
    "pet",
    "meg",
    "eeg",
    "ieeg",
    "beh",
    "micr",
)
EXCLUDED_BIDS_DIRS = {
    "derivatives",
    "sourcedata",
    "stimuli",
    "code",
    ".datalad",
    ".git",
}


@dataclass(frozen=True)
class S3ObjectInfo:
    key: str
    size: int
    etag: str = ""

    def rel_to_dataset(self, ds_id: str) -> str:
        prefix = f"{ds_id}/"
        return self.key[len(prefix) :] if self.key.startswith(prefix) else self.key


def validate_accession(ds_id: str) -> str:
    cleaned = ds_id.strip().lower()
    if not ACCESSION_RE.match(cleaned):
        raise SystemExit(
            f"Invalid OpenNeuro dataset accession {ds_id!r}; expected format `dsXXXXXX` (e.g. ds007116)."
        )
    return cleaned


def ensure_local_space(
    target_dir: Path, required_bytes: int, min_free_gb: float
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(target_dir).free
    floor_bytes = int(min_free_gb * (1024**3))
    if free_bytes - required_bytes < floor_bytes:
        free_gb = free_bytes / (1024**3)
        need_gb = required_bytes / (1024**3)
        raise SystemExit(
            f"[DISK GUARDRAIL] Downloading {need_gb:.2f} GB into {target_dir} ({free_gb:.2f} GB free) "
            f"would drop below the {min_free_gb:.1f} GB reserve floor. Pass --min-free-gb to override."
        )


def resolve_backend(requested: str, tag: str | None) -> str:
    if tag and requested in {"auto", "openneuro-py"}:
        return "openneuro-py"
    if tag and requested in {"aws", "https"}:
        raise SystemExit(
            f"`--tag {tag}` requires `--backend openneuro-py` (or `--backend auto`), because "
            "`s3://openneuro.org/<ds_id>/` mirrors the latest public snapshot."
        )
    if requested == "openneuro-py":
        return "openneuro-py"
    if requested == "aws":
        if shutil.which("aws") is None:
            raise SystemExit(
                "`--backend aws` requested, but `aws` CLI was not found on PATH."
            )
        return "aws"
    if requested == "https":
        return "https"
    return "aws" if shutil.which("aws") is not None else "https"


def list_s3_dataset_objects(
    ds_id: str, timeout_sec: float = 30.0
) -> list[S3ObjectInfo]:
    """List all objects under `s3://openneuro.org/<ds_id>/` via anonymous S3 ListObjectsV2 HTTPS XML."""
    prefix = f"{ds_id}/"
    objects: list[S3ObjectInfo] = []
    continuation_token: str | None = None

    while True:
        params: dict[str, str] = {
            "list-type": "2",
            "prefix": prefix,
            "max-keys": "1000",
        }
        if continuation_token:
            params["continuation-token"] = continuation_token
        url = f"{S3_HTTPS_BASE}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url, headers={"User-Agent": "mulbio-openneuro-downloader/1.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            xml_bytes = resp.read()

        root = ET.fromstring(xml_bytes)
        ns_match = re.match(r"^\{([^}]+)\}", root.tag)
        ns = f"{{{ns_match.group(1)}}}" if ns_match else ""

        for contents in root.findall(f"{ns}Contents"):
            key_el = contents.find(f"{ns}Key")
            size_el = contents.find(f"{ns}Size")
            etag_el = contents.find(f"{ns}ETag")
            if key_el is None or not key_el.text or size_el is None or not size_el.text:
                continue
            k = key_el.text.strip()
            if k.endswith("/"):
                continue
            etag = (
                (etag_el.text or "").strip().strip('"') if etag_el is not None else ""
            )
            objects.append(
                S3ObjectInfo(key=k, size=int(size_el.text.strip()), etag=etag)
            )

        trunc_el = root.find(f"{ns}IsTruncated")
        if trunc_el is not None and (trunc_el.text or "").strip().lower() == "true":
            nxt_el = root.find(f"{ns}NextContinuationToken")
            if nxt_el is not None and nxt_el.text:
                continuation_token = nxt_el.text.strip()
                continue
        break

    if not objects:
        raise RuntimeError(
            f"Found 0 objects under s3://{S3_BUCKET}/{prefix}. Verify that {ds_id!r} exists and is public."
        )
    return objects


def _normalize_sub_label(raw: str) -> str:
    s = raw.strip()
    return s if s.startswith("sub-") else f"sub-{s}"


def _extract_bids_suffix(filename: str) -> str:
    stem = filename
    for ext in (".nii.gz", ".nii", ".json", ".tsv.gz", ".tsv", ".bval", ".bvec"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    return stem.rsplit("_", 1)[-1]


def plan_bids_objects(
    objects: list[S3ObjectInfo],
    ds_id: str,
    *,
    datatypes: set[str] | None,
    suffixes: set[str] | None,
    subjects_whitelist: set[str] | None,
    max_subjects: int | None,
    include_derivatives: bool,
) -> tuple[list[S3ObjectInfo], list[str]]:
    top_metadata: list[S3ObjectInfo] = []
    by_subject: dict[str, list[S3ObjectInfo]] = {}
    suffixes_low = {s.lower() for s in suffixes} if suffixes else None

    for obj in objects:
        rel = obj.rel_to_dataset(ds_id)
        parts = [p for p in rel.split("/") if p]
        if not parts:
            continue

        top = parts[0]
        if not include_derivatives and top in EXCLUDED_BIDS_DIRS:
            continue

        if len(parts) == 1 and not top.startswith("."):
            if obj.size <= 50 * 1024 * 1024:
                top_metadata.append(obj)
            continue

        sub_part = next((p for p in parts if p.startswith("sub-")), None)
        if sub_part is None:
            if (
                include_derivatives
                and obj.size <= 20 * 1024 * 1024
                and parts[-1].endswith((".json", ".tsv"))
            ):
                top_metadata.append(obj)
            continue

        if subjects_whitelist is not None and sub_part not in subjects_whitelist:
            continue

        fname = parts[-1]
        if fname.endswith(
            ("_sessions.tsv", "_sessions.json", "_scans.tsv", "_scans.json")
        ):
            by_subject.setdefault(sub_part, []).append(obj)
            continue

        if "part-phase" in fname.lower():
            continue

        parent_folder = parts[-2] if len(parts) >= 2 else ""
        if datatypes is not None and parent_folder not in datatypes:
            continue

        if suffixes_low is not None:
            suf = _extract_bids_suffix(fname).lower()
            if suf not in suffixes_low:
                continue

        by_subject.setdefault(sub_part, []).append(obj)

    eligible_subjects = sorted(
        sub
        for sub, sub_objs in by_subject.items()
        if any(o.key.lower().endswith((".nii.gz", ".nii")) for o in sub_objs)
    )
    if max_subjects is not None:
        eligible_subjects = eligible_subjects[:max_subjects]

    planned: list[S3ObjectInfo] = list(top_metadata)
    for sub in eligible_subjects:
        planned.extend(sorted(by_subject[sub], key=lambda o: o.key))

    return planned, eligible_subjects


def verify_nifti_and_size(path: Path, expected_size: int) -> None:
    actual = path.stat().st_size
    if expected_size > 0 and actual != expected_size:
        raise RuntimeError(
            f"Size mismatch on {path.name}: expected {expected_size:,}B, got {actual:,}B."
        )
    low = path.name.lower()
    if low.endswith(".nii.gz"):
        if actual < 36:
            raise RuntimeError(
                f"Compressed NIfTI {path.name} is truncated ({actual}B)."
            )
        with open(path, "rb") as fh:
            if fh.read(2) != b"\x1f\x8b":
                raise RuntimeError(f"{path.name} does not start with gzip magic bytes.")
        with gzip.open(path, "rb") as gz:
            hdr = gz.read(348)
        if len(hdr) < 348:
            raise RuntimeError(f"{path.name} truncated inside 348-byte NIfTI-1 header.")


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def download_s3_object(
    obj: S3ObjectInfo,
    dest_path: Path,
    *,
    backend: str,
    min_free_gb: float,
    force: bool = False,
) -> bool:
    if dest_path.is_file() and not force:
        if obj.size == 0 or dest_path.stat().st_size == obj.size:
            verify_nifti_and_size(dest_path, obj.size)
            return False

    ensure_local_space(
        dest_path.parent, required_bytes=obj.size, min_free_gb=min_free_gb
    )
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.parent / f".tmp_{dest_path.name}.part"

    try:
        if backend == "aws":
            s3_uri = f"s3://{S3_BUCKET}/{obj.key}"
            cmd = [
                "aws",
                "s3",
                "cp",
                "--no-sign-request",
                "--region",
                S3_REGION,
                s3_uri,
                str(part_path),
            ]
            if not sys.stdout.isatty():
                cmd.append("--no-progress")
            subprocess.run(cmd, check=True)
        else:
            quoted_key = urllib.parse.quote(obj.key, safe="/")
            url = f"{S3_HTTPS_BASE}/{quoted_key}"
            req = urllib.request.Request(
                url, headers={"User-Agent": "mulbio-openneuro-downloader/1.0"}
            )
            with (
                urllib.request.urlopen(req, timeout=120) as resp,
                open(part_path, "wb") as out_fh,
            ):
                shutil.copyfileobj(resp, out_fh, length=4 * 1024 * 1024)

        verify_nifti_and_size(part_path, obj.size)
        if re.fullmatch(r"[0-9a-fA-F]{32}", obj.etag):
            got_md5 = compute_md5(part_path)
            if got_md5 != obj.etag.lower():
                raise RuntimeError(
                    f"ETag MD5 mismatch on {dest_path.name}: expected {obj.etag}, got {got_md5}"
                )

        part_path.replace(dest_path)
        return True
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def download_via_openneuro_py(
    ds_id: str,
    ds_dest: Path,
    *,
    tag: str | None,
    datatypes: set[str] | None,
    subjects_whitelist: set[str] | None,
    include_derivatives: bool,
) -> None:
    try:
        import openneuro as on  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "`--backend openneuro-py` (or `--tag`) requires `openneuro-py`. "
            "Install via `pip install openneuro-py` or omit `--tag` to pull from anonymous S3."
        ) from exc

    include_patterns: list[str] = [
        "dataset_description.json",
        "participants.tsv",
        "participants.json",
        "README*",
    ]
    if subjects_whitelist:
        for sub in sorted(subjects_whitelist):
            include_patterns.append(f"{sub}/*_sessions.*")
            include_patterns.append(f"{sub}/*_scans.*")
            if datatypes:
                for dt in sorted(datatypes):
                    include_patterns.append(f"{sub}/{dt}/*")
                    include_patterns.append(f"{sub}/ses-*/{dt}/*")
            else:
                include_patterns.append(f"{sub}/*")
    elif datatypes:
        include_patterns.extend(
            ["sub-*/*_sessions.*", "sub-*/*_scans.*", "sub-*/ses-*/*_scans.*"]
        )
        for dt in sorted(datatypes):
            include_patterns.append(f"sub-*/{dt}/*")
            include_patterns.append(f"sub-*/ses-*/{dt}/*")

    exclude_patterns = (
        [] if include_derivatives else ["derivatives/*", "sourcedata/*", "stimuli/*"]
    )
    ds_dest.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, object] = {
        "dataset": ds_id,
        "target_dir": str(ds_dest),
        "exclude": exclude_patterns,
    }
    if tag:
        kwargs["tag"] = tag
    if subjects_whitelist or datatypes:
        kwargs["include"] = include_patterns

    print(
        f"[1_download] Pulling {ds_id} (tag={tag or 'latest'}) via openneuro-py -> {ds_dest}"
    )
    on.download(**kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download BIDS neuroimaging datasets from OpenNeuro (s3://openneuro.org) into 1_raw."
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Override datasets/openneuro/1_raw directory.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_OPENNEURO_DATASETS),
        help=(
            "OpenNeuro dataset accessions (`dsXXXXXX`). Defaults to the 7-study longitudinal structural "
            f"brain MRI pack: {' '.join(DEFAULT_OPENNEURO_DATASETS)}."
        ),
    )
    parser.add_argument(
        "--datatypes",
        nargs="+",
        default=["anat"],
        help="BIDS datatype folders to pull: `anat` (default), `anat func dwi`, or `all`.",
    )
    parser.add_argument(
        "--suffixes",
        nargs="+",
        default=list(DEFAULT_STRUCTURAL_SUFFIXES),
        help="BIDS modality suffix filter (default: `T1w T2w FLAIR`; pass `--all-suffixes` to disable).",
    )
    parser.add_argument(
        "--all-suffixes",
        action="store_true",
        help="Disable BIDS suffix filtering and pull all NIfTI series in the selected `--datatypes`.",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Optional BIDS participant filter (e.g. `sub-01`).",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Cap subjects per dataset for smoke tests.",
    )
    parser.add_argument(
        "--include-derivatives",
        action="store_true",
        help="Include `derivatives/` & `sourcedata/`.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Optional pinned OpenNeuro snapshot version.",
    )
    parser.add_argument(
        "--backend", choices=["auto", "aws", "https", "openneuro-py"], default="auto"
    )
    parser.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    raw_dir = cohort_raw_dir(__file__, args.dest)
    accessions = [validate_accession(d) for d in args.datasets]
    backend = resolve_backend(args.backend, args.tag)

    raw_dt = [d.strip().lower() for d in args.datatypes if d.strip()]
    if "all" in raw_dt:
        datatypes_set: set[str] | None = None
    else:
        unknown_dt = set(raw_dt) - set(BIDS_DATATYPES)
        if unknown_dt:
            raise SystemExit(
                f"Unsupported BIDS --datatypes {sorted(unknown_dt)}; expected {BIDS_DATATYPES} or 'all'."
            )
        datatypes_set = set(raw_dt)

    if args.all_suffixes or (
        args.suffixes and any(s.lower() == "all" for s in args.suffixes)
    ):
        suffixes_set: set[str] | None = None
    else:
        suffixes_set = (
            {s.strip() for s in args.suffixes if s.strip()} if args.suffixes else None
        )

    subj_whitelist = (
        {_normalize_sub_label(s) for s in args.subjects if s.strip()}
        if args.subjects
        else None
    )
    summary_datasets: list[dict[str, object]] = []

    for ds_id in accessions:
        ds_dest = raw_dir / ds_id
        if backend == "openneuro-py":
            if args.dry_run:
                print(
                    f"[DRY-RUN] Would invoke openneuro-py for {ds_id} (tag={args.tag or 'latest'}) -> {ds_dest}"
                )
                continue
            ensure_local_space(raw_dir, required_bytes=0, min_free_gb=args.min_free_gb)
            download_via_openneuro_py(
                ds_id=ds_id,
                ds_dest=ds_dest,
                tag=args.tag,
                datatypes=datatypes_set,
                subjects_whitelist=subj_whitelist,
                include_derivatives=args.include_derivatives,
            )
            summary_datasets.append(
                {"dataset_id": ds_id, "backend": backend, "tag": args.tag or "latest"}
            )
            continue

        print(f"[1_download] Indexing s3://{S3_BUCKET}/{ds_id}/ ...")
        all_objs = list_s3_dataset_objects(ds_id)
        planned, chosen_subs = plan_bids_objects(
            all_objs,
            ds_id,
            datatypes=datatypes_set,
            suffixes=suffixes_set,
            subjects_whitelist=subj_whitelist,
            max_subjects=args.max_subjects,
            include_derivatives=args.include_derivatives,
        )
        if not chosen_subs:
            raise RuntimeError(
                f"Matched 0 subjects with NIfTI volumes in {ds_id} for datatypes={datatypes_set}, suffixes={suffixes_set}."
            )

        total_bytes = sum(o.size for o in planned)
        print(
            f"[1_download] {ds_id}: planned {len(planned)} BIDS file(s) across {len(chosen_subs)} subject(s) "
            f"({total_bytes / (1024**2):.1f} MB) via backend={backend} -> {ds_dest}"
        )
        if args.dry_run:
            for sample_o in planned[:12]:
                print(
                    f"  - s3://{S3_BUCKET}/{sample_o.key} ({sample_o.size / (1024**2):.2f} MB)"
                )
            if len(planned) > 12:
                print(f"  ... ({len(planned) - 12} more files)")
            continue

        remaining_bytes = sum(
            o.size
            for o in planned
            if args.force
            or not (ds_dest / o.rel_to_dataset(ds_id)).is_file()
            or (ds_dest / o.rel_to_dataset(ds_id)).stat().st_size != o.size
        )
        ensure_local_space(
            raw_dir, required_bytes=remaining_bytes, min_free_gb=args.min_free_gb
        )

        newly_downloaded = 0
        skipped = 0
        for idx, obj in enumerate(planned, start=1):
            rel = obj.rel_to_dataset(ds_id)
            dst_file = ds_dest / rel
            if download_s3_object(
                obj,
                dst_file,
                backend=backend,
                min_free_gb=args.min_free_gb,
                force=args.force,
            ):
                newly_downloaded += 1
                if rel.lower().endswith((".nii.gz", ".nii")):
                    print(
                        f"[1_download] [{idx}/{len(planned)}] {ds_id}/{rel} ({obj.size / (1024**2):.1f} MB)"
                    )
            else:
                skipped += 1

        summary_datasets.append(
            {
                "dataset_id": ds_id,
                "backend": backend,
                "subjects": chosen_subs,
                "planned_files": len(planned),
                "newly_downloaded": newly_downloaded,
                "skipped_existing": skipped,
                "total_bytes": total_bytes,
            }
        )

    if args.dry_run:
        return 0

    raw_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "cohort": "openneuro",
        "s3_bucket": S3_BUCKET,
        "datatypes": sorted(datatypes_set) if datatypes_set else "all",
        "suffixes": sorted(suffixes_set) if suffixes_set else "all",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": summary_datasets,
    }
    tmp_manifest = raw_dir / ".tmp_download_manifest.json"
    tmp_manifest.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    tmp_manifest.replace(raw_dir / "download_manifest.json")

    print(
        f"[DONE] OpenNeuro Tier-1 ready in {raw_dir} ({len(summary_datasets)} dataset(s) synced)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
