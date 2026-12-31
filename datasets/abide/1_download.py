#!/usr/bin/env python3
"""
datasets/abide/1_download.py

Downloads open-access ABIDE I neuroimaging volumes and `Phenotypic_V1_0b_preprocessed1.csv`
from the 1000 Functional Connectomes Project / INDI public AWS S3 bucket
(`s3://fcp-indi`, region `us-east-1`) into `datasets/abide/1_raw/` with no login required.

Intentionally imports nothing from `src/mulbio` so raw acquisition can run
standalone on any VM or transfer node.

Supported `--variant` modes on `s3://fcp-indi`:
  - `freesurfer_brain` (default) : Skull-stripped 3D structural T1w (`Outputs/freesurfer/5.1/<FILE_ID>/mri/brain.mgz`)
  - `freesurfer_t1`              : Full-head 3D structural T1w (`Outputs/freesurfer/5.1/<FILE_ID>/mri/T1.mgz`)
  - `raw_bids_t1`                : Raw BIDS 3D T1w NIfTIs (`ABIDE/RawDataBIDS/<SITE>/sub-<SUB_ID>/.../*_T1w.nii.gz`)
  - `ants_thickness`             : ANTs 3D cortical thickness (`Outputs/ants/anat_thickness/<FILE_ID>_anat_thickness.nii.gz`)
  - `func_mean`                  : 3D mean rs-fMRI BOLD NIfTI (`Outputs/<pipeline>/<strategy>/func_mean/<FILE_ID>_func_mean.nii.gz`)
  - `func_preproc`               : 4D rs-fMRI BOLD NIfTI (`Outputs/<pipeline>/<strategy>/func_preproc/<FILE_ID>_func_preproc.nii.gz`)

Note: Raw ABIDE II and LONI IDA archives require interactive web login (see `datasets/README.md`);
if manually downloaded, place their NIfTI/MGZ files into `datasets/abide/1_raw/` and run `2_preprocess.py`.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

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


S3_BUCKET = "fcp-indi"
S3_REGION = "us-east-1"
S3_HTTPS_BASE = f"https://s3.amazonaws.com/{S3_BUCKET}"
ABIDE_PCP_PREFIX = "data/Projects/ABIDE_Initiative"
ABIDE_BIDS_PREFIX = "data/Projects/ABIDE/RawDataBIDS"
PHENO_CSV_NAME = "Phenotypic_V1_0b_preprocessed1.csv"

MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))
FILE_ID_SPLIT_RE = re.compile(r"^(?P<site>.+)_(?P<sub7>\d{7})$")


def ensure_local_space(target_dir: Path, min_free_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb < min_free_gb:
        raise SystemExit(
            f"[DISK GUARDRAIL] {free_gb:.2f} GB free in {target_dir} < {min_free_gb:.1f} GB required. "
            "Pass --min-free-gb to override."
        )


def resolve_backend(requested: str) -> str:
    if requested == "aws":
        if shutil.which("aws") is None:
            raise SystemExit(
                "`--backend aws` requested, but `aws` CLI was not found on PATH."
            )
        return "aws"
    if requested == "https":
        return "https"
    return "aws" if shutil.which("aws") is not None else "https"


def verify_compressed_volume(path: Path) -> None:
    """Verify gzip header and inner NIfTI-1 (348B) or FreeSurfer MGH (284B) framing."""
    if path.stat().st_size < 32:
        raise RuntimeError(
            f"Downloaded volume {path.name} is truncated ({path.stat().st_size} bytes)."
        )
    with open(path, "rb") as fh:
        magic = fh.read(2)
    if magic != b"\x1f\x8b":
        raise RuntimeError(f"Downloaded file {path.name} is missing gzip magic bytes.")
    min_hdr = 284 if path.name.lower().endswith(".mgz") else 348
    with gzip.open(path, "rb") as gz:
        hdr = gz.read(min_hdr)
    if len(hdr) < min_hdr:
        raise RuntimeError(
            f"Downloaded volume {path.name} truncated inside {min_hdr}-byte image header."
        )


def list_s3_keys_https(prefix: str, timeout_sec: float = 25.0) -> list[str]:
    """List object keys under `s3://fcp-indi/<prefix>` via anonymous S3 ListObjectsV2 HTTPS."""
    keys: list[str] = []
    token: str | None = None
    while True:
        params: dict[str, str] = {
            "list-type": "2",
            "prefix": prefix,
            "max-keys": "1000",
        }
        if token:
            params["continuation-token"] = token
        url = f"{S3_HTTPS_BASE}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url, headers={"User-Agent": "mulbio-abide-downloader/1.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            root = ET.fromstring(resp.read())
        ns_m = re.match(r"^\{([^}]+)\}", root.tag)
        ns = f"{{{ns_m.group(1)}}}" if ns_m else ""
        for item in root.findall(f"{ns}Contents"):
            k_el = item.find(f"{ns}Key")
            if k_el is not None and k_el.text and not k_el.text.endswith("/"):
                keys.append(k_el.text.strip())
        trunc = root.find(f"{ns}IsTruncated")
        if trunc is not None and (trunc.text or "").strip().lower() == "true":
            nxt = root.find(f"{ns}NextContinuationToken")
            if nxt is not None and nxt.text:
                token = nxt.text.strip()
                continue
        break
    return keys


def download_s3_key(
    s3_key: str,
    dest_path: Path,
    *,
    backend: str,
    min_free_gb: float,
    is_volume: bool = False,
    force: bool = False,
    allow_missing: bool = False,
) -> bool:
    """Download `s3://fcp-indi/<s3_key>` atomically into `dest_path`. Returns True if newly written."""
    if dest_path.is_file() and dest_path.stat().st_size > 0 and not force:
        if is_volume:
            verify_compressed_volume(dest_path)
        return False

    ensure_local_space(dest_path.parent, min_free_gb)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.parent / f".tmp_{dest_path.name}.part"

    try:
        if backend == "aws":
            s3_uri = f"s3://{S3_BUCKET}/{s3_key}"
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
            proc = subprocess.run(
                cmd, capture_output=allow_missing, text=True, check=False
            )
            if proc.returncode != 0:
                part_path.unlink(missing_ok=True)
                if allow_missing:
                    return False
                raise RuntimeError(
                    f"`aws s3 cp` failed ({proc.returncode}) on {s3_uri}"
                )
        else:
            quoted = urllib.parse.quote(s3_key, safe="/")
            https_url = f"{S3_HTTPS_BASE}/{quoted}"
            req = urllib.request.Request(
                https_url, headers={"User-Agent": "mulbio-abide-downloader/1.0"}
            )
            try:
                with (
                    urllib.request.urlopen(req, timeout=90) as resp,
                    open(part_path, "wb") as out_fh,
                ):
                    shutil.copyfileobj(resp, out_fh, length=4 * 1024 * 1024)
            except urllib.error.HTTPError as exc:
                part_path.unlink(missing_ok=True)
                if allow_missing and exc.code == 404:
                    return False
                raise RuntimeError(f"HTTP {exc.code} downloading {https_url}") from exc

        if is_volume:
            verify_compressed_volume(part_path)
        part_path.replace(dest_path)
        return True
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def parse_phenotypic_subjects(
    pheno_csv_path: Path,
    sites: set[str] | None = None,
    subjects_filter: set[str] | None = None,
) -> list[dict[str, str]]:
    """Return ordered, deduplicated ABIDE I phenotypic rows with valid `FILE_ID`s."""
    rows: list[dict[str, str]] = []
    seen_fids: set[str] = set()
    with open(pheno_csv_path, "r", encoding="utf-8", errors="ignore", newline="") as fh:
        for row in csv.DictReader(fh):
            fid = (row.get("FILE_ID") or "").strip()
            if not fid or fid.lower() == "no_filename" or fid in seen_fids:
                continue
            site_id = (row.get("SITE_ID") or "").strip()
            sub_id = (row.get("SUB_ID") or "").strip()
            if sites and site_id.upper() not in sites:
                continue
            if (
                subjects_filter
                and fid not in subjects_filter
                and sub_id not in subjects_filter
            ):
                continue
            seen_fids.add(fid)
            rows.append(row)
    return rows


def resolve_subject_targets(
    row: dict[str, str],
    variant: str,
    pipeline: str,
    strategy: str,
) -> list[tuple[str, str]]:
    """
    Resolve `[(s3_key, local_filename), ...]` for one ABIDE subject row.
    """
    fid = row["FILE_ID"].strip()
    if variant == "freesurfer_brain":
        return [
            (
                f"{ABIDE_PCP_PREFIX}/Outputs/freesurfer/5.1/{fid}/mri/brain.mgz",
                f"{fid}_brain.mgz",
            )
        ]
    if variant == "freesurfer_t1":
        return [
            (
                f"{ABIDE_PCP_PREFIX}/Outputs/freesurfer/5.1/{fid}/mri/T1.mgz",
                f"{fid}_T1.mgz",
            )
        ]
    if variant == "ants_thickness":
        return [
            (
                f"{ABIDE_PCP_PREFIX}/Outputs/ants/anat_thickness/{fid}_anat_thickness.nii.gz",
                f"{fid}_anat_thickness.nii.gz",
            )
        ]
    if variant in {"func_mean", "func_preproc"}:
        return [
            (
                f"{ABIDE_PCP_PREFIX}/Outputs/{pipeline}/{strategy}/{variant}/{fid}_{variant}.nii.gz",
                f"{fid}_{variant}.nii.gz",
            )
        ]
    if variant == "raw_bids_t1":
        m = FILE_ID_SPLIT_RE.match(fid)
        sub_raw = (row.get("SUB_ID") or "").strip()
        sub7 = m.group("sub7") if m else sub_raw.zfill(7)
        site_folder = m.group("site") if m else (row.get("SITE_ID") or "").strip()
        prefix = f"{ABIDE_BIDS_PREFIX}/{site_folder}/sub-{sub7}/"
        keys = [k for k in list_s3_keys_https(prefix) if k.endswith("_T1w.nii.gz")]
        if not keys:
            # Fallback direct BIDS path
            fallback_k = f"{prefix}anat/sub-{sub7}_T1w.nii.gz"
            return [(fallback_k, f"{fid}_T1w.nii.gz")]
        out: list[tuple[str, str]] = []
        for k in sorted(keys):
            bname = k.rsplit("/", 1)[-1]
            suffix = re.sub(rf"^sub-{sub7}_?", "", bname) or "T1w.nii.gz"
            out.append((k, f"{fid}_{suffix}"))
        return out

    raise ValueError(f"Unsupported variant={variant!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download open-access ABIDE I brain volumes and phenotypic CSV from s3://fcp-indi."
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Override datasets/abide/1_raw directory.",
    )
    parser.add_argument(
        "--variant",
        choices=[
            "freesurfer_brain",
            "freesurfer_t1",
            "raw_bids_t1",
            "ants_thickness",
            "func_mean",
            "func_preproc",
        ],
        default="freesurfer_brain",
        help="S3 volume product to pull (default: freesurfer_brain skull-stripped 3D T1w MRI).",
    )
    parser.add_argument(
        "--pipeline",
        choices=["cpac", "ccs", "dparsf", "niak"],
        default="cpac",
        help="Functional pipeline when --variant is func_mean or func_preproc (default: cpac).",
    )
    parser.add_argument(
        "--strategy",
        choices=["filt_global", "filt_noglobal", "nofilt_global", "nofilt_noglobal"],
        default="nofilt_noglobal",
        help="Filtering strategy when --variant is func_mean or func_preproc (default: nofilt_noglobal).",
    )
    parser.add_argument(
        "--sites",
        nargs="+",
        default=None,
        help="Optional SITE_ID filter (e.g. PITT NYU UM_1).",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Optional FILE_ID or SUB_ID whitelist.",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Cap subjects for fast smoke testing.",
    )
    parser.add_argument("--backend", choices=["auto", "aws", "https"], default="auto")
    parser.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch CSV (if absent) and preview target S3 keys.",
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download existing volumes."
    )
    args = parser.parse_args(argv)

    raw_dir = cohort_raw_dir(__file__, args.dest)
    backend = resolve_backend(args.backend)
    raw_dir.mkdir(parents=True, exist_ok=True)

    pheno_key = f"{ABIDE_PCP_PREFIX}/{PHENO_CSV_NAME}"
    pheno_dst = raw_dir / PHENO_CSV_NAME
    print(f"[1_download] Ensuring phenotypic manifest {PHENO_CSV_NAME} -> {pheno_dst}")
    download_s3_key(
        pheno_key,
        pheno_dst,
        backend=backend,
        min_free_gb=args.min_free_gb,
        is_volume=False,
        force=args.force,
    )

    site_set = {s.strip().upper() for s in args.sites} if args.sites else None
    subj_set = {s.strip() for s in args.subjects} if args.subjects else None
    rows = parse_phenotypic_subjects(
        pheno_dst, sites=site_set, subjects_filter=subj_set
    )
    if args.max_subjects is not None:
        rows = rows[: args.max_subjects]
    if not rows:
        raise SystemExit(
            "Matched 0 valid ABIDE subjects in Phenotypic_V1_0b_preprocessed1.csv."
        )

    print(
        f"[1_download] Queued {len(rows)} ABIDE subject(s) | variant={args.variant} | "
        f"backend={backend} -> {raw_dir}"
    )

    if args.dry_run:
        for r in rows[:15]:
            targets = resolve_subject_targets(
                r, args.variant, args.pipeline, args.strategy
            )
            for key, local_name in targets:
                print(
                    f"  - {r['FILE_ID'].strip()}: s3://{S3_BUCKET}/{key} -> volumes/{r['FILE_ID'].strip()}/{local_name}"
                )
        if len(rows) > 15:
            print(f"  ... ({len(rows) - 15} more subjects)")
        return 0

    vol_root = raw_dir / "volumes"
    downloaded = 0
    skipped_existing = 0
    missing_upstream: list[str] = []

    for idx, r in enumerate(rows, start=1):
        fid = r["FILE_ID"].strip()
        targets = resolve_subject_targets(r, args.variant, args.pipeline, args.strategy)
        got_any = False
        for key, local_name in targets:
            dst_vol = vol_root / fid / local_name
            if dst_vol.is_file() and dst_vol.stat().st_size > 0 and not args.force:
                verify_compressed_volume(dst_vol)
                skipped_existing += 1
                got_any = True
                continue
            ok = download_s3_key(
                key,
                dst_vol,
                backend=backend,
                min_free_gb=args.min_free_gb,
                is_volume=True,
                force=args.force,
                allow_missing=True,
            )
            if ok:
                downloaded += 1
                got_any = True
                print(
                    f"[1_download] [{idx}/{len(rows)}] {fid} -> {dst_vol.relative_to(raw_dir)}"
                )

        if not got_any:
            missing_upstream.append(fid)
            print(
                f"[1_download] [WARN] Upstream volume missing for {fid} (variant={args.variant})"
            )

    receipt = {
        "dataset": "abide",
        "s3_bucket": S3_BUCKET,
        "variant": args.variant,
        "pipeline": args.pipeline if args.variant.startswith("func_") else None,
        "strategy": args.strategy if args.variant.startswith("func_") else None,
        "queued_subjects": len(rows),
        "downloaded_files": downloaded,
        "skipped_existing_files": skipped_existing,
        "missing_subjects": missing_upstream,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    tmp_rec = raw_dir / ".tmp_download_manifest.json"
    tmp_rec.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    tmp_rec.replace(raw_dir / "download_manifest.json")

    if downloaded == 0 and skipped_existing == 0:
        raise RuntimeError(
            f"0 ABIDE volumes were downloaded for variant={args.variant}."
        )

    print(
        f"[DONE] ABIDE Tier-1 ready in {raw_dir} | downloaded={downloaded}, "
        f"already_present={skipped_existing}, missing_subjects={len(missing_upstream)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
