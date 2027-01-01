#!/usr/bin/env python3
"""
datasets/mimic_iv/1_download.py

Downloads MIMIC-IV v3.1, MIMIC-CXR-JPG v2.1.0 (chest radiographs + metadata/labels),
and optional MIMIC-IV-Note v2.2 / MIMIC-CXR reports / MIMIC-IV-ECG measurements
from PhysioNet into `datasets/mimic_iv/1_raw/`.

Intentionally imports nothing from `src/mulbio` so raw acquisition can run
standalone on any VM or transfer node. Credentials are resolved from `~/.netrc`
or `~/.config/mulbio/secrets.env` (`chmod 600`) without exposing passwords on CLI argv.

Modes:
  - Default (`python3 datasets/mimic_iv/1_download.py`):
      Mirrors MIMIC-IV v3.1 (`hosp/`, `icu/`) + MIMIC-CXR-JPG v2.1.0 (`mimic_cxr_jpg/`).
  - Bounded CXR subset (`--cxr-max-subjects N`, `--cxr-max-images N`, `--cxr-subjects ...`,
    or `--cxr-partitions p10 p11`):
      Downloads all MIMIC-CXR-JPG metadata/label CSVs (`mimic-cxr-2.0.0-metadata.csv.gz`,
      CheXpert, NegBio, splits, `IMAGE_FILENAMES`, `SHA256SUMS.txt`) and selectively fetches
      only matching chest X-ray JPEGs instead of the full ~570 GB archive.
  - Component toggles:
      `--skip-cxr`, `--cxr-only`, `--include-notes`, `--notes-only`,
      `--include-cxr-reports`, `--include-ecg-measurements`.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import netrc
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

DATASETS_DIR = Path(__file__).resolve().parents[1]
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

from _download_utils import (  # noqa: E402
    DEFAULT_SECRETS_ENV,
    cohort_raw_dir,
    download_wget_mirror,
)  # noqa: E402

MIMIC_IV_URL = "https://physionet.org/files/mimiciv/3.1/"
MIMIC_NOTE_URL = "https://physionet.org/files/mimic-iv-note/2.2/"
MIMIC_CXR_JPG_URL = "https://physionet.org/files/mimic-cxr-jpg/2.1.0/"
MIMIC_CXR_REPORTS_URL = (
    "https://physionet.org/files/mimic-cxr/2.1.0/mimic-cxr-reports.zip"
)
MIMIC_ECG_MEASUREMENTS_URL = (
    "https://physionet.org/files/mimic-iv-ecg/1.0/machine_measurements.csv"
)

CXR_METADATA_FILES: tuple[str, ...] = (
    "SHA256SUMS.txt",
    "IMAGE_FILENAMES",
    "mimic-cxr-2.0.0-metadata.csv.gz",
    "mimic-cxr-2.0.0-split.csv.gz",
    "mimic-cxr-2.0.0-chexpert.csv.gz",
    "mimic-cxr-2.0.0-negbio.csv.gz",
    "mimic-cxr-2.1.0-test-set-labeled.csv",
)
VALID_CXR_PARTITIONS = {f"p{i}" for i in range(10, 20)}
FULL_CXR_ESTIMATED_GB = 575.0
DEFAULT_CXR_MAX_SUBJECTS = 100
MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))


def _check_free_space(
    target_dir: Path, required_free_gb: float, context_label: str
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb < required_free_gb:
        raise SystemExit(
            f"[DISK GUARDRAIL] {context_label}: {free_gb:.1f} GB free on {target_dir} < "
            f"{required_free_gb:.1f} GB required. Use `--cxr-max-subjects N` / `--cxr-partitions p10` "
            "for a bounded CXR subset, or pass `--allow-low-disk` / `--min-free-gb` to override."
        )


def _load_private_env(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise PermissionError(
            f"Credential file {path} has insecure mode {oct(mode)}; run: chmod 600 {path}"
        )
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _resolve_physionet_credentials(
    host_url: str,
    cli_user: str | None = None,
    secrets_env: Path = DEFAULT_SECRETS_ENV,
) -> tuple[str, str] | None:
    """
    Resolve PhysioNet credentials when `~/.netrc` is absent.
    If `~/.netrc` already contains an entry for `physionet.org`, returns `None`
    so `wget` uses `~/.netrc` natively without extra files.
    """
    hostname = urlparse(host_url).hostname or "physionet.org"
    netrc_path = Path.home() / ".netrc"
    if netrc_path.is_file():
        mode = stat.S_IMODE(netrc_path.stat().st_mode)
        if mode & 0o077:
            raise PermissionError(
                f"~/.netrc has insecure mode {oct(mode)}; run: chmod 600 ~/.netrc"
            )
        auth = netrc.netrc(str(netrc_path)).authenticators(hostname)
        if auth and auth[0] and auth[2] and not cli_user:
            return None

    merged = {**_load_private_env(secrets_env), **os.environ}
    user = cli_user or merged.get("PHYSIONET_USERNAME") or merged.get("PHYSIONET_USER")
    pw = merged.get("PHYSIONET_PASSWORD")

    if (not user or not pw) and sys.stdin.isatty():
        if not user:
            user = input(f"PhysioNet username for {hostname}: ").strip()
        if not pw:
            pw = getpass.getpass(f"PhysioNet password for {user}@{hostname}: ")

    if not user or not pw:
        raise SystemExit(
            f"Missing PhysioNet credentials for {hostname}. Configure `machine {hostname}` in ~/.netrc "
            f"(chmod 600) or set PHYSIONET_USERNAME / PHYSIONET_PASSWORD in {secrets_env} (chmod 600)."
        )
    return user, pw


@contextmanager
def _ephemeral_wget_env(
    host_url: str, cli_user: str | None = None
) -> Iterator[dict[str, str]]:
    """Provide an environment dict for `wget` using RAM-backed `0600` `WGETRC` when needed."""
    creds = _resolve_physionet_credentials(host_url, cli_user=cli_user)
    env = dict(os.environ)
    if creds is None:
        yield env
        return

    user, pw = creds
    shm_dir = (
        Path("/dev/shm")
        if Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK)
        else None
    )
    fd, tmp_name = tempfile.mkstemp(
        prefix="mulbio_wgetrc_", dir=str(shm_dir) if shm_dir else None
    )
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(f"http_user = {user}\nhttp_password = {pw}\n")
        env["WGETRC"] = str(tmp_path)
        yield env
    finally:
        tmp_path.unlink(missing_ok=True)


def filter_cxr_image_relpaths(
    image_filenames_txt: Path,
    *,
    subjects: set[str] | None = None,
    partitions: set[str] | None = None,
    max_subjects: int | None = None,
    max_images: int | None = None,
) -> tuple[list[str], int]:
    """
    Filter MIMIC-CXR-JPG `IMAGE_FILENAMES` entries (`files/p10/p10000032/s50414267/<dicom>.jpg`).
    Returns `(selected_rel_paths, num_selected_subjects)`.
    """
    norm_subjects = (
        {s.strip().lstrip("pP") for s in subjects if s.strip()} if subjects else None
    )
    norm_parts = (
        {p.strip().lower() for p in partitions if p.strip()} if partitions else None
    )
    if norm_parts:
        bad = norm_parts - VALID_CXR_PARTITIONS
        if bad:
            raise SystemExit(
                f"Invalid --cxr-partitions {sorted(bad)}; expected values in p10..p19."
            )

    selected: list[str] = []
    seen_subjects: set[str] = set()

    with open(image_filenames_txt, encoding="utf-8", errors="ignore") as fh:
        for raw_line in fh:
            rel = raw_line.strip().lstrip("/")
            if not rel or not rel.lower().endswith(".jpg"):
                continue
            parts = rel.split("/")
            # Expected: ['files', 'p10', 'p10000032', 's50414267', '<dicom_id>.jpg']
            if len(parts) < 5 or parts[0] != "files":
                continue
            part_bucket = parts[1].lower()
            sid = parts[2].lstrip("pP")

            if norm_parts is not None and part_bucket not in norm_parts:
                continue
            if norm_subjects is not None and sid not in norm_subjects:
                continue
            if sid not in seen_subjects:
                if max_subjects is not None and len(seen_subjects) >= max_subjects:
                    continue
                seen_subjects.add(sid)

            selected.append(rel)
            if max_images is not None and len(selected) >= max_images:
                break

    return selected, len(seen_subjects)


def load_sha256_lookup(sha256_file: Path) -> dict[str, str]:
    lookup: dict[str, str] = {}
    if not sha256_file.is_file():
        return lookup
    with open(sha256_file, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            toks = line.strip().split(None, 1)
            if len(toks) == 2 and len(toks[0]) == 64:
                rel = toks[1].strip().lstrip("*./")
                lookup[rel] = toks[0].lower()
    return lookup


def verify_subset_sha256(
    base_dir: Path, rel_paths: list[str], sha_lookup: dict[str, str]
) -> int:
    if not sha_lookup:
        return 0
    verified = 0
    for rel in rel_paths:
        exp = sha_lookup.get(rel)
        if not exp:
            continue
        fpath = base_dir / rel
        if not fpath.is_file():
            raise FileNotFoundError(f"Expected downloaded CXR file missing: {fpath}")
        h = hashlib.sha256()
        with open(fpath, "rb") as fh:
            for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        got = h.hexdigest().lower()
        if got != exp:
            raise RuntimeError(f"SHA-256 mismatch on {rel}: expected {exp}, got {got}")
        verified += 1
    return verified


def download_cxr_subset(
    cxr_dest: Path,
    *,
    user: str | None,
    verify_checksums: bool,
    min_free_gb: float,
    subjects: set[str] | None,
    partitions: set[str] | None,
    max_subjects: int | None,
    max_images: int | None,
    metadata_only: bool,
) -> None:
    """Download MIMIC-CXR-JPG metadata CSVs plus a filtered subset of chest X-ray JPEGs."""
    if shutil.which("wget") is None:
        raise SystemExit("`wget` is required for PhysioNet MIMIC-CXR-JPG downloads.")

    _check_free_space(cxr_dest, min_free_gb, "MIMIC-CXR-JPG subset")
    cxr_dest.mkdir(parents=True, exist_ok=True)
    cut_dirs = len([p for p in urlparse(MIMIC_CXR_JPG_URL).path.split("/") if p])

    with _ephemeral_wget_env(MIMIC_CXR_JPG_URL, cli_user=user) as wget_env:
        meta_urls = [
            f"{MIMIC_CXR_JPG_URL.rstrip('/')}/{fname}" for fname in CXR_METADATA_FILES
        ]
        print(
            f"[1_download] Pulling MIMIC-CXR-JPG metadata & label tables -> {cxr_dest}"
        )
        meta_cmd = [
            "wget",
            "-N",
            "-c",
            "-x",
            "-nH",
            f"--cut-dirs={cut_dirs}",
            "-P",
            str(cxr_dest),
            *meta_urls,
        ]
        if not sys.stdout.isatty():
            meta_cmd.insert(1, "-nv")
        subprocess.run(meta_cmd, env=wget_env, check=True)

        sha_lookup = (
            load_sha256_lookup(cxr_dest / "SHA256SUMS.txt") if verify_checksums else {}
        )
        if verify_checksums and sha_lookup:
            meta_rels = [
                f
                for f in CXR_METADATA_FILES
                if f != "SHA256SUMS.txt" and (cxr_dest / f).is_file()
            ]
            n_meta_ok = verify_subset_sha256(cxr_dest, meta_rels, sha_lookup)
            print(
                f"[1_download] Verified SHA-256 on {n_meta_ok} MIMIC-CXR-JPG metadata file(s)."
            )

        if metadata_only:
            print(
                "[1_download] `--cxr-metadata-only` set; skipping JPEG image downloads."
            )
            return

        img_list_path = cxr_dest / "IMAGE_FILENAMES"
        selected_rels, n_subjs = filter_cxr_image_relpaths(
            img_list_path,
            subjects=subjects,
            partitions=partitions,
            max_subjects=max_subjects,
            max_images=max_images,
        )
        if not selected_rels:
            raise SystemExit(
                "Filtered 0 MIMIC-CXR-JPG images; check --cxr-subjects / --cxr-partitions."
            )

        missing_rels = [
            rel
            for rel in selected_rels
            if not (cxr_dest / rel).is_file() or (cxr_dest / rel).stat().st_size == 0
        ]
        print(
            f"[1_download] Selected {len(selected_rels):,} CXR JPEG(s) across {n_subjs:,} subject(s) "
            f"({len(missing_rels):,} to download, {len(selected_rels) - len(missing_rels):,} cached)."
        )

        if missing_rels:
            _check_free_space(cxr_dest, min_free_gb, "MIMIC-CXR-JPG image batch")
            url_list_file = cxr_dest / ".tmp_cxr_urls.txt"
            try:
                base_u = MIMIC_CXR_JPG_URL.rstrip("/")
                url_list_file.write_text(
                    "\n".join(f"{base_u}/{rel}" for rel in missing_rels) + "\n",
                    encoding="utf-8",
                )
                img_cmd = [
                    "wget",
                    "-c",
                    "--retry-connrefused",
                    "--waitretry=5",
                    "--tries=10",
                    "-x",
                    "-nH",
                    f"--cut-dirs={cut_dirs}",
                    "-P",
                    str(cxr_dest),
                    "-i",
                    str(url_list_file),
                ]
                if not sys.stdout.isatty():
                    img_cmd.insert(1, "-nv")
                subprocess.run(img_cmd, env=wget_env, check=True)
            finally:
                url_list_file.unlink(missing_ok=True)

        if verify_checksums and sha_lookup:
            n_img_ok = verify_subset_sha256(cxr_dest, selected_rels, sha_lookup)
            print(f"[1_download] Verified SHA-256 on {n_img_ok:,} CXR JPEG(s).")


def download_single_physionet_file(
    url: str, dest_file: Path, user: str | None, min_free_gb: float
) -> None:
    if dest_file.is_file() and dest_file.stat().st_size > 0:
        print(
            f"[1_download] SKIP {dest_file.name} (already present in {dest_file.parent})"
        )
        return
    _check_free_space(dest_file.parent, min_free_gb, dest_file.name)
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    part = dest_file.parent / f".tmp_{dest_file.name}.part"
    with _ephemeral_wget_env(url, cli_user=user) as wget_env:
        cmd = [
            "wget",
            "-c",
            "--retry-connrefused",
            "--waitretry=5",
            "--tries=10",
            "-O",
            str(part),
            url,
        ]
        if not sys.stdout.isatty():
            cmd.insert(1, "-nv")
        print(f"[1_download] Pulling {url} -> {dest_file}")
        subprocess.run(cmd, env=wget_env, check=True)
    part.replace(dest_file)


def resolve_cxr_dest_dir(raw_dir: Path) -> Path:
    """Use flat `1_raw/` if CXR metadata was previously mirrored there, else `1_raw/mimic_cxr_jpg/`."""
    if (raw_dir / "mimic-cxr-2.0.0-metadata.csv.gz").is_file() and (
        raw_dir / "files"
    ).is_dir():
        return raw_dir
    return raw_dir / "mimic_cxr_jpg"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dest", type=Path, default=None, help="Override datasets/mimic_iv/1_raw."
    )
    parser.add_argument(
        "--user",
        default=None,
        help="PhysioNet username fallback if ~/.netrc is not configured.",
    )

    # Core module toggles
    parser.add_argument(
        "--skip-cxr",
        action="store_true",
        help="Skip MIMIC-CXR-JPG v2.1.0 chest X-ray download.",
    )
    parser.add_argument(
        "--cxr-only", action="store_true", help="Only download MIMIC-CXR-JPG v2.1.0."
    )
    parser.add_argument(
        "--include-notes", action="store_true", help="Also pull MIMIC-IV-Note v2.2."
    )
    parser.add_argument(
        "--skip-notes",
        action="store_true",
        help="Skip MIMIC-IV-Note v2.2 clinical notes download (downloaded by default).",
    )
    parser.add_argument(
        "--notes-only", action="store_true", help="Only pull MIMIC-IV-Note v2.2."
    )
    parser.add_argument(
        "--include-cxr-reports",
        action="store_true",
        help="Also pull `mimic-cxr-reports.zip` from MIMIC-CXR v2.1.0.",
    )
    parser.add_argument(
        "--include-ecg-measurements",
        action="store_true",
        help="Also pull `machine_measurements.csv` (~174 MB) from MIMIC-IV-ECG v1.0.",
    )

    # Selective / disk-safe MIMIC-CXR-JPG subset options
    parser.add_argument(
        "--cxr-max-subjects",
        type=int,
        default=None,
        help="Download chest X-rays for at most N subjects (recommended on VMs with <600 GB free disk).",
    )
    parser.add_argument(
        "--cxr-max-images",
        type=int,
        default=None,
        help="Cap total downloaded CXR JPEGs.",
    )
    parser.add_argument(
        "--cxr-subjects",
        nargs="+",
        default=None,
        help="Specific subject_id(s) for CXR download.",
    )
    parser.add_argument(
        "--cxr-partitions",
        nargs="+",
        default=None,
        help="Restrict CXR JPEGs to specific PhysioNet prefix buckets (`p10` .. `p19`, ~57 GB each).",
    )
    parser.add_argument(
        "--full-cxr",
        action="store_true",
        help="Download the full MIMIC-CXR-JPG v2.1.0 archive (~570 GB) instead of the default minimal subset.",
    )
    parser.add_argument(
        "--cxr-metadata-only",
        action="store_true",
        help="Download only MIMIC-CXR-JPG metadata/CheXpert/NegBio CSVs and IMAGE_FILENAMES without JPEGs.",
    )

    parser.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    parser.add_argument(
        "--allow-low-disk",
        action="store_true",
        help="Bypass the ~575 GB free-disk preflight check when mirroring full MIMIC-CXR-JPG.",
    )
    parser.add_argument(
        "--no-verify", action="store_true", help="Skip SHA256SUMS.txt verification."
    )
    args = parser.parse_args(argv)
    if (
        not args.full_cxr
        and args.cxr_max_subjects is None
        and args.cxr_max_images is None
        and not args.cxr_subjects
        and not args.cxr_partitions
    ):
        args.cxr_max_subjects = DEFAULT_CXR_MAX_SUBJECTS

    if args.notes_only and args.cxr_only:
        raise SystemExit("Pass either --notes-only or --cxr-only, not both.")

    raw_dir = cohort_raw_dir(__file__, args.dest)
    verify = not args.no_verify

    want_core_ehr = not (args.notes_only or args.cxr_only)
    want_notes = bool((not args.skip_notes and not args.cxr_only) or args.notes_only or args.include_notes)
    want_cxr = bool(args.cxr_only or (not args.skip_cxr and not args.notes_only))

    if want_core_ehr:
        _check_free_space(raw_dir, args.min_free_gb, "MIMIC-IV v3.1")
        download_wget_mirror(
            url=MIMIC_IV_URL,
            dest_dir=raw_dir,
            user=args.user,
            verify_checksums=verify,
            manifest_tag="mimiciv_3.1",
        )

    if want_notes:
        _check_free_space(raw_dir, args.min_free_gb, "MIMIC-IV-Note v2.2")
        download_wget_mirror(
            url=MIMIC_NOTE_URL,
            dest_dir=raw_dir,
            user=args.user,
            verify_checksums=verify,
            manifest_tag="mimic_iv_note_2.2",
        )

    if args.include_ecg_measurements:
        download_single_physionet_file(
            url=MIMIC_ECG_MEASUREMENTS_URL,
            dest_file=raw_dir / "mimic_iv_ecg" / "machine_measurements.csv",
            user=args.user,
            min_free_gb=args.min_free_gb,
        )

    if want_cxr:
        cxr_dest = resolve_cxr_dest_dir(raw_dir)
        is_subset = (
            any(
                x is not None
                for x in (
                    args.cxr_max_subjects,
                    args.cxr_max_images,
                    args.cxr_subjects,
                    args.cxr_partitions,
                )
            )
            or args.cxr_metadata_only
        )

        if is_subset:
            download_cxr_subset(
                cxr_dest=cxr_dest,
                user=args.user,
                verify_checksums=verify,
                min_free_gb=args.min_free_gb,
                subjects=set(args.cxr_subjects) if args.cxr_subjects else None,
                partitions=set(args.cxr_partitions) if args.cxr_partitions else None,
                max_subjects=args.cxr_max_subjects,
                max_images=args.cxr_max_images,
                metadata_only=args.cxr_metadata_only,
            )
        else:
            if not args.allow_low_disk:
                _check_free_space(
                    cxr_dest,
                    max(args.min_free_gb, FULL_CXR_ESTIMATED_GB),
                    "Full MIMIC-CXR-JPG v2.1.0 (~570 GB)",
                )
            download_wget_mirror(
                url=MIMIC_CXR_JPG_URL,
                dest_dir=cxr_dest,
                user=args.user,
                verify_checksums=verify,
                manifest_tag="mimic_cxr_jpg_2.1.0",
            )

    if args.include_cxr_reports:
        cxr_dest = resolve_cxr_dest_dir(raw_dir)
        download_single_physionet_file(
            url=MIMIC_CXR_REPORTS_URL,
            dest_file=cxr_dest / "mimic-cxr-reports.zip",
            user=args.user,
            min_free_gb=args.min_free_gb,
        )

    print(f"[DONE] MIMIC-IV raw assets ready under {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
