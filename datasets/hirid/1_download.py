#!/usr/bin/env python3
"""
datasets/hirid/1_download.py

Downloads HiRID v1.1.1 (High time-resolution ICU dataset from Bern University
Hospital / Inselspital & ETH Zurich) from PhysioNet into `datasets/hirid/1_raw/`.

Intentionally imports nothing from `src/mulbio` so raw acquisition can run
standalone on any VM or transfer node. Credentials are resolved from `~/.netrc`
or `~/.config/mulbio/secrets.env` (`chmod 600`) without exposing passwords on CLI argv.

Usage:
    python3 datasets/hirid/1_download.py --dry-run
    python3 datasets/hirid/1_download.py
    python3 datasets/hirid/1_download.py --format csv --unpack
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlparse

DATASETS_DIR = Path(__file__).resolve().parents[1]
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

from _download_utils import (  # noqa: E402
    DEFAULT_SECRETS_ENV,
    _has_netrc_credentials,
    _load_env_file,
    cohort_raw_dir,
    download_wget_mirror,
)

HIRID_BASE_URL = "https://physionet.org/files/hirid/1.1.1/"
MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))

ARCHIVE_SETS: dict[str, tuple[str, ...]] = {
    "parquet": (
        "SHA256SUMS.txt",
        "reference_data.tar.gz",
        "raw_stage/observation_tables_parquet.tar.gz",
        "raw_stage/pharma_records_parquet.tar.gz",
    ),
    "csv": (
        "SHA256SUMS.txt",
        "reference_data.tar.gz",
        "raw_stage/observation_tables_csv.tar.gz",
        "raw_stage/pharma_records_csv.tar.gz",
    ),
    "both": (
        "SHA256SUMS.txt",
        "reference_data.tar.gz",
        "raw_stage/observation_tables_parquet.tar.gz",
        "raw_stage/pharma_records_parquet.tar.gz",
        "raw_stage/observation_tables_csv.tar.gz",
        "raw_stage/pharma_records_csv.tar.gz",
    ),
}

ESTIMATED_GB: dict[str, float] = {
    "parquet": 7.5,
    "csv": 14.0,
    "both": 21.5,
}


def ensure_local_space(
    target_dir: Path, required_gb: float, min_free_gb: float
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb - required_gb < min_free_gb:
        raise SystemExit(
            f"[DISK GUARDRAIL] Downloading ~{required_gb:.1f} GB into {target_dir} ({free_gb:.2f} GB free) "
            f"would drop below the {min_free_gb:.1f} GB safety floor. Pass --min-free-gb to adjust."
        )


def _prepare_wget_auth_env(
    hostname: str,
    user: str | None,
    secrets_env: Path,
) -> tuple[dict[str, str], Path | None, str]:
    child_env = os.environ.copy()
    if _has_netrc_credentials(hostname):
        return child_env, None, "~/.netrc"

    secrets = {**_load_env_file(secrets_env), **os.environ}
    resolved_user = (
        user or secrets.get("PHYSIONET_USER") or secrets.get("PHYSIONET_USERNAME")
    )
    resolved_pass = secrets.get("PHYSIONET_PASSWORD")

    if not resolved_pass and sys.stdin.isatty():
        if not resolved_user:
            resolved_user = input(f"Username for {hostname}: ").strip()
        resolved_pass = getpass.getpass(f"Password for {resolved_user}@{hostname}: ")

    if not resolved_user or not resolved_pass:
        raise RuntimeError(
            f"Missing credentials for {hostname}. Configure ~/.netrc (chmod 600) or "
            f"set PHYSIONET_USERNAME and PHYSIONET_PASSWORD in {secrets_env} (chmod 600)."
        )

    shm = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    fd, tmp_name = tempfile.mkstemp(prefix="mulbio_hirid_wgetrc_", dir=str(shm))
    os.chmod(tmp_name, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as wf:
        wf.write(f"http_user = {resolved_user}\n")
        wf.write(f"http_password = {resolved_pass}\n")
    temp_wgetrc = Path(tmp_name)
    child_env["WGETRC"] = str(temp_wgetrc)
    return child_env, temp_wgetrc, "ephemeral-wgetrc"


def verify_selected_sha256sums(
    raw_dir: Path, selected_rel_paths: tuple[str, ...]
) -> int:
    manifest = raw_dir / "SHA256SUMS.txt"
    if not manifest.is_file():
        return 0

    expected_by_rel: dict[str, str] = {}
    for raw_line in manifest.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            expected_by_rel[parts[1].lstrip("*./")] = parts[0].lower()

    checked = 0
    failures: list[str] = []
    for rel in selected_rel_paths:
        if rel == "SHA256SUMS.txt":
            continue
        fpath = raw_dir / rel
        if not fpath.is_file():
            failures.append(f"MISSING: {rel}")
            continue
        exp = expected_by_rel.get(rel)
        if not exp:
            continue
        digest = hashlib.sha256()
        with open(fpath, "rb") as fh:
            for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        checked += 1
        if digest.hexdigest().lower() != exp:
            failures.append(f"MISMATCH: {rel}")

    if failures:
        joined = "\n  ".join(failures)
        raise RuntimeError(f"SHA-256 verification failed in {raw_dir}:\n  {joined}")
    return checked


def _safe_unpack_tarball(tar_path: Path, target_dir: Path) -> int:
    resolved_root = target_dir.resolve()
    with tarfile.open(tar_path, mode="r:*") as tf:
        safe_members: list[tarfile.TarInfo] = []
        for member in tf.getmembers():
            dest = (resolved_root / member.name).resolve()
            if dest != resolved_root and resolved_root not in dest.parents:
                raise RuntimeError(
                    f"Refusing unsafe tar member path {member.name!r} in {tar_path}"
                )
            safe_members.append(member)
        try:
            tf.extractall(path=resolved_root, members=safe_members, filter="data")
        except TypeError:
            tf.extractall(path=resolved_root, members=safe_members)
        return len(safe_members)


def download_selective_hirid(
    base_url: str,
    raw_dir: Path,
    rel_files: tuple[str, ...],
    *,
    user: str | None,
    secrets_env: Path,
    verify_checksums: bool,
) -> None:
    base = base_url.rstrip("/")
    parsed = urlparse(base + "/")

    if parsed.scheme == "file":
        src_root = Path(parsed.path)
        for rel in rel_files:
            src_f = src_root / rel
            if not src_f.is_file():
                if rel == "SHA256SUMS.txt":
                    continue
                raise FileNotFoundError(f"Local mirror missing {src_f}")
            dst_f = raw_dir / rel
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
        if verify_checksums:
            n_ok = verify_selected_sha256sums(raw_dir, rel_files)
            if n_ok:
                print(
                    f"[1_download:hirid] Verified {n_ok} archive(s) against SHA256SUMS.txt."
                )
        return

    if shutil.which("wget") is None:
        raise RuntimeError("`wget` was not found on PATH.")

    hostname = parsed.hostname or "physionet.org"
    child_env, temp_wgetrc, auth_label = _prepare_wget_auth_env(
        hostname, user, secrets_env
    )
    try:
        for rel in rel_files:
            url = f"{base}/{rel}"
            dst_f = raw_dir / rel
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                "wget",
                "-c",
                "-N",
                "--retry-connrefused",
                "--waitretry=5",
                "--tries=10",
                "-P",
                str(dst_f.parent),
                url,
            ]
            print(f"[1_download:hirid] {url} -> {dst_f} (auth={auth_label})")
            proc = subprocess.run(cmd, env=child_env, check=False)
            if proc.returncode == 6:
                raise RuntimeError(
                    f"wget authentication failed (exit 6) for {hostname}."
                )
            if proc.returncode == 8:
                raise RuntimeError(
                    f"wget HTTP error (exit 8) on {url}. Confirm your PhysioNet credentialing "
                    "and approved HiRID v1.1.1 data-owner access request."
                )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"wget failed with exit code {proc.returncode} on {url}."
                )
    finally:
        if temp_wgetrc is not None and temp_wgetrc.exists():
            temp_wgetrc.unlink()

    if verify_checksums:
        n_ok = verify_selected_sha256sums(raw_dir, rel_files)
        if n_ok:
            print(
                f"[1_download:hirid] Verified {n_ok} archive(s) against SHA256SUMS.txt."
            )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Download HiRID v1.1.1 into datasets/hirid/1_raw."
    )
    p.add_argument(
        "--dest", type=Path, default=None, help="Override datasets/hirid/1_raw."
    )
    p.add_argument(
        "--base-url",
        type=str,
        default=HIRID_BASE_URL,
        help="Override PhysioNet HiRID v1.1.1 URL.",
    )
    p.add_argument(
        "--user",
        type=str,
        default=None,
        help="PhysioNet username if ~/.netrc is not configured.",
    )
    p.add_argument(
        "--format",
        choices=["parquet", "csv", "both"],
        default="parquet",
        help="Raw table archive format to fetch under raw_stage/ (default: parquet, ~7 GB).",
    )
    p.add_argument(
        "--full-mirror",
        action="store_true",
        help="Mirror the full PhysioNet folder (~35+ GB).",
    )
    p.add_argument(
        "--unpack",
        action="store_true",
        help="Extract downloaded `.tar.gz` archives in place.",
    )
    p.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    p.add_argument(
        "--no-verify", action="store_true", help="Skip SHA256SUMS.txt verification."
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned files without downloading.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_dir = cohort_raw_dir(__file__, args.dest)

    if args.full_mirror:
        if args.dry_run:
            print(
                f"[DRY-RUN:hirid] Full recursive PhysioNet mirror: {args.base_url} -> {raw_dir}"
            )
            return 0
        ensure_local_space(raw_dir, required_gb=35.0, min_free_gb=args.min_free_gb)
        download_wget_mirror(
            url=args.base_url,
            dest_dir=raw_dir,
            requires_auth=not args.base_url.startswith("file://"),
            user=args.user,
            verify_checksums=not args.no_verify,
        )
        return 0

    rel_files = ARCHIVE_SETS[args.format]
    est_gb = ESTIMATED_GB[args.format] * (2.0 if args.unpack else 1.0)
    if args.dry_run:
        base = args.base_url.rstrip("/")
        print(
            f"[DRY-RUN:hirid] Selective {args.format} pull (~{est_gb:.1f} GB) -> {raw_dir}"
        )
        for rel in rel_files:
            print(f"  - {base}/{rel}")
        return 0

    ensure_local_space(raw_dir, required_gb=est_gb, min_free_gb=args.min_free_gb)
    download_selective_hirid(
        base_url=args.base_url,
        raw_dir=raw_dir,
        rel_files=rel_files,
        user=args.user,
        secrets_env=DEFAULT_SECRETS_ENV,
        verify_checksums=not args.no_verify,
    )

    if args.unpack:
        for rel in rel_files:
            if not rel.endswith(".tar.gz"):
                continue
            tar_p = raw_dir / rel
            if tar_p.is_file():
                print(f"[UNPACK] Extracting {rel} -> {tar_p.parent} ...")
                n_m = _safe_unpack_tarball(tar_p, tar_p.parent)
                print(f"  -> extracted {n_m} member(s).")

    print(f"[DONE] HiRID raw files ready in {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
