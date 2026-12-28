#!/usr/bin/env python3
"""
datasets/oasis/1_download.py

Downloads OASIS neuroimaging archives into datasets/oasis/1_raw/:
  1. Open-access OASIS-1 cross-sectional discs (--oasis1-disc 1 [2 ...], no login).
  2. Open-access OASIS-2 longitudinal MRI parts (--oasis2-part 1 [2], no login).
  3. Credentialed OASIS-3 NITRC-IR / XNAT REST sessions (--sessions, --sessions-file,
     or --oasis3-auto-limit N), reading credentials from ~/.netrc,
     ~/.config/mulbio/secrets.env, NITRC_USERNAME/NITRC_PASSWORD, or TTY prompt.
"""
from __future__ import annotations

import argparse
import csv
import getpass
import io
import netrc
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import zipfile
from urllib.parse import urlparse

DATASETS_DIR = Path(__file__).resolve().parents[1]
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

from _download_utils import DEFAULT_SECRETS_ENV, cohort_raw_dir  # noqa: E402

MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))
XNAT_HOST = os.environ.get("OASIS_XNAT_HOST", "https://www.nitrc.org/ir").rstrip("/")
OASIS_OPEN_BASE = "https://download.nrg.wustl.edu/data"


def ensure_local_space(target_dir: Path, min_free_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb < min_free_gb:
        raise SystemExit(
            f"[DISK GUARDRAIL] {free_gb:.2f} GB free in {target_dir} < {min_free_gb:.1f} GB required. "
            "Pass --min-free-gb to override."
        )


def _load_private_env(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise PermissionError(f"Credential file {path} has mode {oct(mode)}; run: chmod 600 {path}")
    parsed: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        k, v = line.split("=", 1)
        parsed[k.strip()] = v.strip().strip('"').strip("'")
    return parsed


def resolve_nitrc_credentials(
    host_url: str,
    cli_user: str | None = None,
    secrets_env: Path = DEFAULT_SECRETS_ENV,
) -> tuple[str, str]:
    """Resolve NITRC/XNAT credentials without exposing passwords on CLI argv."""
    hostname = urlparse(host_url).hostname or "www.nitrc.org"
    netrc_path = Path.home() / ".netrc"
    if netrc_path.is_file():
        mode = stat.S_IMODE(netrc_path.stat().st_mode)
        if mode & 0o077:
            raise PermissionError(f"~/.netrc has insecure permissions {oct(mode)}; run: chmod 600 ~/.netrc")
        nrc = netrc.netrc(str(netrc_path))
        for cand in (hostname, hostname.removeprefix("www.")):
            auth = nrc.authenticators(cand)
            if auth and auth[0] and auth[2]:
                return auth[0], auth[2]

    merged = {**_load_private_env(secrets_env), **os.environ}
    user = cli_user or merged.get("NITRC_USERNAME") or merged.get("NITRC_USER")
    pw = merged.get("NITRC_PASSWORD")

    if (not user or not pw) and sys.stdin.isatty():
        if not user:
            user = input(f"NITRC username for {hostname}: ").strip()
        if not pw:
            pw = getpass.getpass(f"NITRC password for {user}@{hostname}: ")

    if not user or not pw:
        raise SystemExit(
            f"Missing NITRC credentials for {hostname}. Add `machine {hostname}` to ~/.netrc (chmod 600) "
            f"or set NITRC_USERNAME and NITRC_PASSWORD in {secrets_env} (chmod 600)."
        )
    return user, pw


def _escape_curl_cfg(val: str) -> str:
    return val.replace("\\", "\\\\").replace('"', '\\"')


def open_xnat_jsession(user: str, password: str) -> str:
    """Authenticate once against XNAT via stdin config so credentials stay out of `ps aux`."""
    curl_cfg = f'user = "{_escape_curl_cfg(user)}:{_escape_curl_cfg(password)}"\n'
    res = subprocess.run(
        ["curl", "-sS", "-f", "-L", "--config", "-", f"{XNAT_HOST}/data/JSESSION"],
        input=curl_cfg,
        capture_output=True,
        text=True,
        check=False,
    )
    jsession = res.stdout.strip()
    if res.returncode != 0 or not jsession:
        raise RuntimeError(
            f"Failed to authenticate against {XNAT_HOST} (curl exit {res.returncode}). "
            "Verify your NITRC credentials and signed OASIS-3 Data Use Agreement."
        )
    return jsession


def discover_oasis3_sessions(jsession: str, limit: int) -> list[str]:
    """Query XNAT REST API for the first `limit` OASIS-3 MR session labels."""
    url = (
        f"{XNAT_HOST}/data/archive/projects/OASIS3/experiments"
        "?xsiType=xnat:mrSessionData&format=csv&columns=label,subject_label"
    )
    res = subprocess.run(
        ["curl", "-sS", "-f", "-L", "--config", "-", url],
        input=f'cookie = "JSESSIONID={jsession}"\n',
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"Unable to list OASIS-3 experiments from {XNAT_HOST} (exit {res.returncode}).")

    labels: list[str] = []
    reader = csv.DictReader(io.StringIO(res.stdout))
    for row in reader:
        lbl = (row.get("label") or row.get("ID") or "").strip()
        if lbl.startswith("OAS3") and "_MR_" in lbl:
            labels.append(lbl)
    labels = sorted(set(labels))
    if not labels:
        raise RuntimeError("XNAT returned 0 OASIS-3 MR sessions; verify OASIS-3 project access on NITRC-IR.")
    return labels[:limit]


def download_oasis3_sessions(
    raw_dir: Path,
    sessions: list[str],
    scan_type: str,
    jsession: str,
    min_free_gb: float,
    force: bool = False,
) -> None:
    for exp_id in sessions:
        ensure_local_space(raw_dir, min_free_gb)
        subj_id = exp_id.split("_")[0]
        out_dir = raw_dir / "oasis3" / subj_id / exp_id
        if not force and out_dir.is_dir() and (any(out_dir.rglob("*.nii*")) or any(out_dir.rglob("*.dcm"))):
            print(f"[1_download] SKIP {exp_id} (already extracted in {out_dir})")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        zip_part = raw_dir / f".tmp_{exp_id}.zip.part"
        url = (
            f"{XNAT_HOST}/data/archive/projects/OASIS3/subjects/{subj_id}"
            f"/experiments/{exp_id}/scans/{scan_type}/files?format=zip"
        )
        print(f"[1_download] OASIS-3 {exp_id} (scans={scan_type}) -> {out_dir}")
        res = subprocess.run(
            ["curl", "-sS", "-f", "-L", "--retry", "5", "--config", "-", "-o", str(zip_part), url],
            input=f'cookie = "JSESSIONID={jsession}"\n',
            check=False,
        )
        if res.returncode != 0 or not zip_part.is_file() or not zipfile.is_zipfile(zip_part):
            zip_part.unlink(missing_ok=True)
            raise RuntimeError(
                f"Failed to download valid ZIP for {exp_id} (scan_type={scan_type}, curl exit {res.returncode})."
            )

        with zipfile.ZipFile(zip_part, "r") as zf:
            zf.extractall(out_dir)
        zip_part.unlink(missing_ok=True)


def _download_open_tarball(raw_dir: Path, tar_name: str, marker_subdir: str, min_free_gb: float, force: bool) -> None:
    marker_path = raw_dir / marker_subdir
    if not force and marker_path.is_dir() and (any(marker_path.rglob("*.img")) or any(marker_path.rglob("*.nii*"))):
        print(f"[1_download] SKIP {tar_name} ({marker_path} already populated)")
        return

    ensure_local_space(raw_dir, min_free_gb)
    url = f"{OASIS_OPEN_BASE}/{tar_name}"
    part_dst = raw_dir / f"{tar_name}.part"
    final_dst = raw_dir / tar_name

    wget_cmd = ["wget", "-c", "--retry-connrefused", "--waitretry=5", "--tries=10"]
    if not sys.stdout.isatty():
        wget_cmd.append("-nv")
    wget_cmd.extend(["-O", str(part_dst), url])

    print(f"[1_download] Pulling {url} -> {raw_dir}")
    subprocess.run(wget_cmd, check=True)
    part_dst.replace(final_dst)

    print(f"[1_download] Extracting {final_dst.name} into {raw_dir} ...")
    subprocess.run(["tar", "-xzf", str(final_dst), "-C", str(raw_dir)], check=True)
    final_dst.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OASIS MRI data into datasets/oasis/1_raw.")
    parser.add_argument("--dest", type=Path, default=None, help="Override datasets/oasis/1_raw directory.")
    parser.add_argument(
        "--oasis1-disc",
        type=int,
        nargs="+",
        choices=range(1, 13),
        default=None,
        help="Open-access OASIS-1 cross-sectional disc number(s) 1..12 (no login required).",
    )
    parser.add_argument(
        "--oasis2-part",
        type=int,
        nargs="+",
        choices=[1, 2],
        default=None,
        help="Open-access OASIS-2 longitudinal raw archive part(s) 1..2 (no login required).",
    )
    parser.add_argument("--sessions", nargs="*", default=[], help="OASIS-3 experiment IDs (e.g., OAS30001_MR_d0129).")
    parser.add_argument("--sessions-file", type=Path, default=None, help="CSV/TXT file of OASIS-3 experiment IDs.")
    parser.add_argument(
        "--oasis3-auto-limit",
        type=int,
        default=None,
        help="Auto-discover and download the first N OASIS-3 MR sessions from NITRC-IR.",
    )
    parser.add_argument(
        "--scan-type",
        type=str,
        default="T1w",
        help="XNAT scan type filter, e.g. 'T1w', 'T1w,T2w,FLAIR', or 'ALL' (default: T1w).",
    )
    parser.add_argument("--user", type=str, default=None, help="NITRC username fallback if not in ~/.netrc.")
    parser.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT, help="Disk free-space floor.")
    parser.add_argument("--force", action="store_true", help="Re-download even if extracted files exist.")
    args = parser.parse_args()

    raw_dir = cohort_raw_dir(__file__, args.dest)
    ran_any = False

    if args.oasis1_disc:
        for disc in args.oasis1_disc:
            _download_open_tarball(
                raw_dir,
                tar_name=f"oasis_cross-sectional_disc{disc}.tar.gz",
                marker_subdir=f"disc{disc}",
                min_free_gb=args.min_free_gb,
                force=args.force,
            )
        ran_any = True

    if args.oasis2_part:
        for part in args.oasis2_part:
            _download_open_tarball(
                raw_dir,
                tar_name=f"OAS2_RAW_PART{part}.tar.gz",
                marker_subdir=f"OAS2_RAW_PART{part}",
                min_free_gb=args.min_free_gb,
                force=args.force,
            )
        ran_any = True

    sessions = list(args.sessions)
    if args.sessions_file and args.sessions_file.is_file():
        for line in args.sessions_file.read_text(encoding="utf-8").splitlines():
            tok = line.strip().split(",")[0].strip()
            if tok and not tok.lower().startswith(("experiment", "label", "#")):
                sessions.append(tok)

    if sessions or args.oasis3_auto_limit:
        user, pw = resolve_nitrc_credentials(XNAT_HOST, cli_user=args.user)
        jsession = open_xnat_jsession(user, pw)
        if args.oasis3_auto_limit:
            sessions.extend(discover_oasis3_sessions(jsession, limit=args.oasis3_auto_limit))
        deduped = list(dict.fromkeys(sessions))
        download_oasis3_sessions(
            raw_dir=raw_dir,
            sessions=deduped,
            scan_type=args.scan_type,
            jsession=jsession,
            min_free_gb=args.min_free_gb,
            force=args.force,
        )
        ran_any = True

    if not ran_any:
        raise SystemExit(
            "Specify --oasis1-disc 1 (open cross-sectional), --oasis2-part 1 (open longitudinal), "
            "or --sessions / --sessions-file / --oasis3-auto-limit (OASIS-3 NITRC-IR)."
        )

    print(f"[1_download] Complete. Raw OASIS files ready in {raw_dir}")


if __name__ == "__main__":
    main()