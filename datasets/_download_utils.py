#!/usr/bin/env python3
"""
datasets/_download_utils.py

Stdlib-only helper for cohort `1_download.py` scripts under `datasets/`.
Intentionally imports nothing from `src/mulbio` so raw downloads can run
standalone on any VM or transfer node.
"""
from __future__ import annotations

import getpass
import hashlib
import netrc
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
from urllib.parse import urlparse

DEFAULT_SECRETS_ENV = Path.home() / ".config" / "mulbio" / "secrets.env"


def cohort_raw_dir(script_file: str | Path, override: Path | None = None) -> Path:
    """Resolve `datasets/<cohort>/1_raw` directly from `<cohort>/1_download.py`."""
    if override is not None:
        return override.resolve()
    return Path(script_file).resolve().parent / "1_raw"


def _require_private_permissions(path: Path) -> None:
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise PermissionError(
            f"Credential file {path} has overly permissive mode {oct(mode)}. "
            f"Fix with: chmod 600 {path}"
        )


def _load_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    _require_private_permissions(path)
    out: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        out[key.strip()] = val.strip().strip('"').strip("'")
    return out


def _has_netrc_credentials(hostname: str) -> bool:
    netrc_path = Path.home() / ".netrc"
    if not netrc_path.is_file():
        return False
    _require_private_permissions(netrc_path)
    try:
        auth = netrc.netrc(str(netrc_path)).authenticators(hostname)
        return auth is not None and bool(auth[0]) and bool(auth[2])
    except netrc.NetrcParseError as exc:
        raise ValueError(
            f"Invalid ~/.netrc syntax ({exc}); quote passwords containing spaces."
        ) from exc


def verify_sha256sums(
    raw_dir: Path, checksum_file: str = "SHA256SUMS.txt"
) -> tuple[int, list[str]]:
    """Validate downloaded files against `SHA256SUMS.txt` when provided by the host."""
    manifest = raw_dir / checksum_file
    if not manifest.is_file():
        return 0, []

    checked = 0
    failures: list[str] = []
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        expected_hex, rel_str = parts[0].lower(), parts[1].lstrip("*./")
        fpath = raw_dir / rel_str
        if not fpath.is_file():
            failures.append(f"MISSING: {rel_str}")
            continue

        digest = hashlib.sha256()
        with open(fpath, "rb") as fh:
            for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        checked += 1
        if digest.hexdigest().lower() != expected_hex:
            failures.append(f"MISMATCH: {rel_str}")

    return checked, failures


def download_wget_mirror(
    url: str,
    dest_dir: Path,
    *,
    requires_auth: bool = True,
    user: str | None = None,
    secrets_env: Path = DEFAULT_SECRETS_ENV,
    verify_checksums: bool = True,
    manifest_tag: str | None = None,
) -> Path:
    """Mirror `url` directly into `dest_dir` via GNU `wget` without CLI password exposure."""
    if shutil.which("wget") is None:
        raise RuntimeError("`wget` was not found on PATH.")

    if not url.endswith("/"):
        url += "/"

    parsed = urlparse(url)
    hostname = parsed.hostname or "physionet.org"
    cut_dirs = len([seg for seg in parsed.path.split("/") if seg])
    dest_dir.mkdir(parents=True, exist_ok=True)

    child_env = os.environ.copy()
    temp_wgetrc: Path | None = None
    auth_label = "open-access"

    try:
        if requires_auth:
            if _has_netrc_credentials(hostname):
                auth_label = "~/.netrc"
            else:
                secrets = {**_load_env_file(secrets_env), **os.environ}
                resolved_user = (
                    user
                    or secrets.get("PHYSIONET_USER")
                    or secrets.get("PHYSIONET_USERNAME")
                )
                resolved_pass = secrets.get("PHYSIONET_PASSWORD")

                if not resolved_pass and sys.stdin.isatty():
                    if not resolved_user:
                        resolved_user = input(f"Username for {hostname}: ").strip()
                    resolved_pass = getpass.getpass(
                        f"Password for {resolved_user}@{hostname}: "
                    )

                if not resolved_user or not resolved_pass:
                    raise RuntimeError(
                        f"Missing credentials for {hostname}. Configure ~/.netrc (chmod 600) or "
                        f"set PHYSIONET_USER and PHYSIONET_PASSWORD in {secrets_env} (chmod 600)."
                    )

                shm = (
                    Path("/dev/shm")
                    if Path("/dev/shm").is_dir()
                    else Path(tempfile.gettempdir())
                )
                fd, tmp_name = tempfile.mkstemp(prefix="mulbio_wgetrc_", dir=str(shm))
                os.chmod(tmp_name, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as wf:
                    wf.write(f"http_user = {resolved_user}\n")
                    wf.write(f"http_password = {resolved_pass}\n")
                temp_wgetrc = Path(tmp_name)
                child_env["WGETRC"] = str(temp_wgetrc)
                auth_label = "ephemeral-wgetrc"

        cmd = [
            "wget",
            "-r",
            "-N",
            "-c",
            "-np",
            "-nH",
            f"--cut-dirs={cut_dirs}",
            "-R",
            "index.html*",
            "--reject-regex",
            r"\?C=",
            "--retry-connrefused",
            "--waitretry=5",
            "--tries=10",
            "-P",
            str(dest_dir),
            url,
        ]

        print(f"[1_download] {url} -> {dest_dir} (auth={auth_label})")
        proc = subprocess.run(cmd, env=child_env, check=False)

        if proc.returncode == 6:
            raise RuntimeError(
                f"wget authentication failed (exit 6) for {hostname}. Check ~/.netrc or {secrets_env}."
            )
        if proc.returncode == 8:
            raise RuntimeError(
                f"wget HTTP error (exit 8) on {url}. Verify your PhysioNet credentialing "
                "and signed Data Use Agreement for this dataset version."
            )
        if proc.returncode != 0:
            raise RuntimeError(
                f"wget failed with exit code {proc.returncode} on {url}."
            )

    finally:
        if temp_wgetrc is not None and temp_wgetrc.exists():
            temp_wgetrc.unlink()

    if verify_checksums:
        checked, failures = verify_sha256sums(dest_dir)
        if failures:
            preview = "\n  ".join(failures[:10])
            raise RuntimeError(
                f"SHA-256 mismatch/missing on {len(failures)} file(s) in {dest_dir}:\n  {preview}"
            )
        if checked > 0:
            print(f"[1_download] Verified {checked} file(s) against SHA256SUMS.txt.")

    # Preserve module-specific checksum manifest when pulling multiple URLs into one 1_raw dir
    src_manifest = dest_dir / "SHA256SUMS.txt"
    if manifest_tag and src_manifest.is_file():
        shutil.copy2(src_manifest, dest_dir / f"SHA256SUMS.{manifest_tag}.txt")

    return dest_dir
