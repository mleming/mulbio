#!/usr/bin/env python3
"""
datasets/ixi/1_download.py

Downloads open-access IXI (Information eXtraction from Images, CC BY-SA 3.0)
multi-contrast brain MRI tarballs (`IXI-T1.tar`, `IXI-T2.tar`, `IXI-PD.tar`,
`IXI-MRA.tar`, optional `IXI-DTI.tar`) and the `IXI.xls` demographics sheet
into `datasets/ixi/1_raw/` with no login or DUA wait.

Intentionally imports nothing from `src/mulbio` so raw acquisition can run
standalone on any VM or transfer node.

Usage:
    python3 datasets/ixi/1_download.py --dry-run
    python3 datasets/ixi/1_download.py --modalities T1 T2 PD MRA
    python3 datasets/ixi/1_download.py --modalities T1 --base-url https://mirror.example.org/IXI
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import urllib.error
import urllib.request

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


DEFAULT_IXI_MIRRORS: tuple[str, ...] = (
    os.environ.get("IXI_BASE_URL", "").strip(),
    "http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI",
    "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI",
)
MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))

MODALITY_ARCHIVES: dict[str, tuple[str, float]] = {
    "T1": ("IXI-T1.tar", 3.9),
    "T2": ("IXI-T2.tar", 3.5),
    "PD": ("IXI-PD.tar", 3.5),
    "MRA": ("IXI-MRA.tar", 2.9),
    "DTI": ("IXI-DTI.tar", 11.2),
}
DEFAULT_MODALITIES: tuple[str, ...] = ("T1", "T2", "PD", "MRA")
METADATA_FILENAME = "IXI.xls"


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
            f"[DISK GUARDRAIL] Downloading ~{need_gb:.2f} GB into {target_dir} ({free_gb:.2f} GB free) "
            f"would drop below the {min_free_gb:.1f} GB safety floor. Pass --min-free-gb to adjust."
        )


def parse_modalities(tokens: list[str]) -> list[str]:
    out: list[str] = []
    for tok in tokens:
        for sub in tok.split(","):
            m = sub.strip().upper()
            if not m:
                continue
            if m == "ALL":
                out.extend(MODALITY_ARCHIVES.keys())
                continue
            if m not in MODALITY_ARCHIVES:
                raise SystemExit(
                    f"Unsupported IXI modality {sub!r}. Valid choices: {', '.join(MODALITY_ARCHIVES)} or ALL."
                )
            out.append(m)
    dedup = list(dict.fromkeys(out))
    if not dedup:
        raise SystemExit("No IXI modalities requested.")
    return dedup


def verify_tar_framing(path: Path) -> bool:
    """Confirm `path` is a readable tar archive with >=1 `.nii` / `.nii.gz` entry."""
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    try:
        with tarfile.open(path, mode="r:*") as tf:
            for member in tf:
                if member.isfile() and member.name.lower().endswith(
                    (".nii.gz", ".nii")
                ):
                    return True
        return False
    except (tarfile.TarError, OSError, EOFError):
        return False


def _probe_url(url: str, timeout_sec: float = 20.0) -> int | None:
    if url.startswith("file://"):
        local_p = Path(urllib.request.url2pathname(url[7:]))
        return local_p.stat().st_size if local_p.is_file() else None
    req = urllib.request.Request(
        url,
        method="HEAD",
        headers={"User-Agent": "mulbio-ixi-downloader/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            clen = resp.headers.get("Content-Length")
            return int(clen) if clen and clen.isdigit() else 0
    except urllib.error.HTTPError as err:
        if err.code == 405:
            req_get = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "mulbio-ixi-downloader/1.0",
                    "Range": "bytes=0-0",
                },
            )
            try:
                with urllib.request.urlopen(req_get, timeout=timeout_sec) as resp:
                    cr = resp.headers.get("Content-Range", "")
                    if "/" in cr and cr.rsplit("/", 1)[-1].isdigit():
                        return int(cr.rsplit("/", 1)[-1])
                    return 0
            except Exception:
                return None
        return None
    except Exception:
        return None


def resolve_working_mirror(
    explicit_base: str | None, probe_filename: str, timeout_sec: float = 20.0
) -> str:
    candidates = (
        [explicit_base.rstrip("/")]
        if explicit_base
        else [m.rstrip("/") for m in DEFAULT_IXI_MIRRORS if m]
    )
    for base in candidates:
        if _probe_url(f"{base}/{probe_filename}", timeout_sec=timeout_sec) is not None:
            return base
    raise SystemExit(
        f"Could not reach `{probe_filename}` on candidate IXI mirror(s): {candidates}.\n"
        "Verify upstream availability at https://brain-development.org/ixi-dataset/ and pass "
        "`--base-url <mirror_url>` (or set `IXI_BASE_URL`)."
    )


def download_file_atomic(
    url: str, dest: Path, timeout_sec: float = 60.0
) -> tuple[int, str]:
    """Stream `url` into `dest` via a `.part_` temporary file, returning `(bytes, sha256)`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.parent / f".part_{dest.name}"
    existing = part.stat().st_size if part.is_file() else 0

    headers = {"User-Agent": "mulbio-ixi-downloader/1.0"}
    if existing > 0 and not url.startswith("file://"):
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        code = getattr(resp, "status", 200)
        mode = "ab" if (existing > 0 and code == 206) else "wb"
        with open(part, mode) as out_fh:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out_fh.write(chunk)

    digest = hashlib.sha256()
    total = 0
    with open(part, "rb") as fh:
        while True:
            blk = fh.read(4 * 1024 * 1024)
            if not blk:
                break
            digest.update(blk)
            total += len(blk)
    part.replace(dest)
    return total, digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Download open-access IXI MRI tarballs and IXI.xls into datasets/ixi/1_raw."
    )
    p.add_argument(
        "--dest", type=Path, default=None, help="Override datasets/ixi/1_raw directory."
    )
    p.add_argument(
        "--modalities",
        nargs="+",
        default=list(DEFAULT_MODALITIES),
        help="IXI sequences to fetch: T1 T2 PD MRA DTI or ALL (default: T1 T2 PD MRA).",
    )
    p.add_argument(
        "--include-dti", action="store_true", help="Also include IXI-DTI.tar (~11 GB)."
    )
    p.add_argument(
        "--no-metadata",
        action="store_true",
        help="Skip downloading IXI.xls demographics table.",
    )
    p.add_argument(
        "--base-url", type=str, default=None, help="Override upstream IXI mirror URL."
    )
    p.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download archives even if already valid.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Report planned downloads without writing bytes.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_dir = cohort_raw_dir(__file__, args.dest)
    mods = parse_modalities(args.modalities)
    if args.include_dti and "DTI" not in mods:
        mods.append("DTI")

    planned: list[tuple[str, float]] = []
    if not args.no_metadata:
        planned.append((METADATA_FILENAME, 0.001))
    for m in mods:
        planned.append(MODALITY_ARCHIVES[m])

    est_bytes = int(sum(gb for _, gb in planned) * (1024**3))
    if args.dry_run:
        base_disp = (args.base_url or DEFAULT_IXI_MIRRORS[1]).rstrip("/")
        print(f"[DRY-RUN] IXI 1_download -> {raw_dir}")
        for fname, est_gb in planned:
            print(f"  - {base_disp}/{fname:<16} (~{est_gb:.2f} GB)")
        return 0

    ensure_local_space(raw_dir, required_bytes=est_bytes, min_free_gb=args.min_free_gb)
    base_url = resolve_working_mirror(
        args.base_url, planned[0][0], timeout_sec=args.timeout
    )

    manifest_entries: list[dict[str, object]] = []
    for fname, est_gb in planned:
        dest_p = raw_dir / fname
        is_tar = fname.endswith(".tar")
        if dest_p.is_file() and not args.overwrite:
            if (is_tar and verify_tar_framing(dest_p)) or (
                not is_tar and dest_p.stat().st_size > 128
            ):
                print(
                    f"[SKIP] {fname} already present and valid ({dest_p.stat().st_size / (1024**2):.1f} MB)."
                )
                continue

        ensure_local_space(
            raw_dir,
            required_bytes=int(est_gb * (1024**3)),
            min_free_gb=args.min_free_gb,
        )
        url = f"{base_url}/{fname}"
        print(f"[GET]  {url} -> {dest_p}")
        n_bytes, sha256 = download_file_atomic(url, dest_p, timeout_sec=args.timeout)
        if is_tar and not verify_tar_framing(dest_p):
            dest_p.unlink(missing_ok=True)
            raise SystemExit(
                f"Downloaded archive {fname} failed tar framing check (removed corrupt file)."
            )
        manifest_entries.append(
            {"filename": fname, "url": url, "size_bytes": n_bytes, "sha256": sha256}
        )
        print(f"[OK]   {fname} ({n_bytes / (1024**2):.2f} MB, sha256={sha256[:12]}...)")

    if manifest_entries:
        man_path = raw_dir / "download_manifest.json"
        payload = {
            "dataset": "ixi",
            "downloaded_at_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "base_url": base_url,
            "files": manifest_entries,
        }
        man_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"[DONE] IXI raw mirror ready in {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
