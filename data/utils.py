from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import re
import shutil
import tempfile
from typing import Callable, Iterator
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_ROOT = REPO_ROOT / "data" / "raw"
PREPROCESSED_ROOT = REPO_ROOT / "data" / "preprocessed"
TENSORS_ROOT = REPO_ROOT / "data" / "tensors"


def get_subject_dir(tier: str, modality: str, dataset: str, subject_id: str) -> Path:
    """Resolve per-subject directory for 'preprocessed' (Tier 2) or 'tensors' (Tier 3)."""
    roots = {
        "preprocessed": PREPROCESSED_ROOT,
        "tensors": TENSORS_ROOT,
    }
    if tier not in roots:
        raise ValueError(f"tier must be one of {tuple(roots)}, got '{tier}'")
    return roots[tier] / modality / dataset / subject_id


@contextmanager
def temp_scratch_dir(base_dir: Path, prefix: str = ".scratch_") -> Iterator[Path]:
    """Create a temporary scratch directory on the target filesystem and remove it on exit."""
    base_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=prefix, dir=base_dir))
    try:
        yield scratch
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def save_tensor_atomic(payload: object, target_pt_path: Path, min_free_gb: float = 25.0) -> None:
    """Write a .pt file via a sibling temporary file so interrupted runs do not leave partial tensors."""
    import torch

    ensure_free_space(target_pt_path.parent, extra_bytes=64 * 1024**2, min_free_gb=min_free_gb)
    target_pt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_pt_path.with_name(f".tmp_{target_pt_path.name}")
    try:
        torch.save(payload, tmp_path)
        tmp_path.replace(target_pt_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

class DiskSpaceError(RuntimeError):
    """Raised when VM free disk space drops below the configured safety buffer."""


def ensure_free_space(target_dir: Path, extra_bytes: int = 0, min_free_gb: float = 25.0) -> None:
    """Ensure `target_dir` keeps at least `min_free_gb` free after writing `extra_bytes`."""
    probe = target_dir.resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free_bytes = shutil.disk_usage(probe).free
    required_bytes = extra_bytes + int(min_free_gb * (1024**3))
    if free_bytes < required_bytes:
        raise DiskSpaceError(
            f"Disk guardrail on '{probe}': {free_bytes / (1024**3):.2f} GB free, "
            f"need {required_bytes / (1024**3):.2f} GB (includes {min_free_gb:.1f} GB buffer)."
        )


def get_preprocessed_subject_dir(modality: str, dataset: str, subject_id: str) -> Path:
    """Standardize target path: data/preprocessed/<modality>/<dataset>/<subject_id>/"""
    return PREPROCESSED_ROOT / modality / dataset / subject_id


@contextmanager
def atomic_subject_dir(final_dir: Path) -> Iterator[Path]:
    """
    Stage per-subject outputs in a sibling `.tmp_<subject>` folder and atomically
    rename on completion so interrupted runs never leave half-extracted subjects.
    """
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = final_dir.parent / f".tmp_{final_dir.name}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        yield staging_dir
        if final_dir.exists():
            shutil.rmtree(final_dir)
        staging_dir.replace(final_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def extract_folder_from_zip(
    zip_path: str | Path,
    folder_in_zip: str,
    dest_dir: str | Path,
    strip_prefix: bool = False,
    min_free_gb: float = 25.0,
    zf: zipfile.ZipFile | None = None,
    preindexed_members: list[zipfile.ZipInfo] | None = None,
) -> list[Path]:
    """
    Extract a specific subfolder from a .zip archive. Accepts an optional open `zf`
    and `preindexed_members` list so batch loops don't re-read the zip central directory.
    """
    dest_root = Path(dest_dir).resolve()
    prefix = folder_in_zip.strip("/") + "/"
    close_when_done = zf is None
    active_zf = zf if zf is not None else zipfile.ZipFile(zip_path, "r")

    try:
        matches = (
            preindexed_members
            if preindexed_members is not None
            else [info for info in active_zf.infolist() if info.filename.startswith(prefix)]
        )
        if not matches:
            raise FileNotFoundError(f"No entries starting with '{prefix}' in {zip_path}")

        if min_free_gb > 0:
            total_bytes = sum(m.file_size for m in matches if not m.is_dir())
            ensure_free_space(dest_root, extra_bytes=total_bytes, min_free_gb=min_free_gb)

        extracted: list[Path] = []
        for member in matches:
            if member.is_dir():
                continue
            rel_name = (
                member.filename[len(prefix):]
                if (strip_prefix and member.filename.startswith(prefix))
                else member.filename
            )
            if not rel_name:
                continue

            target_path = (dest_root / rel_name).resolve()
            if not target_path.is_relative_to(dest_root):
                raise ValueError(f"Unsafe zip member path: {member.filename}")

            target_path.parent.mkdir(parents=True, exist_ok=True)
            with active_zf.open(member, "r") as src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted.append(target_path)

        return extracted
    finally:
        if close_when_done:
            active_zf.close()


def index_zip_by_regex(
    zf: zipfile.ZipFile,
    subject_pattern: re.Pattern[str],
) -> dict[str, tuple[str, list[zipfile.ZipInfo]]]:
    """
    Single-pass scan of an open ZipFile's central directory.
    Returns `{subject_id: (archive_subject_prefix, [ZipInfo, ...])}`.
    """
    prefixes: dict[str, str] = {}
    grouped: dict[str, list[zipfile.ZipInfo]] = defaultdict(list)

    for info in zf.infolist():
        if info.is_dir():
            continue
        match = subject_pattern.search(info.filename)
        if not match:
            continue
        sid = match.group(1)
        # Capture everything up through `<sid>` as the archive folder prefix to strip
        if sid not in prefixes:
            prefixes[sid] = info.filename[: match.end(1)]
        grouped[sid].append(info)

    return {sid: (prefixes[sid], members) for sid, members in sorted(grouped.items())}


def copy_subject_from_dir(
    src_subject_dir: Path,
    dest_dir: Path,
    min_free_gb: float = 25.0,
) -> list[Path]:
    """Copy an already-unzipped subject directory cleanly into `dest_dir`."""
    files = [p for p in src_subject_dir.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in files)
    if min_free_gb > 0:
        ensure_free_space(dest_dir, extra_bytes=total_bytes, min_free_gb=min_free_gb)

    copied: list[Path] = []
    for src_file in files:
        rel = src_file.relative_to(src_subject_dir)
        dst_file = dest_dir / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        copied.append(dst_file)
    return copied

def extract_folder_from_zip(
    zip_path: str | Path,
    folder_in_zip: str,
    dest_dir: str | Path,
    strip_prefix: bool = False,
    min_free_gb: float = 0.0,
) -> list[Path]:
    """
    Extract only a specific subfolder from a .zip archive.

    Args:
        zip_path: Path to the source .zip file.
        folder_in_zip: Folder path inside the zip (e.g., "ADNI/002_S_0295").
        dest_dir: Local directory where extracted files should be written.
        strip_prefix: If True, writes contents directly inside `dest_dir`
            instead of recreating the `folder_in_zip` parent hierarchy.
        min_free_gb: Optional free-disk guardrail in GB (0 disables check).

    Returns:
        List of extracted file paths.
    """
    zip_path = Path(zip_path)
    dest_root = Path(dest_dir).resolve()
    prefix = folder_in_zip.strip("/") + "/"

    extracted: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        matches = [info for info in zf.infolist() if info.filename.startswith(prefix)]
        if not matches:
            raise FileNotFoundError(f"No entries starting with '{prefix}' found in {zip_path}")

        if min_free_gb > 0:
            total_uncompressed = sum(m.file_size for m in matches)
            dest_root.mkdir(parents=True, exist_ok=True)
            free_bytes = shutil.disk_usage(dest_root).free
            required_bytes = total_uncompressed + int(min_free_gb * (1024**3))
            if free_bytes < required_bytes:
                raise RuntimeError(
                    f"Insufficient disk space: {free_bytes / (1024**3):.2f} GB free, "
                    f"need {required_bytes / (1024**3):.2f} GB."
                )

        for member in matches:
            rel_name = member.filename[len(prefix):] if strip_prefix else member.filename
            if not rel_name:
                continue

            target_path = (dest_root / rel_name).resolve()
            # Guard against zip-slip path traversal ("../" entries)
            if not target_path.is_relative_to(dest_root):
                raise ValueError(f"Unsafe zip member path: {member.filename}")

            if member.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue

            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)  # 1 MB streaming chunks
            extracted.append(target_path)

    return extracted
