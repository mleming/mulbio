"""
data/utils.py

Shared filesystem, disk-space guardrail, zip-streaming, atomic staging, and
longitudinal temporal-anchoring helpers for MulBio dataset pipelines:

    data/<dataset>/{1_raw,2_preprocessed,3_tensor}/<subject_id>/{im,ehr_txt,ehr_tab,gen}/
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Iterator, Literal
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"

TierName = Literal["1_raw", "2_preprocessed", "3_tensor"]
ModalityName = Literal["im", "ehr_txt", "ehr_tab", "gen"]

VALID_TIERS: set[str] = {"1_raw", "2_preprocessed", "3_tensor"}
VALID_MODALITIES: set[str] = {"im", "ehr_txt", "ehr_tab", "gen"}

# Matches: YYYY-MM-DD_d+00000_<desc> or YYYY-MM-DDTHHMM_d-00012_<desc>
TEMPORAL_PREFIX_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2}(?:T\d{4})?)_d(?P<days>[+-]\d{5,})_(?P<desc>.+)$"
)
# Matches: YYYY-MM-DD_to_YYYY-MM-DD_<desc>
SPAN_PREFIX_RE = re.compile(
    r"^(?P<start>\d{4}-\d{2}-\d{2})_to_(?P<end>\d{4}-\d{2}-\d{2})_(?P<desc>.+)$"
)


class DiskSpaceError(RuntimeError):
    """Raised when free disk space would drop below the configured safety floor."""


# ---------------------------------------------------------------------------
# Directory & Path Helpers
# ---------------------------------------------------------------------------

def get_tier_dir(dataset: str, tier: TierName) -> Path:
    if tier not in VALID_TIERS:
        raise ValueError(f"Invalid tier {tier!r}; expected one of {sorted(VALID_TIERS)}")
    path = DATA_ROOT / dataset / tier
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_subject_root(dataset: str, tier: TierName, subject_id: str) -> Path:
    if tier == "1_raw":
        raise ValueError("1_raw remains unsplit by subject; use 2_preprocessed or 3_tensor.")
    return get_tier_dir(dataset, tier) / str(subject_id)


def get_subject_dir(
    dataset: str,
    tier: TierName,
    subject_id: str,
    modality: ModalityName,
) -> Path:
    if modality not in VALID_MODALITIES:
        raise ValueError(
            f"Invalid modality {modality!r}; expected one of {sorted(VALID_MODALITIES)}"
        )
    return get_subject_root(dataset, tier, subject_id) / modality


def iter_subject_modality_dirs(
    dataset: str,
    tier: TierName,
    modality: ModalityName,
) -> Iterator[tuple[str, Path]]:
    tier_root = get_tier_dir(dataset, tier)
    if not tier_root.is_dir():
        return
    for subj_dir in sorted(tier_root.iterdir()):
        if not subj_dir.is_dir() or subj_dir.name.startswith("."):
            continue
        mod_dir = subj_dir / modality
        if mod_dir.is_dir():
            yield subj_dir.name, mod_dir


# ---------------------------------------------------------------------------
# Disk Guardrails & Atomic Staging
# ---------------------------------------------------------------------------

def ensure_free_space(
    target_path: Path,
    extra_bytes: int = 0,
    min_free_gb: float = 20.0,
) -> None:
    check_dir = target_path if target_path.exists() else target_path.parent
    while not check_dir.exists() and check_dir != check_dir.parent:
        check_dir = check_dir.parent
    usage = shutil.disk_usage(check_dir)
    projected_free_gb = (usage.free - max(0, extra_bytes)) / (1024**3)
    if projected_free_gb < min_free_gb:
        raise DiskSpaceError(
            f"Projected free space on {check_dir} ({projected_free_gb:.2f} GiB) "
            f"is below --min-free-gb={min_free_gb:.2f} GiB."
        )


@contextmanager
def temp_scratch_dir(parent_dir: Path, prefix: str = ".scratch_") -> Iterator[Path]:
    parent_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(dir=parent_dir, prefix=prefix))
    try:
        yield tmp_dir
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@contextmanager
def atomic_subject_dir(final_dir: Path) -> Iterator[Path]:
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(dir=final_dir.parent, prefix=f".tmp_{final_dir.name}_")
    )
    try:
        yield staging_dir
        if final_dir.exists():
            shutil.rmtree(final_dir)
        staging_dir.replace(final_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def save_tensor_atomic(
    payload: Any,
    out_path: Path,
    min_free_gb: float = 20.0,
) -> None:
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_free_space(out_path.parent, extra_bytes=64 * (1024**2), min_free_gb=min_free_gb)
    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent,
        prefix=f".tmp_{out_path.stem}_",
        suffix=".part",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Zip Indexing & Streaming Extraction
# ---------------------------------------------------------------------------

def index_zip_by_regex(
    zf: zipfile.ZipFile,
    subject_re: re.Pattern[str],
) -> dict[str, tuple[str, list[zipfile.ZipInfo]]]:
    """
    Group ZipInfo members by the first regex match group (`subject_id`),
    returning `{subject_id: (archive_prefix_up_to_subject, [ZipInfo, ...])}`.
    """
    grouped: dict[str, tuple[str, list[zipfile.ZipInfo]]] = {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        m = subject_re.search(info.filename)
        if not m:
            continue
        sid = m.group(1)
        prefix = info.filename[: m.end(1)].strip("/")
        if sid not in grouped:
            grouped[sid] = (prefix, [info])
        else:
            grouped[sid][1].append(info)
    return dict(sorted(grouped.items()))


def extract_folder_from_zip(
    zip_path: Path,
    folder_in_zip: str,
    dest_dir: Path,
    strip_prefix: bool = False,
    min_free_gb: float = 20.0,
    zf: zipfile.ZipFile | None = None,
    preindexed_members: list[zipfile.ZipInfo] | None = None,
) -> int:
    close_after = zf is None
    archive = zf if zf is not None else zipfile.ZipFile(zip_path, "r")
    norm_prefix = folder_in_zip.strip("/") + "/"
    try:
        members = (
            preindexed_members
            if preindexed_members is not None
            else [
                m
                for m in archive.infolist()
                if not m.is_dir() and m.filename.lstrip("/").startswith(norm_prefix)
            ]
        )
        total_bytes = sum(m.file_size for m in members)
        ensure_free_space(dest_dir, extra_bytes=total_bytes, min_free_gb=min_free_gb)

        extracted = 0
        dest_resolved = dest_dir.resolve()
        for member in members:
            rel_name = member.filename.lstrip("/")
            if strip_prefix and rel_name.startswith(norm_prefix):
                rel_name = rel_name[len(norm_prefix) :]
            if not rel_name:
                continue
            target = (dest_dir / rel_name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe zip path traversal detected: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted += 1
        return extracted
    finally:
        if close_after:
            archive.close()


# ---------------------------------------------------------------------------
# Longitudinal Timestamps, Filenames & Subject Timelines
# ---------------------------------------------------------------------------

def parse_iso_timestamp(iso_str: str) -> datetime:
    """Parse `YYYY-MM-DD`, `YYYY-MM-DDTHHMM`, or full ISO-8601 into a naive datetime."""
    s = iso_str.strip().replace("Z", "")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{4}", s):
        return datetime.strptime(s, "%Y-%m-%dT%H%M")
    if "+" in s[10:]:
        s = s[:10] + s[10:].split("+", 1)[0]
    return datetime.fromisoformat(s)


def compute_days_from_t0(acq_iso: str, t0_iso: str) -> float:
    dt_acq = parse_iso_timestamp(acq_iso)
    dt_t0 = parse_iso_timestamp(t0_iso)
    return (dt_acq - dt_t0).total_seconds() / 86400.0


def _sanitize_descriptor(descriptor: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", descriptor.strip())
    slug = re.sub(r"-{2,}", "-", slug).strip("-._")
    return slug or "item"


def format_temporal_filename(
    acq_iso: str,
    t0_iso: str,
    descriptor: str,
    ext: str,
    include_time_hm: bool = False,
) -> str:
    """
    Format `YYYY-MM-DD[THHMM]_d±NNNNN_<descriptor><ext>`, sorting chronologically via `ls`.
    """
    dt = parse_iso_timestamp(acq_iso)
    date_token = dt.strftime("%Y-%m-%dT%H%M") if include_time_hm else dt.strftime("%Y-%m-%d")
    day_offset = int(round(compute_days_from_t0(acq_iso, t0_iso)))
    sign = "+" if day_offset >= 0 else "-"
    day_token = f"d{sign}{abs(day_offset):05d}"
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    clean_desc = _sanitize_descriptor(descriptor)
    return f"{date_token}_{day_token}_{clean_desc}{clean_ext}"


def format_span_filename(
    start_iso: str,
    end_iso: str,
    descriptor: str,
    ext: str,
) -> str:
    """Format `YYYY-MM-DD_to_YYYY-MM-DD_<descriptor><ext>` for trajectory tensors."""
    d_start = parse_iso_timestamp(start_iso).strftime("%Y-%m-%d")
    d_end = parse_iso_timestamp(end_iso).strftime("%Y-%m-%d")
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    clean_desc = _sanitize_descriptor(descriptor)
    return f"{d_start}_to_{d_end}_{clean_desc}{clean_ext}"


def read_subject_timeline(
    dataset: str,
    tier: TierName,
    subject_id: str,
) -> dict[str, Any] | None:
    tl_path = get_subject_root(dataset, tier, subject_id) / "subject_timeline.json"
    if not tl_path.is_file():
        return None
    try:
        return json.loads(tl_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def write_subject_timeline(
    dataset: str,
    tier: TierName,
    subject_id: str,
    t0_iso: str,
    t0_source: str = "earliest_observed_encounter",
    date_shift_note: str = "",
    static_covariates: dict[str, Any] | None = None,
    censoring: dict[str, Any] | None = None,
    modalities_present: list[str] | None = None,
) -> Path:
    subj_root = get_subject_root(dataset, tier, subject_id)
    subj_root.mkdir(parents=True, exist_ok=True)
    tl_path = subj_root / "subject_timeline.json"

    payload: dict[str, Any] = {
        "subject_id": str(subject_id),
        "dataset": dataset,
        "t0_iso": t0_iso,
        "t0_source": t0_source,
        "date_shift_note": date_shift_note,
        "modalities_present": sorted(set(modalities_present or [])),
        "static_covariates": static_covariates or {},
        "censoring": censoring or {},
    }

    tmp_path = subj_root / ".tmp_subject_timeline.json"
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(tl_path)
    return tl_path


def build_tensor_manifest(dataset: str) -> Path:
    """
    Scan `data/<dataset>/3_tensor/` and build `manifest.parquet` (or `manifest.csv`
    fallback if pandas/pyarrow is unavailable) indexing every `.pt` tensor.
    """
    tier_root = get_tier_dir(dataset, "3_tensor")
    rows: list[dict[str, Any]] = []

    for subj_dir in sorted(tier_root.iterdir()):
        if not subj_dir.is_dir() or subj_dir.name.startswith("."):
            continue
        sid = subj_dir.name
        tl = read_subject_timeline(dataset, "3_tensor", sid) or {}
        t0_iso = tl.get("t0_iso")

        for mod in sorted(VALID_MODALITIES):
            mod_dir = subj_dir / mod
            if not mod_dir.is_dir():
                continue
            for pt_file in sorted(mod_dir.glob("*.pt")):
                acq_iso: str | None = None
                days_from_t0: float | None = None

                m_temp = TEMPORAL_PREFIX_RE.match(pt_file.name)
                m_span = SPAN_PREFIX_RE.match(pt_file.name)
                if m_temp:
                    raw_d = m_temp.group("date")
                    acq_iso = (
                        f"{raw_d[:10]}T{raw_d[11:13]}:{raw_d[13:15]}:00"
                        if "T" in raw_d and len(raw_d) == 15
                        else raw_d
                    )
                    if isinstance(t0_iso, str) and t0_iso:
                        days_from_t0 = round(compute_days_from_t0(acq_iso, t0_iso), 6)
                    else:
                        days_from_t0 = float(int(m_temp.group("days")))
                elif m_span:
                    acq_iso = m_span.group("start")
                    days_from_t0 = (
                        round(compute_days_from_t0(acq_iso, t0_iso), 6)
                        if isinstance(t0_iso, str) and t0_iso
                        else 0.0
                    )

                rows.append(
                    {
                        "dataset": dataset,
                        "subject_id": sid,
                        "modality": mod,
                        "t0_iso": t0_iso,
                        "acq_date_iso": acq_iso,
                        "days_from_t0": days_from_t0,
                        "is_static": pt_file.name.startswith("static_"),
                        "size_bytes": pt_file.stat().st_size,
                        "rel_path": str(pt_file.relative_to(tier_root)),
                    }
                )

    try:
        import pandas as pd  # type: ignore[import-not-found]

        df = pd.DataFrame(rows)
        parquet_path = tier_root / "manifest.parquet"
        try:
            df.to_parquet(parquet_path, index=False)
            return parquet_path
        except Exception:
            csv_path = tier_root / "manifest.csv"
            df.to_csv(csv_path, index=False)
            return csv_path
    except ImportError:
        import csv

        csv_path = tier_root / "manifest.csv"
        fieldnames = [
            "dataset",
            "subject_id",
            "modality",
            "t0_iso",
            "acq_date_iso",
            "days_from_t0",
            "is_static",
            "size_bytes",
            "rel_path",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return csv_path


def rebase_subject_t0_if_earlier(
    dataset: str,
    tier: TierName,
    subject_id: str,
    candidate_t0_iso: str,
) -> str:
    """
    If `candidate_t0_iso` predates the `t0_iso` recorded in `subject_timeline.json`,
    shift existing temporally prefixed filenames across `{im, ehr_txt, ehr_tab, gen}`
    to stay consistent with the new earlier `t0_iso`.
    """
    existing_tl = read_subject_timeline(dataset, tier, subject_id)
    if not existing_tl or not isinstance(existing_tl.get("t0_iso"), str):
        return candidate_t0_iso

    old_t0_iso = str(existing_tl["t0_iso"])
    if parse_iso_timestamp(candidate_t0_iso) >= parse_iso_timestamp(old_t0_iso):
        return old_t0_iso

    subj_root = get_subject_root(dataset, tier, subject_id)
    for mod in VALID_MODALITIES:
        mod_dir = subj_root / mod
        if not mod_dir.is_dir():
            continue
        for fpath in sorted(mod_dir.iterdir()):
            if not fpath.is_file() or fpath.name.startswith("."):
                continue
            m = TEMPORAL_PREFIX_RE.match(fpath.name)
            if not m:
                continue
            raw_d = m.group("date")
            include_hm = "T" in raw_d
            acq_iso = (
                f"{raw_d[:10]}T{raw_d[11:13]}:{raw_d[13:15]}:00"
                if include_hm and len(raw_d) == 15
                else raw_d
            )
            tail = m.group("desc")
            if tail.endswith(".nii.gz"):
                desc, ext = tail[:-7], ".nii.gz"
            else:
                p_tail = Path(tail)
                desc, ext = p_tail.stem, p_tail.suffix
            new_name = format_temporal_filename(
                acq_iso=acq_iso,
                t0_iso=candidate_t0_iso,
                descriptor=desc,
                ext=ext,
                include_time_hm=include_hm,
            )
            if new_name != fpath.name:
                fpath.replace(mod_dir / new_name)

    return candidate_t0_iso
