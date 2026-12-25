from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Literal
import zipfile

TierName = Literal[
    "raw",
    "preprocessed",
    "tensor",
    "1_raw",
    "2_preprocessed",
    "3_tensor",
]
SubjectTierName = Literal[
    "preprocessed",
    "tensor",
    "2_preprocessed",
    "3_tensor",
]
ModalityName = Literal["im", "ehr_txt", "ehr_tab", "gen"]

DATA_ROOT = Path(__file__).resolve().parent
REPO_ROOT = DATA_ROOT.parent

TIER_DIRS: dict[str, str] = {
    "raw": "1_raw",
    "preprocessed": "2_preprocessed",
    "tensor": "3_tensor",
    "1_raw": "1_raw",
    "2_preprocessed": "2_preprocessed",
    "3_tensor": "3_tensor",
}
VALID_MODALITIES: frozenset[str] = frozenset({"im", "ehr_txt", "ehr_tab", "gen"})
TIMELINE_FILENAME = "subject_timeline.json"

_SLUG_CLEAN_RE = re.compile(r"[^A-Za-z0-9._-]+")
_TEMPORAL_PREFIX_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2}(?:T\d{4})?|nodate)_d(?P<offset>[+-]\d{5,})_(?P<stem>.+)$"
)


class DiskSpaceError(RuntimeError):
    """Raised when free disk space drops below the configured safety buffer."""


def get_tier_dir(dataset: str, tier: TierName) -> Path:
    """Resolve `data/<dataset>/{1_raw,2_preprocessed,3_tensor}`."""
    folder = TIER_DIRS.get(tier)
    if folder is None:
        raise ValueError(f"tier must be one of {sorted(TIER_DIRS)}, got '{tier}'")
    return DATA_ROOT / dataset / folder


def get_metadata_dir(dataset: str, tier: SubjectTierName = "2_preprocessed") -> Path:
    """Resolve `data/<dataset>/<tier>/_metadata` for cohort-wide codebooks/normalizers."""
    tier_dir = get_tier_dir(dataset, tier)
    if tier_dir.name == "1_raw":
        raise ValueError("Tier '1_raw' does not host _metadata; use '2_preprocessed' or '3_tensor'.")
    return tier_dir / "_metadata"


def get_subject_root(dataset: str, tier: SubjectTierName, subject_id: str) -> Path:
    """
    Resolve `data/<dataset>/{2_preprocessed,3_tensor}/<subject_id>` across all modalities.
    Rejects `1_raw`, which holds unsplit downloaded source files.
    """
    tier_dir = get_tier_dir(dataset, tier)
    if tier_dir.name == "1_raw":
        raise ValueError("Tier '1_raw' does not use per-subject directories; use get_tier_dir().")
    return tier_dir / subject_id


def get_subject_dir(
    dataset: str,
    tier: SubjectTierName,
    subject_id: str,
    modality: ModalityName,
) -> Path:
    """Resolve `data/<dataset>/{2_preprocessed,3_tensor}/<subject_id>/{im,ehr_txt,ehr_tab,gen}`."""
    if modality not in VALID_MODALITIES:
        raise ValueError(f"modality must be one of {sorted(VALID_MODALITIES)}, got '{modality}'")
    return get_subject_root(dataset, tier, subject_id) / modality


def iter_subject_roots(dataset: str, tier: SubjectTierName) -> Iterator[tuple[str, Path]]:
    """Yield `(subject_id, subject_root)` pairs, skipping hidden `.` and `_metadata` folders."""
    tier_dir = get_tier_dir(dataset, tier)
    if not tier_dir.is_dir():
        return
    for subj_root in sorted(tier_dir.iterdir()):
        if not subj_root.is_dir():
            continue
        if subj_root.name.startswith((".", "_")):
            continue
        yield subj_root.name, subj_root


def iter_subject_modality_dirs(
    dataset: str,
    tier: SubjectTierName,
    modality: ModalityName,
) -> Iterator[tuple[str, Path]]:
    """Yield `(subject_id, modality_dir)` pairs for existing `<tier>/<subject_id>/<modality>`."""
    if modality not in VALID_MODALITIES:
        raise ValueError(f"modality must be one of {sorted(VALID_MODALITIES)}, got '{modality}'")
    for sid, subj_root in iter_subject_roots(dataset, tier):
        mod_dir = subj_root / modality
        if mod_dir.is_dir():
            yield sid, mod_dir


# ---------------------------------------------------------------------------
# Longitudinal Timestamp & Filename Helpers
# ---------------------------------------------------------------------------


def _coerce_datetime(value: datetime | date | str) -> datetime:
    """Convert a `datetime`, `date`, or ISO-8601 string into a naive `datetime`."""
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1]
    if len(cleaned) == 8 and cleaned.isdigit():
        return datetime.strptime(cleaned, "%Y%m%d")
    return datetime.fromisoformat(cleaned).replace(tzinfo=None)


def compute_days_from_t0(
    acq_dt: datetime | date | str,
    t0_dt: datetime | date | str,
) -> float:
    """Return exact fractional days elapsed between `t0_dt` and `acq_dt`."""
    dt_acq = _coerce_datetime(acq_dt)
    dt_t0 = _coerce_datetime(t0_dt)
    return (dt_acq - dt_t0).total_seconds() / 86400.0


def sanitize_stem(stem: str) -> str:
    """Normalize a descriptive filename stem into clean ASCII slug characters."""
    cleaned = _SLUG_CLEAN_RE.sub("-", stem.strip()).strip("-_")
    return cleaned or "record"


def format_day_offset(days_from_t0: float) -> str:
    """Format fractional days as a signed, zero-padded integer token like `d+00737` or `d-00014`."""
    rounded = int(round(days_from_t0))
    sign = "+" if rounded >= 0 else "-"
    return f"d{sign}{abs(rounded):05d}"


def format_temporal_filename(
    stem: str,
    ext: str,
    *,
    acq_dt: datetime | date | str | None = None,
    days_from_t0: float | None = None,
    t0_dt: datetime | date | str | None = None,
    include_time: bool = False,
    is_static: bool = False,
) -> str:
    """
    Build a canonical longitudinal filename:
      - Static priors (germline genomics): `static_<stem>.<ext>`
      - Dated encounters:                  `YYYY-MM-DD[THHMM]_d+NNNNN_<stem>.<ext>`
      - Relative-only encounters:          `nodate_d+NNNNN_<stem>.<ext>`
    """
    clean_stem = sanitize_stem(stem)
    clean_ext = ext if ext.startswith(".") else f".{ext}"

    if is_static:
        return f"static_{clean_stem}{clean_ext}"

    if days_from_t0 is None:
        if acq_dt is not None and t0_dt is not None:
            days_from_t0 = compute_days_from_t0(acq_dt, t0_dt)
        else:
            raise ValueError(
                "Provide `days_from_t0` (or both `acq_dt` and `t0_dt`) when `is_static=False`."
            )

    if acq_dt is not None:
        dt_obj = _coerce_datetime(acq_dt)
        date_token = dt_obj.strftime("%Y-%m-%dT%H%M" if include_time else "%Y-%m-%d")
    else:
        date_token = "nodate"

    offset_token = format_day_offset(days_from_t0)
    return f"{date_token}_{offset_token}_{clean_stem}{clean_ext}"


def format_span_filename(
    stem: str,
    ext: str,
    start_dt: datetime | date | str | None = None,
    end_dt: datetime | date | str | None = None,
) -> str:
    """Build a date-range filename for dense streams (`YYYY-MM-DD_to_YYYY-MM-DD_<stem>.<ext>`)."""
    clean_stem = sanitize_stem(stem)
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    start_tok = _coerce_datetime(start_dt).strftime("%Y-%m-%d") if start_dt else "nodate"
    end_tok = _coerce_datetime(end_dt).strftime("%Y-%m-%d") if end_dt else "nodate"
    return f"{start_tok}_to_{end_tok}_{clean_stem}{clean_ext}"


def parse_temporal_prefix(filename: str) -> dict[str, Any] | None:
    """Extract `date_token`, `day_offset_int`, and `stem` from a dated filename if matched."""
    if filename.startswith("static_"):
        return {"is_static": True, "date_token": None, "day_offset_int": None, "stem": filename[7:]}
    match = _TEMPORAL_PREFIX_RE.match(filename)
    if not match:
        return None
    return {
        "is_static": False,
        "date_token": None if match.group("date") == "nodate" else match.group("date"),
        "day_offset_int": int(match.group("offset")),
        "stem": match.group("stem"),
    }


def write_subject_timeline(
    dataset: str,
    tier: SubjectTierName,
    subject_id: str,
    *,
    t0_iso: str | None,
    dates_are_deid_shifted: bool = False,
    age_at_t0_years: float | None = None,
    sex: str | None = None,
    last_followup_days: float | None = None,
    outcomes: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically write `<tier>/<subject_id>/subject_timeline.json`."""
    subj_root = get_subject_root(dataset, tier, subject_id)
    subj_root.mkdir(parents=True, exist_ok=True)
    target = subj_root / TIMELINE_FILENAME
    tmp = subj_root / f".tmp_{TIMELINE_FILENAME}"

    payload: dict[str, Any] = {
        "subject_id": subject_id,
        "dataset": dataset,
        "t0_iso": t0_iso,
        "dates_are_deid_shifted": dates_are_deid_shifted,
        "age_at_t0_years": age_at_t0_years,
        "sex": sex,
        "last_followup_days": last_followup_days,
        "outcomes": outcomes or {},
    }
    if extra:
        payload["extra"] = extra

    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def read_subject_timeline(
    dataset: str,
    tier: SubjectTierName,
    subject_id: str,
) -> dict[str, Any] | None:
    """Load `<tier>/<subject_id>/subject_timeline.json` if present."""
    path = get_subject_root(dataset, tier, subject_id) / TIMELINE_FILENAME
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Disk Space, Atomic Staging & Archive Extraction Helpers
# ---------------------------------------------------------------------------


def ensure_free_space(target_dir: Path, extra_bytes: int = 0, min_free_gb: float = 25.0) -> None:
    """Verify `target_dir` retains at least `min_free_gb` free after writing `extra_bytes`."""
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


@contextmanager
def atomic_subject_dir(final_dir: Path) -> Iterator[Path]:
    """
    Stage outputs in `<subject_id>/.tmp_<modality>` and atomically rename on completion.
    Cleans up `<subject_id>/` on error if no other modality subfolders are present.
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
        if final_dir.parent.exists() and not any(final_dir.parent.iterdir()):
            final_dir.parent.rmdir()
        raise


@contextmanager
def temp_scratch_dir(base_dir: Path, prefix: str = ".scratch_") -> Iterator[Path]:
    """Create a temporary scratch directory on the target filesystem and remove it on exit."""
    base_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=prefix, dir=base_dir))
    try:
        yield scratch
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def extract_folder_from_zip(
    zip_path: str | Path,
    folder_in_zip: str,
    dest_dir: str | Path,
    strip_prefix: bool = False,
    min_free_gb: float = 25.0,
    zf: zipfile.ZipFile | None = None,
    preindexed_members: list[zipfile.ZipInfo] | None = None,
) -> list[Path]:
    """Extract a subfolder from a `.zip` archive in streaming 1 MB chunks."""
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
                member.filename[len(prefix) :]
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
    """Single-pass scan of an open ZipFile returning `{subject_id: (prefix, [ZipInfo, ...])}`."""
    prefixes: dict[str, str] = {}
    grouped: dict[str, list[zipfile.ZipInfo]] = defaultdict(list)

    for info in zf.infolist():
        if info.is_dir():
            continue
        match = subject_pattern.search(info.filename)
        if not match:
            continue
        sid = match.group(1)
        if sid not in prefixes:
            prefixes[sid] = info.filename[: match.end(1)]
        grouped[sid].append(info)

    return {sid: (prefixes[sid], members) for sid, members in sorted(grouped.items())}


def save_tensor_atomic(payload: object, target_pt_path: Path, min_free_gb: float = 25.0) -> None:
    """Write a `.pt` file via a sibling `.tmp_` file and rename on completion."""
    import torch

    ensure_free_space(target_pt_path.parent, extra_bytes=64 * (1024**2), min_free_gb=min_free_gb)
    target_pt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_pt_path.with_name(f".tmp_{target_pt_path.name}")
    try:
        torch.save(payload, tmp_path)
        tmp_path.replace(target_pt_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def build_tensor_manifest(dataset: str) -> list[dict[str, Any]]:
    """
    Scan `data/<dataset>/3_tensor/<subject_id>/<modality>/*.pt` and compile a flat manifest.
    Writes `manifest.parquet` if `pyarrow`/`pandas` is installed, else `manifest.jsonl`.
    """
    import torch

    tensor_root = get_tier_dir(dataset, "3_tensor")
    rows: list[dict[str, Any]] = []

    for sid, subj_root in iter_subject_roots(dataset, "3_tensor"):
        timeline = read_subject_timeline(dataset, "3_tensor", sid) or {}
        for modality in sorted(VALID_MODALITIES):
            mod_dir = subj_root / modality
            if not mod_dir.is_dir():
                continue
            for pt_path in sorted(mod_dir.glob("*.pt")):
                parsed = parse_temporal_prefix(pt_path.stem) or {}
                days_val: float | None = None
                acq_iso: str | None = parsed.get("date_token")

                try:
                    header = torch.load(pt_path, map_location="cpu", weights_only=True, mmap=True)
                    if isinstance(header, dict):
                        raw_days = header.get("days_from_t0")
                        if isinstance(raw_days, torch.Tensor) and raw_days.numel() == 1:
                            val = float(raw_days.item())
                            days_val = None if math.isnan(val) else val
                        if "acq_date_iso" in header and header["acq_date_iso"]:
                            acq_iso = str(header["acq_date_iso"])
                except Exception:
                    if parsed.get("day_offset_int") is not None:
                        days_val = float(parsed["day_offset_int"])

                rows.append(
                    {
                        "dataset": dataset,
                        "subject_id": sid,
                        "modality": modality,
                        "rel_path": str(pt_path.relative_to(tensor_root)),
                        "is_static": bool(parsed.get("is_static", False)),
                        "acq_date_iso": acq_iso,
                        "days_from_t0": days_val,
                        "t0_iso": timeline.get("t0_iso"),
                        "age_at_t0_years": timeline.get("age_at_t0_years"),
                        "sex": timeline.get("sex"),
                    }
                )

    if not tensor_root.is_dir():
        return rows

    try:
        import pandas as pd  # type: ignore[import-untyped]

        out_parquet = tensor_root / "manifest.parquet"
        tmp_parquet = tensor_root / ".tmp_manifest.parquet"
        pd.DataFrame(rows).to_parquet(tmp_parquet, index=False)
        tmp_parquet.replace(out_parquet)
    except ImportError:
        out_jsonl = tensor_root / "manifest.jsonl"
        tmp_jsonl = tensor_root / ".tmp_manifest.jsonl"
        tmp_jsonl.write_text(
            "".join(json.dumps(r) + "\n" for r in rows),
            encoding="utf-8",
        )
        tmp_jsonl.replace(out_jsonl)

    return rows