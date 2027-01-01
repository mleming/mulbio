"""
data/utils.py

Shared filesystem, disk-space guardrail, zip-streaming, atomic staging, and
longitudinal temporal-anchoring helpers for MulBio dataset pipelines:

    data/<dataset>/{1_raw,2_preprocessed,3_tensor}/<subject_id>/{im,ehr_txt,ehr_tab,gen}/
"""

from __future__ import annotations

import contextlib as _u_contextlib
import gzip
import hashlib
import json
import os
import os as _u_os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from pathlib import Path as _u_Path
from typing import IO, Any, Literal

from mulbio._env import install_hint
from mulbio.data.ehr_tab_vocab import (
    DEFAULT_EHR_TAB_VOCAB_SIZE,
    EHR_TAB_VOCAB_SIZE_KEY,
)


def _iter_files_recursive(root_dir: _u_Path) -> list[_u_Path]:
    if not root_dir.is_dir():
        return []
    return sorted(
        p
        for p in root_dir.rglob("*")
        if p.is_file() and not p.name.startswith((".", ".tmp_"))
    )


@_u_contextlib.contextmanager
def _scandir_recursive_files(root_dir: _u_os.PathLike[str] | str):
    def _walk(d: _u_os.PathLike[str] | str):
        with _u_os.scandir(d) as scan_it:
            entries = sorted(scan_it, key=lambda e: e.name)
        for ent in entries:
            if ent.name.startswith((".", ".tmp_")):
                continue
            if ent.is_dir(follow_symlinks=False):
                yield from _walk(ent.path)
            else:
                yield ent

    yield _walk(root_dir)


REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = REPO_ROOT / "datasets"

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

STATIC_PLACEHOLDER_T0 = "2000-01-01"
STATIC_PLACEHOLDER_SOURCE = "static_germline_cohort"
_ADNI_SID_CORE_RE = re.compile(r"(\d{3}_S_\d{4})")
_DECOMPRESS_BIN: str | None = shutil.which("pigz") or shutil.which("gzip")


def current_rss_mb() -> float:
    """Return current resident set size (RSS) in MiB on Linux/macOS."""
    try:
        status = Path("/proc/self/status")
        if status.is_file():
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (ru / (1024.0 * 1024.0)) if sys.platform == "darwin" else (ru / 1024.0)


def decompressor_name() -> str:
    """Return active external gzip binary name (`'pigz'`, `'gzip'`, or `'python-gzip'`)."""
    return Path(_DECOMPRESS_BIN).name if _DECOMPRESS_BIN else "python-gzip"


@contextmanager
def open_text_stream(path: Path) -> Iterator[IO[str]]:
    """
    Stream text lines from plain or `.gz` files, offloading `.gz` decompression
    to `pigz -dc` or `gzip -dc` subprocess pipes when available.
    """
    is_gz = path.name.lower().endswith(".gz")
    proc: subprocess.Popen[str] | None = None
    fh: IO[str] | None = None
    try:
        if is_gz and _DECOMPRESS_BIN is not None:
            proc = subprocess.Popen(
                [_DECOMPRESS_BIN, "-dc", str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1024 * 1024,
            )
            assert proc.stdout is not None
            yield proc.stdout
        elif is_gz:
            fh = gzip.open(
                path, mode="rt", encoding="utf-8", errors="replace", newline=""
            )
            yield fh
        else:
            fh = open(path, encoding="utf-8", errors="replace", newline="")
            yield fh
    finally:
        if fh is not None:
            fh.close()
        if proc is not None:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait()


def resolve_subject_limit(max_subjects: int | None) -> int | None:
    """Normalize CLI `--max-subjects` where `0` or `None` means no cap (all subjects)."""
    if max_subjects is None or max_subjects <= 0:
        return None
    return int(max_subjects)


def normalize_subject_id(raw_sid: str, dataset: str | None = None) -> str:
    """
    Canonicalize subject IDs across modalities (e.g. stripping VCF sample prefixes
    like `ADNI_002_S_0413` or `s_002_S_0413` -> `002_S_0413` when `dataset == 'adni'`).
    """
    cleaned = raw_sid.strip()
    if dataset == "adni" or _ADNI_SID_CORE_RE.search(cleaned):
        m = _ADNI_SID_CORE_RE.search(cleaned)
        if m and (dataset == "adni" or cleaned.upper().startswith("ADNI")):
            return m.group(1)
    return cleaned


def is_modality_complete(mod_dir: Path, ext: str, allow_static: bool = False) -> bool:
    """
    Return True if `mod_dir` contains non-empty outputs matching `ext` with valid
    `YYYY-MM-DD_d+NNNNN_` temporal prefixes (or `static_*` when `allow_static=True`).
    """
    if not mod_dir.is_dir():
        return False
    files = [
        p for p in mod_dir.glob(f"*{ext}") if p.is_file() and not p.name.startswith(".")
    ]
    if not files:
        return False
    return all(
        bool(TEMPORAL_PREFIX_RE.match(p.name))
        or (allow_static and p.name.startswith("static_"))
        for p in files
    )


def normalize_dicom_dt(date_str: str | None, time_str: str | None = None) -> str | None:
    """Convert DICOM DA (`YYYYMMDD` or `YYYY-MM-DD`) + TM (`HHMMSS.frac`) into ISO-8601."""
    if not date_str:
        return None
    clean_d = re.sub(r"[^0-9]", "", date_str.strip())
    if len(clean_d) < 8:
        return None
    iso_date = f"{clean_d[:4]}-{clean_d[4:6]}-{clean_d[6:8]}"
    try:
        parse_iso_timestamp(iso_date)
    except ValueError:
        return None

    if time_str:
        clean_t = re.sub(r"[^0-9]", "", time_str.strip().split(".")[0])
        if clean_t:
            # Handle both 4-digit HHMM and 6-digit HHMMSS (or zero-padded numeric DICOM TM)
            t_pad = (
                clean_t.zfill(6)[:6] if len(clean_t) in (5, 6) else (clean_t + "00")[:6]
            )
            if len(clean_t) >= 4:
                hh, mm, ss = int(t_pad[:2]), int(t_pad[2:4]), int(t_pad[4:6])
                if hh < 24 and mm < 60 and ss < 60 and (hh, mm) != (0, 0):
                    return f"{iso_date}T{hh:02d}:{mm:02d}:{ss:02d}"
    return iso_date


FIT_MANIFEST_NAME = "preprocessing_fit_manifest.json"


def deterministic_train_subset(
    subject_ids: list[str],
    dataset: str,
    seed: int = 42,
    train_ratio: float = 0.8,
    tier_root: Path | str | None = None,
) -> set[str]:
    """
    Return the deterministic SHA-256 `train` subject ID subset for leak-free vocabulary,
    Set-BPE grammar, and feature-scaler fitting.

    This runs during preprocessing, before any Tier-3 split exists, so it cannot use the
    stratified allocation in `splits.py` -- a flat cut over the same hash ordering will
    not agree with a per-stratum cut, and disagrees badly when `train_ratio` differs from
    the eventual `data.ratios[0]`. Pass `tier_root` to record the fitted subjects; the
    splitter then pins them to `train` so none can reach val/test.
    """
    if not subject_ids:
        return set()
    if len(subject_ids) <= 2:
        chosen = {subject_ids[0]}
    else:
        ordered = sorted(
            subject_ids,
            key=lambda sid: hashlib.sha256(
                f"{seed}:{dataset}:{sid}".encode()
            ).hexdigest()
            + f":{sid}",
        )
        n_train = max(1, int(len(ordered) * train_ratio))
        chosen = set(ordered[:n_train])
    if tier_root is not None:
        write_fit_manifest(
            tier_root, dataset, chosen, seed=seed, train_ratio=train_ratio
        )
    return chosen


def write_fit_manifest(
    tier_root: Path | str,
    dataset: str,
    fit_subject_ids: set[str] | list[str],
    seed: int = 42,
    train_ratio: float = 0.8,
) -> Path:
    """Record which subjects shaped the preprocessing artifacts, for the splitter to honour."""
    root = Path(tier_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / FIT_MANIFEST_NAME
    payload = {
        "dataset": dataset,
        "seed": int(seed),
        "train_ratio": float(train_ratio),
        "count": len(set(fit_subject_ids)),
        "fit_subject_ids": sorted(str(s) for s in set(fit_subject_ids)),
    }
    tmp = root / f".tmp_{FIT_MANIFEST_NAME}"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def upsert_subject_timeline(
    dataset: str,
    tier: TierName,
    subject_id: str,
    modality: str | None,
    candidate_t0_iso: str | None = None,
    t0_source: str = "",
    date_shift_note: str = "",
    static_covariates: dict[str, object] | None = None,
    censoring: dict[str, object] | None = None,
    is_static_placeholder: bool = False,
) -> str:
    """
    Atomically merge a modality's metadata into `subject_timeline.json`, rebasing
    existing temporally prefixed filenames if `candidate_t0_iso` predates `t0_iso`,
    and automatically replacing synthetic static-only `t0_iso` placeholders
    (`static_germline_cohort`) when real dated clinical/imaging events arrive.
    """
    existing = read_subject_timeline(dataset, tier, subject_id) or {}
    old_t0 = existing.get("t0_iso") if isinstance(existing.get("t0_iso"), str) else None
    old_src = str(existing.get("t0_source") or "")

    if is_static_placeholder or not candidate_t0_iso:
        resolved_t0 = old_t0 or candidate_t0_iso or STATIC_PLACEHOLDER_T0
        resolved_src = old_src or t0_source or STATIC_PLACEHOLDER_SOURCE
    else:
        if old_t0 is None or old_src == STATIC_PLACEHOLDER_SOURCE:
            # First real dated modality overrides synthetic germline placeholder
            resolved_t0 = candidate_t0_iso
            resolved_src = t0_source or old_src
        else:
            best = min((old_t0, candidate_t0_iso), key=lambda s: parse_iso_timestamp(s))
            resolved_t0 = rebase_subject_t0_if_earlier(dataset, tier, subject_id, best)
            resolved_src = (
                t0_source
                if resolved_t0 != old_t0 and t0_source
                else (old_src or t0_source)
            )

    # A caller with nothing to register passes None (CPTAC does, for a subject with
    # no visits). Unioning that in put `null` into `modalities_present`, and once any
    # real modality was already recorded `sorted` raised TypeError comparing str to None.
    known_mods = set(existing.get("modalities_present", []))
    if modality:
        known_mods.add(modality)
    merged_mods = sorted(known_mods)
    merged_cov = {**existing.get("static_covariates", {}), **(static_covariates or {})}
    merged_cen = {**existing.get("censoring", {}), **(censoring or {})}
    resolved_note = date_shift_note or str(existing.get("date_shift_note") or "")

    write_subject_timeline(
        dataset=dataset,
        tier=tier,
        subject_id=subject_id,
        t0_iso=resolved_t0,
        t0_source=resolved_src,
        date_shift_note=resolved_note,
        static_covariates=merged_cov,
        censoring=merged_cen,
        modalities_present=merged_mods,
    )
    return resolved_t0


def sync_tier3_timeline(
    dataset: str,
    subject_id: str,
    modality: str,
    fallback_t0_iso: str | None = None,
    extra_covariates: dict[str, object] | None = None,
) -> str:
    """Propagate and merge Tier-2 `subject_timeline.json` into Tier-3 for `modality`."""
    t2_tl = read_subject_timeline(dataset, "2_preprocessed", subject_id) or {}
    t2_src = str(t2_tl.get("t0_source") or "")
    t2_t0 = (
        t2_tl.get("t0_iso") if isinstance(t2_tl.get("t0_iso"), str) else fallback_t0_iso
    )
    is_placeholder = (t2_src == STATIC_PLACEHOLDER_SOURCE) and (fallback_t0_iso is None)

    return upsert_subject_timeline(
        dataset=dataset,
        tier="3_tensor",
        subject_id=subject_id,
        modality=modality,
        candidate_t0_iso=t2_t0,
        t0_source=t2_src,
        date_shift_note=str(t2_tl.get("date_shift_note") or ""),
        static_covariates={
            **t2_tl.get("static_covariates", {}),
            **(extra_covariates or {}),
        },
        censoring=t2_tl.get("censoring", {}),
        is_static_placeholder=is_placeholder,
    )


class DiskSpaceError(RuntimeError):
    """Raised when free disk space would drop below the configured safety floor."""


# ---------------------------------------------------------------------------
# Directory & Path Helpers
# ---------------------------------------------------------------------------


def get_tier_dir(dataset: str, tier: TierName) -> Path:
    if tier not in VALID_TIERS:
        raise ValueError(
            f"Invalid tier {tier!r}; expected one of {sorted(VALID_TIERS)}"
        )
    path = DATA_ROOT / dataset / tier
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_subject_root(dataset: str, tier: TierName, subject_id: str) -> Path:
    if tier == "1_raw":
        raise ValueError(
            "1_raw remains unsplit by subject; use 2_preprocessed or 3_tensor."
        )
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
    ensure_free_space(
        out_path.parent, extra_bytes=64 * (1024**2), min_free_gb=min_free_gb
    )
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
                raise ValueError(
                    f"Unsafe zip path traversal detected: {member.filename}"
                )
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
    date_token = (
        dt.strftime("%Y-%m-%dT%H%M") if include_time_hm else dt.strftime("%Y-%m-%d")
    )
    day_offset = int(round(compute_days_from_t0(acq_iso, t0_iso)))
    sign = "+" if day_offset >= 0 else "-"
    day_token = f"d{sign}{abs(day_offset):05d}"
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    clean_desc = _sanitize_descriptor(descriptor)
    return f"{date_token}_{day_token}_{clean_desc}{clean_ext}"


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
            for pt_file in sorted(mod_dir.rglob("*.pt")):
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
        for fpath in sorted(_iter_files_recursive(mod_dir)):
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
                fpath.replace(fpath.parent / new_name)

    return candidate_t0_iso


# --- Multi-cohort dataset specification helpers ---
def parse_dataset_list(dataset_spec: object) -> list[str]:
    """Normalize a single cohort name, `+`/`,`-delimited string, or list of cohorts into ordered cohort names."""
    if isinstance(dataset_spec, str):
        tokens = [
            t.strip()
            for part in dataset_spec.split("+")
            for t in part.split(",")
            if t.strip()
        ]
    elif isinstance(dataset_spec, (list, tuple, set)):
        tokens = []
        for item in dataset_spec:
            tokens.extend(parse_dataset_list(item))
    else:
        raise ValueError(f"Unsupported dataset specification: {dataset_spec!r}")
    deduped = list(dict.fromkeys(tokens))
    if not deduped:
        raise ValueError(f"Empty dataset specification: {dataset_spec!r}")
    return deduped


def format_dataset_label(dataset_spec: object) -> str:
    """Format a single or multi-cohort specification as a canonical string label (e.g. `adni+oasis`)."""
    return "+".join(parse_dataset_list(dataset_spec))


def get_tier_dirs(dataset_spec: object, tier: TierName = "3_tensor") -> dict[str, Path]:
    """Return `{cohort: Path}` mapping for all cohorts in `dataset_spec`."""
    return {
        c: _orig_get_tier_dir_single(c, tier) for c in parse_dataset_list(dataset_spec)
    }


def has_tier3_tensors(dataset_spec: object, tier_root: Path | None = None) -> bool:
    """Return True if at least one `.pt` event shard exists across any cohort in `dataset_spec`."""
    roots = (
        [Path(tier_root)]
        if isinstance(tier_root, Path)
        else list(get_tier_dirs(dataset_spec, "3_tensor").values())
    )
    for r in roots:
        if r.is_dir() and any(
            p.is_file() and not p.name.startswith((".", ".tmp_"))
            for p in r.glob("*/*/**/*.pt")
        ):
            return True
    return False


def discover_tier3_modalities(
    dataset_spec: object, tier_root: Path | None = None
) -> list[str]:
    """Discover union of `VALID_MODALITIES` directories present across `dataset_spec`."""
    roots = (
        [Path(tier_root)]
        if isinstance(tier_root, Path)
        else list(get_tier_dirs(dataset_spec, "3_tensor").values())
    )
    found: set[str] = set()
    for r in roots:
        if not r.is_dir():
            continue
        for subj_dir in r.iterdir():
            if not subj_dir.is_dir() or subj_dir.name.startswith("."):
                continue
            for mod in VALID_MODALITIES:
                if (subj_dir / mod).is_dir():
                    found.add(mod)
    return sorted(found)


if "get_tier_dir" in globals() and not getattr(
    get_tier_dir, "_multi_cohort_wrapped", False
):
    _orig_get_tier_dir_single = get_tier_dir

    # Deliberate widening: this wrapper also accepts a cohort list, so its signature
    # cannot match the original. Suppress the redefinition check alongside no-redef.
    def get_tier_dir(dataset: object, tier: TierName) -> Path:  # type: ignore[no-redef,misc]
        cohorts = parse_dataset_list(dataset)
        if len(cohorts) == 1:
            return _orig_get_tier_dir_single(cohorts[0], tier)
        candidates = [_orig_get_tier_dir_single(c, tier) for c in cohorts]
        for cand in candidates:
            if cand.is_dir() and any(cand.glob("*/*/**/*.pt")):
                return cand
        for cand in candidates:
            if cand.is_dir():
                return cand
        return candidates[0]

    get_tier_dir._multi_cohort_wrapped = True  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Text tokenizer provenance
# ---------------------------------------------------------------------------
TOKENIZER_KEY = "tokenizer"
BYTE_TOKENIZER_ID = "utf8-byte-v1"


def collect_text_tokenizer_ids(
    roots: Sequence[Path] | Path,
    max_files: int = 256,
) -> dict[str, int]:
    """
    Tally the tokenizer each Tier-3 `ehr_txt` payload records under `tokenizer`.

    Tier-3 note tensors are opaque integer sequences: wordpiece ids and raw UTF-8
    byte ids are both `long [L]` with a plausible `attention_mask`, and a trunk
    sized for the larger vocabulary accepts either without error. The only thing
    distinguishing them is this provenance string, so it is worth reading.

    Scans at most `max_files` payloads, spread across subjects rather than taken
    from the first one, so a cohort that changed tokenizer partway is still seen.
    """
    import torch  # lazy, matching this module's convention (see `save_tensor_atomic`)

    root_list = (
        [Path(roots)] if isinstance(roots, (str, Path)) else [Path(r) for r in roots]
    )
    counts: dict[str, int] = {}
    seen = 0
    for root in root_list:
        if not root.is_dir():
            continue
        subject_dirs = sorted(p for p in root.iterdir() if p.is_dir())
        # Round-robin over subjects so the sample is not all one subject's notes.
        per_subject: list[list[Path]] = [
            sorted((d / "ehr_txt").glob("*.pt")) for d in subject_dirs
        ]
        for rank in range(max((len(f) for f in per_subject), default=0)):
            for files in per_subject:
                if rank >= len(files) or seen >= max_files:
                    continue
                try:
                    payload = torch.load(
                        files[rank], map_location="cpu", weights_only=True
                    )
                except Exception:  # unreadable payload is a separate problem
                    continue
                seen += 1
                if isinstance(payload, dict):
                    tok = payload.get(TOKENIZER_KEY)
                    if isinstance(tok, str) and tok:
                        counts[tok] = counts.get(tok, 0) + 1
            if seen >= max_files:
                break
    return counts


def collect_ehr_tab_vocab_sizes(
    roots: Sequence[Path] | Path,
    max_files: int = 256,
) -> dict[int | None, int]:
    """
    Tally the vocabulary each Tier-3 `ehr_tab` payload resolved its ids against.

    Only payloads carrying `feature_token_ids` are counted: one without them never
    touched the vocabulary and has nothing to disagree about. A payload that has
    the ids but no recorded size is tallied under `None` -- it was built before the
    size was stamped, so its ids came from an unknown vocabulary.

    Scans at most `max_files` payloads, spread across subjects rather than taken
    from the first one, so a cohort re-tensorized partway is still seen.
    """
    import torch  # lazy, matching this module's convention (see `save_tensor_atomic`)

    root_list = (
        [Path(roots)] if isinstance(roots, (str, Path)) else [Path(r) for r in roots]
    )
    counts: dict[int | None, int] = {}
    seen = 0
    for root in root_list:
        if not root.is_dir():
            continue
        subject_dirs = sorted(p for p in root.iterdir() if p.is_dir())
        per_subject: list[list[Path]] = [
            sorted((d / "ehr_tab").glob("*.pt")) for d in subject_dirs
        ]
        for rank in range(max((len(f) for f in per_subject), default=0)):
            for files in per_subject:
                if rank >= len(files) or seen >= max_files:
                    continue
                try:
                    payload = torch.load(
                        files[rank], map_location="cpu", weights_only=True
                    )
                except Exception:  # unreadable payload is a separate problem
                    continue
                seen += 1
                if isinstance(payload, dict) and "feature_token_ids" in payload:
                    size = payload.get(EHR_TAB_VOCAB_SIZE_KEY)
                    key = int(size) if isinstance(size, int) and size > 0 else None
                    counts[key] = counts.get(key, 0) + 1
            if seen >= max_files:
                break
    return counts


def verify_ehr_tab_vocab_consistency(
    roots: Sequence[Path] | Path,
    expected: int | None = None,
    max_files: int = 256,
) -> int | None:
    """
    Refuse to train on `ehr_tab` tensors whose ids came from another vocabulary.

    `feature_token_ids` partition into a curated range below `CANONICAL_ID_LIMIT`
    and a cohort-namespaced hashed range above it, and the hashed id is
    `lo + digest % (vocab_size - lo)`. The size therefore selects the id: the same
    MIMIC feature resolves to different ids under 4096 and under 16384. Nothing
    downstream can tell, because both are plausible ids in a table sized for the
    larger one -- training simply converges on a blend of two id spaces.

    This has already happened once in this codebase. The default moved 4096 ->
    8192 -> 16384 while `configs/stage1_ehr_tab_auto.json` kept a pin at 4096, and
    42 of 49 cohort-hashed features in a 109-feature MIMIC spec collapsed onto a
    single embedding with no error raised.

    Returns the single size in use, or None when no payload carries feature ids.
    """
    counts = collect_ehr_tab_vocab_sizes(roots, max_files=max_files)
    if not counts:
        return None

    if None in counts:
        n_legacy = counts[None]
        raise ValueError(
            f"{n_legacy} `ehr_tab` payload(s) carry `feature_token_ids` but do not "
            "record the vocabulary they were resolved against, so they were built "
            "before the size was stamped and their ids cannot be trusted to match "
            f"the current vocabulary of {DEFAULT_EHR_TAB_VOCAB_SIZE}. Re-run "
            "`3_tensorize.py --overwrite` for the affected cohort."
        )

    if len(counts) > 1:
        summary = ", ".join(
            f"{size} ({n} file{'s' if n != 1 else ''})"
            for size, n in sorted(counts.items(), key=lambda kv: kv[0] or 0)
        )
        raise ValueError(
            f"`ehr_tab` tensors were built against {len(counts)} different "
            f"vocabularies: {summary}. The hashed id of a feature depends on the "
            "vocabulary size, so these id spaces are not comparable and the trunk "
            "cannot detect the difference. Re-run `3_tensorize.py --overwrite` for "
            "the affected cohort(s)."
        )

    found = next(iter(counts))
    want = DEFAULT_EHR_TAB_VOCAB_SIZE if expected is None else int(expected)
    if found != want:
        raise ValueError(
            f"`ehr_tab` tensors were built against a vocabulary of {found}, but this "
            f"build resolves features against {want}. Every cohort-hashed feature "
            "would be read under the wrong id. Re-run `3_tensorize.py --overwrite` "
            "for the affected cohort, or train with a build whose "
            f"`DEFAULT_EHR_TAB_VOCAB_SIZE` is {found}."
        )
    return found


def verify_age_prefix_consistency(
    roots: Sequence[Path] | Path,
    max_files: int = 256,
) -> bool | None:
    """
    Refuse to train on `ehr_txt` tensors built with and without the age prefix.

    The prefix changes the token stream, so a cohort that mixes the two is training
    on two different input conventions. The literal prefix is empty both when the
    flag was off and when a subject's age was unknown, so the flag itself is what
    gets compared - an empty prefix on a subject with no recorded age is legitimate.

    Returns the single mode in use, or None when no payload records one (tensors
    built before this field existed).
    """
    import torch

    root_list = (
        [Path(roots)] if isinstance(roots, (str, Path)) else [Path(r) for r in roots]
    )
    modes: dict[bool, int] = {}
    seen = 0
    for root in root_list:
        if not root.is_dir():
            continue
        for subject_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for path in sorted((subject_dir / "ehr_txt").glob("*.pt")):
                if seen >= max_files:
                    break
                try:
                    payload = torch.load(path, map_location="cpu", weights_only=True)
                except Exception:
                    continue
                seen += 1
                if isinstance(payload, dict) and "age_prefix_enabled" in payload:
                    mode = bool(payload["age_prefix_enabled"])
                    modes[mode] = modes.get(mode, 0) + 1
    if len(modes) <= 1:
        return next(iter(modes), None)
    raise ValueError(
        "`ehr_txt` tensors were built both with and without the age prefix "
        f"({modes.get(True, 0)} with, {modes.get(False, 0)} without). The prefix changes "
        "the token stream, so these are two different input conventions. Re-run "
        "`3_tensorize.py --overwrite` for the affected cohort with one setting."
    )


def verify_text_tokenizer_consistency(
    roots: Sequence[Path] | Path,
    max_files: int = 256,
) -> str | None:
    """
    Refuse to train on `ehr_txt` tensors built by more than one tokenizer.

    `datasets/mimic_iv/3_tensorize.py` falls back to a UTF-8 byte tokenizer when
    `transformers` is unavailable. Tensorizing some subjects on a machine that had
    it and others on a machine that did not yields two incompatible id spaces in
    one cohort, and nothing downstream notices: the trunk's embedding table is
    large enough for both, so training converges on a mixture of wordpiece and
    byte sequences that share no vocabulary.

    Returns the single tokenizer id in use, or None when no payload records one.
    """
    counts = collect_text_tokenizer_ids(roots, max_files=max_files)
    if len(counts) <= 1:
        return next(iter(counts), None)
    summary = ", ".join(
        f"{name!r} ({n} file{'s' if n != 1 else ''})"
        for name, n in sorted(counts.items())
    )
    raise ValueError(
        f"`ehr_txt` tensors were built by {len(counts)} different tokenizers: {summary}. "
        "These id spaces are not comparable, and the trunk cannot detect the difference. "
        "Re-run `3_tensorize.py --overwrite` for the affected cohort with one tokenizer. "
        f"({BYTE_TOKENIZER_ID!r} means `transformers` was missing: "
        "install the text extra before re-running.)\n" + install_hint("mulbio[text]")
    )
