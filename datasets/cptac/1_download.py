#!/usr/bin/env python3
"""
datasets/cptac/1_download.py

Downloads multi-modal CPTAC (CPTAC-3 & CPTAC-2) clinical, genomic, pathology-report,
and radiology imaging archives into `datasets/cptac/1_raw/` from the two official NCI APIs:

  1. NCI Genomic Data Commons (GDC REST API, `https://api.gdc.cancer.gov`):
     - Open-access clinical, demographic, survival & longitudinal follow-up JSON (`/cases`)
     - Open-access Masked Somatic Mutation `.maf.gz` tables (`/files` + batched `POST /data`)
     - Open-access Pathology Report PDFs / clinical text supplements (`/files` + batched `POST /data`)
     - Optional controlled-access germline/somatic `.vcf.gz` when `--include-controlled`
       is passed alongside `GDC_TOKEN` in `~/.config/mulbio/secrets.env` (`chmod 600`)
       or `--gdc-token-file`.

  2. The Cancer Imaging Archive (TCIA NBIA v4 REST API,
     `https://services.cancerimagingarchive.net/nbia-api/services/v4`):
     - Open-access 3D DICOM radiology series (`MR`, `CT`, `PT`) across `CPTAC-GBM`,
       `CPTAC-CCRCC`, `CPTAC-LUAD`, `CPTAC-LSCC`, `CPTAC-PDA`, `CPTAC-UCEC`,
       `CPTAC-HNSCC`, `CPTAC-CM`, `CPTAC-SAR`, and `CPTAC-AML`, joined 1-to-1 to GDC
       via CPTAC subject IDs (`C3L-XXXXX`, `C3N-XXXXX`, etc.).

Intentionally imports nothing from `src/mulbio` so raw downloads can run standalone
on any VM or transfer node.

Usage:
    python3 datasets/cptac/1_download.py --dry-run
    python3 datasets/cptac/1_download.py --tcia-collections CPTAC-GBM CPTAC-CCRCC --max-subjects 50
    python3 datasets/cptac/1_download.py --include-controlled --gdc-token-file ~/.config/mulbio/gdc_token.txt
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import random
import shutil
import ssl
import stat
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

DATASETS_DIR = Path(__file__).resolve().parents[1]
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

try:
    from _download_utils import DEFAULT_SECRETS_ENV, _load_env_file, cohort_raw_dir
except ImportError:
    DEFAULT_SECRETS_ENV = Path.home() / ".config" / "mulbio" / "secrets.env"

    def cohort_raw_dir(script_file: str | Path, override: Path | None = None) -> Path:
        return override.resolve() if override is not None else Path(script_file).resolve().parent / "1_raw"

    def _load_env_file(path: Path) -> dict[str, str]:
        if not path.is_file():
            return {}
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            raise PermissionError(f"Credential file {path} has mode {oct(mode)}; fix with: chmod 600 {path}")
        out: dict[str, str] = {}
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
        return out


GDC_API_DEFAULT = "https://api.gdc.cancer.gov"
TCIA_API_DEFAULT = "https://services.cancerimagingarchive.net/nbia-api/services/v4"
MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))
USER_AGENT = "mulbio-dataset-downloader/0.1 (+https://github.com/mleming/mulbio)"

RETRYABLE_HTTP_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})
TRANSIENT_EXC_TYPES = (
    http.client.RemoteDisconnected,
    http.client.IncompleteRead,
    http.client.HTTPException,
    urllib.error.URLError,
    TimeoutError,
    ConnectionError,
    ssl.SSLError,
)

DEFAULT_GDC_PROJECTS: tuple[str, ...] = ("CPTAC-3", "CPTAC-2")
DEFAULT_TCIA_COLLECTIONS: tuple[str, ...] = (
    "CPTAC-GBM",
    "CPTAC-CCRCC",
    "CPTAC-LUAD",
    "CPTAC-LSCC",
    "CPTAC-PDA",
    "CPTAC-UCEC",
    "CPTAC-HNSCC",
)
DEFAULT_IMAGING_MODALITIES: tuple[str, ...] = ("MR", "CT")


def ensure_local_space(target_dir: Path, required_gb: float, min_free_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb - required_gb < min_free_gb:
        raise SystemExit(
            f"[DISK GUARDRAIL] Downloading ~{required_gb:.1f} GB into {target_dir} ({free_gb:.2f} GB free) "
            f"would drop below the {min_free_gb:.1f} GB safety floor. Pass --min-free-gb to adjust."
        )


def _resolve_gdc_token(token_file: Path | None, secrets_env: Path = DEFAULT_SECRETS_ENV) -> str | None:
    if token_file is not None:
        tf = token_file.expanduser().resolve()
        if not tf.is_file():
            raise FileNotFoundError(f"GDC token file not found: {tf}")
        mode = stat.S_IMODE(tf.stat().st_mode)
        if mode & 0o077:
            raise PermissionError(f"GDC token file {tf} has overly permissive mode {oct(mode)}; run chmod 600 {tf}")
        tok = tf.read_text(encoding="utf-8").strip()
        return tok or None

    secrets = {**_load_env_file(secrets_env), **os.environ}
    tok = (secrets.get("GDC_TOKEN") or secrets.get("NCI_GDC_TOKEN") or "").strip()
    return tok or None


def _md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _base_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    # Explicit User-Agent + Connection: close prevents GDC/TCIA reverse-proxy keep-alive resets
    return {
        "User-Agent": USER_AGENT,
        "Connection": "close",
        **(extra or {}),
    }


def _backoff_sleep(attempt: int, retry_after: str | None = None, base_sec: float = 1.5) -> None:
    if retry_after:
        try:
            wait = min(120.0, max(1.0, float(retry_after)))
            time.sleep(wait)
            return
        except ValueError:
            pass
    delay = min(60.0, base_sec * (2 ** (attempt - 1))) + random.uniform(0.05, 0.65)
    time.sleep(delay)


def _http_get_json(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: float = 90.0,
    max_retries: int = 6,
) -> Any:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "file":
        local_p = Path(urllib.parse.unquote(parsed.path))
        return json.loads(local_p.read_text(encoding="utf-8"))

    req_headers = _base_headers({"Accept": "application/json", **(headers or {})})
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else []
        except urllib.error.HTTPError as err:
            if err.code not in RETRYABLE_HTTP_CODES or attempt == max_retries:
                raise
            ra = err.headers.get("Retry-After") if err.headers else None
            print(
                f"[RETRY {attempt}/{max_retries}] HTTP {err.code} on JSON query; backing off...",
                file=sys.stderr,
            )
            _backoff_sleep(attempt, retry_after=ra)
        except TRANSIENT_EXC_TYPES as err:
            if attempt == max_retries:
                raise
            print(
                f"[RETRY {attempt}/{max_retries}] {type(err).__name__} on JSON query; backing off...",
                file=sys.stderr,
            )
            _backoff_sleep(attempt)
    return []


def _is_cached_valid(
    dest_path: Path,
    *,
    expected_md5: str | None = None,
    verify_checksums: bool = True,
    expect_zip: bool = False,
) -> bool:
    if not dest_path.is_file() or dest_path.stat().st_size == 0:
        return False
    if expect_zip and not zipfile.is_zipfile(dest_path):
        return False
    if verify_checksums and expected_md5:
        return _md5_file(dest_path) == expected_md5.lower()
    return True


def _curl_download_fallback(
    url: str,
    tmp_path: Path,
    *,
    headers: dict[str, str],
    timeout: float,
) -> bool:
    """Fallback to `curl` (HTTP/2 + resilient TLS framing) when `urllib` is reset repeatedly."""
    curl_bin = shutil.which("curl")
    if curl_bin is None or "X-Auth-Token" in headers:
        # Never pass secret tokens on a process command line visible in `ps`
        return False
    cmd = [
        curl_bin,
        "-fsSL",
        "--retry",
        "4",
        "--retry-delay",
        "2",
        "--retry-all-errors",
        "--connect-timeout",
        "20",
        "--max-time",
        str(max(120, int(timeout))),
        "-A",
        USER_AGENT,
        "-o",
        str(tmp_path),
        url,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return proc.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0


def _download_stream(
    url: str,
    dest_path: Path,
    *,
    headers: dict[str, str] | None = None,
    data_bytes: bytes | None = None,
    expected_md5: str | None = None,
    verify_checksums: bool = True,
    expect_zip: bool = False,
    timeout: float = 180.0,
    max_retries: int = 6,
) -> bool:
    """Download `url` atomically to `dest_path` with retries/backoff; returns True if newly fetched."""
    if _is_cached_valid(
        dest_path,
        expected_md5=expected_md5,
        verify_checksums=verify_checksums,
        expect_zip=expect_zip,
    ):
        return False

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.parent / f".tmp_{os.getpid()}_{dest_path.name}"
    parsed = urllib.parse.urlparse(url)

    if parsed.scheme == "file":
        src_p = Path(urllib.parse.unquote(parsed.path))
        if not src_p.is_file():
            raise FileNotFoundError(f"Local mirror missing file: {src_p}")
        shutil.copy2(src_p, tmp_path)
    else:
        req_headers = _base_headers(headers)
        last_err: BaseException | None = None
        succeeded = False

        for attempt in range(1, max_retries + 1):
            tmp_path.unlink(missing_ok=True)
            try:
                req = urllib.request.Request(
                    url,
                    data=data_bytes,
                    headers=req_headers,
                    method="POST" if data_bytes is not None else "GET",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out_fh:
                    shutil.copyfileobj(resp, out_fh, length=4 * 1024 * 1024)

                if tmp_path.stat().st_size == 0:
                    raise http.client.IncompleteRead(b"", 1)
                if expect_zip and not zipfile.is_zipfile(tmp_path):
                    raise RuntimeError(f"Downloaded non-ZIP response for {dest_path.name}")
                succeeded = True
                break
            except urllib.error.HTTPError as err:
                last_err = err
                if err.code not in RETRYABLE_HTTP_CODES or attempt == max_retries:
                    tmp_path.unlink(missing_ok=True)
                    raise
                ra = err.headers.get("Retry-After") if err.headers else None
                print(
                    f"  [RETRY {attempt}/{max_retries}] HTTP {err.code} on {dest_path.name}; backing off...",
                    file=sys.stderr,
                )
                _backoff_sleep(attempt, retry_after=ra)
            except (*TRANSIENT_EXC_TYPES, RuntimeError) as err:
                last_err = err
                if attempt == max_retries:
                    break
                print(
                    f"  [RETRY {attempt}/{max_retries}] {type(err).__name__} on {dest_path.name}; backing off...",
                    file=sys.stderr,
                )
                _backoff_sleep(attempt)

        if not succeeded and data_bytes is None:
            tmp_path.unlink(missing_ok=True)
            if _curl_download_fallback(url, tmp_path, headers=req_headers, timeout=timeout):
                if not expect_zip or zipfile.is_zipfile(tmp_path):
                    succeeded = True

        if not succeeded:
            tmp_path.unlink(missing_ok=True)
            assert last_err is not None
            raise last_err

    if verify_checksums and expected_md5:
        actual = _md5_file(tmp_path)
        if actual != expected_md5.lower():
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"MD5 mismatch on {dest_path.name}: expected {expected_md5.lower()}, got {actual}"
            )

    tmp_path.replace(dest_path)
    return True


# ---------------------------------------------------------------------------
# 1. NCI Genomic Data Commons (Clinical, Somatic MAF / Controlled VCF, Pathology Reports)
# ---------------------------------------------------------------------------
def fetch_gdc_cases(
    gdc_base: str,
    projects: tuple[str, ...],
    max_subjects: int,
) -> list[dict[str, Any]]:
    base = gdc_base.rstrip("/")
    if base.startswith("file://"):
        mirror_root = Path(urllib.parse.urlparse(base).path)
        cases_p = mirror_root / "cases_clinical.json"
        cases = json.loads(cases_p.read_text(encoding="utf-8")) if cases_p.is_file() else []
        if isinstance(cases, dict):
            cases = cases.get("cases", cases.get("data", {}).get("hits", []))
        cases = [c for c in cases if not projects or c.get("project", {}).get("project_id", "CPTAC-3") in projects]
        return cases[:max_subjects] if max_subjects > 0 else cases

    filters = {
        "op": "in",
        "content": {"field": "project.project_id", "value": list(projects)},
    }
    expand = "project,demographic,diagnoses,diagnoses.treatments,follow_ups,exposures"
    fields = (
        "case_id,submitter_id,primary_site,disease_type,project.project_id,"
        "demographic.gender,demographic.race,demographic.ethnicity,demographic.vital_status,"
        "demographic.age_at_index,demographic.days_to_birth,demographic.days_to_death,"
        "diagnoses.age_at_diagnosis,diagnoses.days_to_diagnosis,diagnoses.days_to_last_follow_up,"
        "diagnoses.ajcc_pathologic_stage,diagnoses.tumor_grade,diagnoses.primary_diagnosis,"
        "diagnoses.tissue_or_organ_of_origin,diagnoses.residual_disease,"
        "diagnoses.treatments.treatment_type,diagnoses.treatments.treatment_or_therapy,"
        "follow_ups.days_to_follow_up,follow_ups.ecog_performance_status,"
        "follow_ups.karnofsky_performance_status,follow_ups.progression_or_recurrence,"
        "follow_ups.disease_response,exposures.bmi,exposures.pack_years_smoked"
    )

    hits: list[dict[str, Any]] = []
    from_idx = 0
    page_size = 500
    while True:
        params = urllib.parse.urlencode(
            {
                "filters": json.dumps(filters),
                "expand": expand,
                "fields": fields,
                "format": "JSON",
                "from": str(from_idx),
                "size": str(page_size),
            }
        )
        payload = _http_get_json(f"{base}/cases?{params}")
        batch = payload.get("data", {}).get("hits", [])
        if not batch:
            break
        hits.extend(batch)
        if max_subjects > 0 and len(hits) >= max_subjects:
            hits = hits[:max_subjects]
            break
        total = int(payload.get("data", {}).get("pagination", {}).get("total", len(hits)))
        from_idx += len(batch)
        if from_idx >= total:
            break

    hits.sort(key=lambda c: str(c.get("submitter_id") or c.get("case_id") or ""))
    return hits


def fetch_gdc_files_manifest(
    gdc_base: str,
    projects: tuple[str, ...],
    want_genomics: bool,
    want_notes: bool,
    include_controlled: bool,
) -> list[dict[str, Any]]:
    if not want_genomics and not want_notes:
        return []

    base = gdc_base.rstrip("/")
    if base.startswith("file://"):
        mirror_root = Path(urllib.parse.urlparse(base).path)
        man_p = mirror_root / "files_manifest.json"
        if not man_p.is_file():
            return []
        raw_items = json.loads(man_p.read_text(encoding="utf-8"))
        if isinstance(raw_items, dict):
            raw_items = raw_items.get("files", raw_items.get("data", {}).get("hits", []))
        out: list[dict[str, Any]] = []
        for item in raw_items:
            acc = str(item.get("access", "open")).lower()
            if acc == "controlled" and not include_controlled:
                continue
            fmt = str(item.get("data_format", "")).upper()
            dtype = str(item.get("data_type", "")).lower()
            if fmt in ("MAF", "VCF") and not want_genomics:
                continue
            if (
                ("pathology" in dtype or "clinical" in dtype or fmt in ("PDF", "TXT"))
                and fmt not in ("MAF", "VCF")
                and not want_notes
            ):
                continue
            out.append(item)
        return out

    clauses: list[dict[str, Any]] = [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": list(projects)}},
    ]
    access_levels = ["open", "controlled"] if include_controlled else ["open"]
    clauses.append({"op": "in", "content": {"field": "access", "value": access_levels}})

    type_or: list[dict[str, Any]] = []
    if want_genomics:
        if include_controlled:
            type_or.append(
                {
                    "op": "and",
                    "content": [
                        {"op": "=", "content": {"field": "data_category", "value": "Simple Nucleotide Variation"}},
                        {"op": "in", "content": {"field": "data_format", "value": ["MAF", "VCF"]}},
                    ],
                }
            )
        else:
            # Restrict open MAFs to curated `Masked Somatic Mutation` so duplicate workflow intermediates aren't pulled
            type_or.append(
                {
                    "op": "and",
                    "content": [
                        {"op": "=", "content": {"field": "data_category", "value": "Simple Nucleotide Variation"}},
                        {"op": "=", "content": {"field": "data_type", "value": "Masked Somatic Mutation"}},
                        {"op": "=", "content": {"field": "data_format", "value": "MAF"}},
                    ],
                }
            )
    if want_notes:
        type_or.append(
            {
                "op": "and",
                "content": [
                    {"op": "=", "content": {"field": "data_category", "value": "Clinical"}},
                    {
                        "op": "in",
                        "content": {
                            "field": "data_type",
                            "value": ["Pathology Report", "Clinical Supplement"],
                        },
                    },
                ],
            }
        )
    clauses.append({"op": "or", "content": type_or})

    filters = {"op": "and", "content": clauses}
    fields = (
        "file_id,file_name,file_size,md5sum,access,data_category,data_type,data_format,"
        "cases.submitter_id,cases.project.project_id"
    )
    hits: list[dict[str, Any]] = []
    from_idx = 0
    page_size = 500
    while True:
        params = urllib.parse.urlencode(
            {
                "filters": json.dumps(filters),
                "fields": fields,
                "format": "JSON",
                "from": str(from_idx),
                "size": str(page_size),
            }
        )
        payload = _http_get_json(f"{base}/files?{params}")
        batch = payload.get("data", {}).get("hits", [])
        if not batch:
            break
        hits.extend(batch)
        total = int(payload.get("data", {}).get("pagination", {}).get("total", len(hits)))
        from_idx += len(batch)
        if from_idx >= total:
            break
    return hits


def _gdc_dest_path(gdc_dir: Path, gf: dict[str, Any]) -> Path:
    fid = str(gf["file_id"])
    fname = Path(str(gf["file_name"])).name
    fmt = str(gf.get("data_format", "")).upper()
    f_cases = [c for c in (gf.get("cases") or []) if isinstance(c, dict) and c.get("submitter_id")]
    primary_sid = str(f_cases[0]["submitter_id"]) if len(f_cases) == 1 else "_cohort"
    if fmt == "MAF":
        return gdc_dir / "maf" / f"{fid}_{fname}"
    if fmt == "VCF":
        return gdc_dir / "vcf" / primary_sid / f"{fid}_{fname}"
    return gdc_dir / "pathology_reports" / primary_sid / f"{fid}_{fname}"


def _download_gdc_batch_tar(
    gdc_base: str,
    batch_items: list[tuple[dict[str, Any], Path]],
    *,
    headers: dict[str, str],
    verify_checksums: bool,
    scratch_dir: Path,
) -> int:
    """Fetch multiple GDC files in a single `POST /data` tar(.gz) stream to avoid per-file disconnects."""
    ids = [str(gf["file_id"]) for gf, _ in batch_items]
    by_fid: dict[str, tuple[dict[str, Any], Path]] = {str(gf["file_id"]): (gf, dst) for gf, dst in batch_items}
    body = json.dumps({"ids": ids}).encode("utf-8")
    post_headers = {"Content-Type": "application/json", **headers}

    scratch_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = scratch_dir / f".tmp_gdc_bundle_{os.getpid()}_{ids[0][:8]}.tar"

    try:
        _download_stream(
            f"{gdc_base}/data",
            bundle_path,
            headers=post_headers,
            data_bytes=body,
            verify_checksums=False,
            timeout=300.0,
            max_retries=4,
        )
        extracted = 0
        with tarfile.open(bundle_path, mode="r:*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                parts = [p for p in Path(member.name).parts if p not in ("", ".", "..")]
                if not parts:
                    continue
                # GDC bundle layout is `<file_id>/<file_name>`
                fid = parts[0] if parts[0] in by_fid else None
                if fid is None:
                    continue
                gf, dst = by_fid[fid]
                exp_md5 = str(gf.get("md5sum") or "") or None
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp_member = dst.parent / f".tmp_tar_{os.getpid()}_{dst.name}"
                src_stream = tf.extractfile(member)
                if src_stream is None:
                    continue
                with src_stream, open(tmp_member, "wb") as out_fh:
                    shutil.copyfileobj(src_stream, out_fh, length=4 * 1024 * 1024)
                if verify_checksums and exp_md5:
                    actual = _md5_file(tmp_member)
                    if actual != exp_md5.lower():
                        tmp_member.unlink(missing_ok=True)
                        raise RuntimeError(
                            f"MD5 mismatch in GDC bundle for {dst.name}: expected {exp_md5}, got {actual}"
                        )
                tmp_member.replace(dst)
                extracted += 1
        return extracted
    finally:
        bundle_path.unlink(missing_ok=True)


def download_gdc_files(
    *,
    gdc_base: str,
    gdc_dir: Path,
    gdc_files: list[dict[str, Any]],
    headers: dict[str, str],
    verify_checksums: bool,
    batch_size: int = 40,
    max_batch_mb: float = 250.0,
) -> int:
    """Download GDC files using batched `POST /data` archives for small/medium files + retried `GET` fallback."""
    pending: list[tuple[dict[str, Any], Path]] = []
    cached = 0
    for gf in gdc_files:
        dst = _gdc_dest_path(gdc_dir, gf)
        exp_md5 = str(gf.get("md5sum") or "") or None
        if _is_cached_valid(dst, expected_md5=exp_md5, verify_checksums=verify_checksums):
            cached += 1
        else:
            pending.append((gf, dst))

    if not pending:
        if cached:
            print(f"[1_download:cptac] All {cached:,} GDC file(s) already cached & verified.")
        return 0

    print(
        f"[1_download:cptac] Fetching {len(pending):,} GDC file(s) "
        f"({cached:,} already cached, batch_size={batch_size})..."
    )

    is_file_mirror = gdc_base.startswith("file://")
    max_batch_bytes = int(max_batch_mb * (1024**2))
    fetched = 0

    if not is_file_mirror and batch_size > 1:
        small_batches: list[list[tuple[dict[str, Any], Path]]] = []
        cur_batch: list[tuple[dict[str, Any], Path]] = []
        cur_bytes = 0
        large_singles: list[tuple[dict[str, Any], Path]] = []

        for gf, dst in pending:
            fsize = int(gf.get("file_size") or 0)
            if fsize >= max_batch_bytes:
                large_singles.append((gf, dst))
                continue
            if cur_batch and (len(cur_batch) >= batch_size or cur_bytes + fsize > max_batch_bytes):
                small_batches.append(cur_batch)
                cur_batch = []
                cur_bytes = 0
            cur_batch.append((gf, dst))
            cur_bytes += fsize
        if cur_batch:
            small_batches.append(cur_batch)

        scratch_dir = gdc_dir / ".tmp_bundles"
        try:
            for b_idx, batch in enumerate(small_batches, start=1):
                if len(batch) == 1:
                    large_singles.extend(batch)
                    continue
                try:
                    got = _download_gdc_batch_tar(
                        gdc_base,
                        batch,
                        headers=headers,
                        verify_checksums=verify_checksums,
                        scratch_dir=scratch_dir,
                    )
                    fetched += got
                    # Queue any stragglers that weren't inside the tar response for individual GET
                    for gf, dst in batch:
                        exp_md5 = str(gf.get("md5sum") or "") or None
                        if not _is_cached_valid(dst, expected_md5=exp_md5, verify_checksums=verify_checksums):
                            large_singles.append((gf, dst))
                    print(
                        f"  [GDC batch {b_idx}/{len(small_batches)}] +{got} file(s) "
                        f"({fetched:,}/{len(pending):,} complete)"
                    )
                except Exception as err:
                    print(
                        f"  [WARN:GDC] Batch {b_idx}/{len(small_batches)} failed ({type(err).__name__}: {err}); "
                        "falling back to per-file retried GET.",
                        file=sys.stderr,
                    )
                    large_singles.extend(batch)
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)

        remaining = large_singles
    else:
        remaining = pending

    for idx, (gf, dst) in enumerate(remaining, start=1):
        fid = str(gf["file_id"])
        fname = Path(str(gf["file_name"])).name
        exp_md5 = str(gf.get("md5sum") or "") or None
        data_url = (
            f"{gdc_base}/data/{fid}_{fname}"
            if (is_file_mirror and not Path(urllib.parse.urlparse(f"{gdc_base}/data/{fid}").path).is_file())
            else f"{gdc_base}/data/{fid}"
        )
        if _download_stream(
            data_url,
            dst,
            headers=headers,
            expected_md5=exp_md5,
            verify_checksums=verify_checksums,
        ):
            fetched += 1
        if idx % 25 == 0 or idx == len(remaining):
            print(f"  [GDC single {idx}/{len(remaining)}] {fetched:,}/{len(pending):,} GDC file(s) fetched")

    return fetched


# ---------------------------------------------------------------------------
# 2. TCIA NBIA v4 Radiology Discovery & Series ZIP Download
# ---------------------------------------------------------------------------
def fetch_tcia_series_plan(
    tcia_base: str,
    collections: tuple[str, ...],
    imaging_modalities: set[str],
    allowed_sids: set[str] | None,
    max_subjects: int,
    max_series_per_subject: int,
) -> list[dict[str, Any]]:
    base = tcia_base.rstrip("/")
    if base.startswith("file://"):
        mirror_root = Path(urllib.parse.urlparse(base).path)
        cat_p = mirror_root / "series_catalog.json"
        if not cat_p.is_file():
            return []
        all_series = json.loads(cat_p.read_text(encoding="utf-8"))
        filtered: list[dict[str, Any]] = []
        per_subj_cnt: dict[str, int] = {}
        seen_sids: list[str] = []
        for s in all_series:
            coll = str(s.get("Collection", ""))
            mod = str(s.get("Modality", "")).upper()
            pid = str(s.get("PatientID", "")).strip()
            if collections and coll not in collections:
                continue
            if imaging_modalities and mod not in imaging_modalities:
                continue
            if allowed_sids is not None and pid not in allowed_sids:
                continue
            if pid not in per_subj_cnt:
                if max_subjects > 0 and len(seen_sids) >= max_subjects:
                    continue
                seen_sids.append(pid)
                per_subj_cnt[pid] = 0
            if max_series_per_subject > 0 and per_subj_cnt[pid] >= max_series_per_subject:
                continue
            per_subj_cnt[pid] += 1
            filtered.append(s)
        return filtered

    planned: list[dict[str, Any]] = []
    per_subj_cnt = {}
    seen_sids = []

    for coll in collections:
        q_coll = urllib.parse.urlencode({"Collection": coll, "format": "json"})
        try:
            series_rows = _http_get_json(f"{base}/getSeries?{q_coll}")
        except urllib.error.HTTPError as err:
            print(f"[WARN:TCIA] Skipping {coll} (HTTP {err.code}).", file=sys.stderr)
            continue
        if not isinstance(series_rows, list):
            continue

        series_rows.sort(
            key=lambda r: (
                str(r.get("PatientID", "")),
                str(r.get("StudyDate", "")),
                str(r.get("SeriesInstanceUID", "")),
            )
        )
        for s in series_rows:
            mod = str(s.get("Modality", "")).upper()
            pid = str(s.get("PatientID", "")).strip()
            uid = str(s.get("SeriesInstanceUID", "")).strip()
            if not pid or not uid:
                continue
            if imaging_modalities and mod not in imaging_modalities:
                continue
            if allowed_sids is not None and pid not in allowed_sids:
                continue
            if pid not in per_subj_cnt:
                if max_subjects > 0 and len(seen_sids) >= max_subjects:
                    continue
                seen_sids.append(pid)
                per_subj_cnt[pid] = 0
            if max_series_per_subject > 0 and per_subj_cnt[pid] >= max_series_per_subject:
                continue
            per_subj_cnt[pid] += 1
            s_copy = dict(s)
            s_copy.setdefault("Collection", coll)
            planned.append(s_copy)

    return planned


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Download CPTAC (GDC clinical/MAF/VCF/pathology + TCIA 3D DICOM radiology) into datasets/cptac/1_raw."
    )
    p.add_argument("--dest", type=Path, default=None, help="Override datasets/cptac/1_raw.")
    p.add_argument("--gdc-api-base", type=str, default=GDC_API_DEFAULT)
    p.add_argument("--tcia-api-base", type=str, default=TCIA_API_DEFAULT)
    p.add_argument(
        "--projects",
        nargs="+",
        default=list(DEFAULT_GDC_PROJECTS),
        help="GDC project IDs (default: CPTAC-3 CPTAC-2).",
    )
    p.add_argument(
        "--tcia-collections",
        nargs="+",
        default=list(DEFAULT_TCIA_COLLECTIONS),
        help="TCIA radiology collections to pull.",
    )
    p.add_argument(
        "--modalities",
        nargs="+",
        choices=("clinical", "genomics", "notes", "imaging"),
        default=["clinical", "genomics", "notes", "imaging"],
        help="Subset of CPTAC upstream modalities to fetch.",
    )
    p.add_argument(
        "--imaging-modalities",
        nargs="+",
        default=list(DEFAULT_IMAGING_MODALITIES),
        help="DICOM Modality filter on TCIA (default: MR CT).",
    )
    p.add_argument("--subjects", nargs="+", default=None, help="Optional CPTAC submitter_ids (e.g. C3L-00016).")
    p.add_argument("--max-subjects", type=int, default=0, help="Cap number of subjects (0 = ALL).")
    p.add_argument("--max-series-per-subject", type=int, default=4, help="Max TCIA DICOM series per subject (0 = ALL).")
    p.add_argument(
        "--gdc-batch-size",
        type=int,
        default=40,
        help="Files per GDC POST /data tar bundle (1 = disable batching, default: 40).",
    )
    p.add_argument("--require-gdc-overlap", action="store_true", help="Only pull TCIA scans for subjects present in GDC.")
    p.add_argument("--include-controlled", action="store_true", help="Also pull controlled GDC VCFs (requires GDC token).")
    p.add_argument("--gdc-token-file", type=Path, default=None, help="Path to chmod-600 NCI GDC token file.")
    p.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    p.add_argument("--no-verify", action="store_true", help="Skip GDC MD5 checksum verification.")
    p.add_argument("--dry-run", action="store_true", help="Query APIs and print download plan without writing raw archives.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_dir = cohort_raw_dir(__file__, args.dest)
    req_mods = set(args.modalities)
    projects = tuple(str(x).strip() for x in args.projects if str(x).strip())
    collections = tuple(str(x).strip() for x in args.tcia_collections if str(x).strip())
    im_mods = {str(m).strip().upper() for m in args.imaging_modalities if str(m).strip()}
    explicit_sids = {str(s).strip() for s in args.subjects if str(s).strip()} if args.subjects else None

    gdc_token = _resolve_gdc_token(args.gdc_token_file)
    if args.include_controlled and not gdc_token and not args.gdc_api_base.startswith("file://"):
        sys.exit(
            "Error: --include-controlled requires an NCI GDC token. Set GDC_TOKEN in "
            f"{DEFAULT_SECRETS_ENV} (chmod 600) or pass --gdc-token-file."
        )
    gdc_headers = {"X-Auth-Token": gdc_token} if gdc_token else {}

    # 1. Discover GDC clinical cases
    cases: list[dict[str, Any]] = []
    if req_mods & {"clinical", "genomics", "notes"} or args.require_gdc_overlap:
        cases = fetch_gdc_cases(args.gdc_api_base, projects=projects, max_subjects=args.max_subjects)
        if explicit_sids is not None:
            cases = [c for c in cases if str(c.get("submitter_id", "")) in explicit_sids]

    gdc_sids = {str(c.get("submitter_id", "")).strip() for c in cases if c.get("submitter_id")}
    allowed_sids = explicit_sids
    if args.require_gdc_overlap and gdc_sids:
        allowed_sids = (allowed_sids & gdc_sids) if allowed_sids is not None else gdc_sids
    elif args.max_subjects > 0 and gdc_sids and allowed_sids is None:
        allowed_sids = gdc_sids

    # 2. Discover GDC genomic (MAF/VCF) and pathology report files
    gdc_files = fetch_gdc_files_manifest(
        args.gdc_api_base,
        projects=projects,
        want_genomics=("genomics" in req_mods),
        want_notes=("notes" in req_mods),
        include_controlled=args.include_controlled,
    )
    if allowed_sids is not None:
        filtered_files: list[dict[str, Any]] = []
        for gf in gdc_files:
            f_cases = gf.get("cases") or []
            f_sids = {
                str(c.get("submitter_id", "")).strip()
                for c in f_cases
                if isinstance(c, dict) and c.get("submitter_id")
            }
            is_multi_case_maf = str(gf.get("data_format", "")).upper() == "MAF" and len(f_sids) != 1
            if not f_sids or (f_sids & allowed_sids) or is_multi_case_maf:
                filtered_files.append(gf)
        gdc_files = filtered_files

    # 3. Discover TCIA 3D radiology series
    tcia_series: list[dict[str, Any]] = []
    if "imaging" in req_mods:
        tcia_series = fetch_tcia_series_plan(
            args.tcia_api_base,
            collections=collections,
            imaging_modalities=im_mods,
            allowed_sids=allowed_sids,
            max_subjects=args.max_subjects,
            max_series_per_subject=args.max_series_per_subject,
        )

    gdc_bytes = sum(int(f.get("file_size") or 0) for f in gdc_files)
    tcia_bytes = sum(int(s.get("FileSize") or 50 * (1024**2)) for s in tcia_series)
    est_gb = (gdc_bytes + tcia_bytes) / (1024**3)

    if args.dry_run:
        print(
            f"[DRY-RUN:cptac] Plan -> {raw_dir} (~{est_gb:.2f} GB estimated):\n"
            f"  - GDC cases        : {len(cases):,} across {projects}\n"
            f"  - GDC files        : {len(gdc_files):,} (controlled={args.include_controlled})\n"
            f"  - TCIA 3D series   : {len(tcia_series):,} across {collections} (modalities={sorted(im_mods)})"
        )
        return 0

    print(
        f"[1_download:cptac] Discovered {len(cases):,} GDC cases, {len(gdc_files):,} GDC files, "
        f"and {len(tcia_series):,} TCIA 3D series (~{est_gb:.2f} GB estimated)."
    )
    ensure_local_space(raw_dir, required_gb=est_gb, min_free_gb=args.min_free_gb)
    gdc_dir = raw_dir / "gdc"
    tcia_dir = raw_dir / "tcia"
    gdc_dir.mkdir(parents=True, exist_ok=True)
    tcia_dir.mkdir(parents=True, exist_ok=True)

    if "clinical" in req_mods and cases:
        cases_out = gdc_dir / "cases_clinical.json"
        tmp_c = gdc_dir / ".tmp_cases_clinical.json"
        tmp_c.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
        tmp_c.replace(cases_out)
        print(f"[1_download:cptac] Saved {len(cases):,} GDC clinical/follow-up case records -> {cases_out}")

    if gdc_files:
        tmp_fm = gdc_dir / ".tmp_files_manifest.json"
        tmp_fm.write_text(json.dumps(gdc_files, indent=2) + "\n", encoding="utf-8")
        tmp_fm.replace(gdc_dir / "files_manifest.json")

    gdc_base = args.gdc_api_base.rstrip("/")
    dl_gdc = download_gdc_files(
        gdc_base=gdc_base,
        gdc_dir=gdc_dir,
        gdc_files=gdc_files,
        headers=gdc_headers,
        verify_checksums=not args.no_verify,
        batch_size=max(1, int(args.gdc_batch_size)),
    )

    dl_tcia = 0
    tcia_base = args.tcia_api_base.rstrip("/")
    is_tcia_file_mirror = tcia_base.startswith("file://")
    if tcia_series:
        # Write full series catalog up front so partial/resumed runs always have series metadata on disk
        meta_tmp = tcia_dir / ".tmp_series_metadata.jsonl"
        with open(meta_tmp, "w", encoding="utf-8") as mfh:
            for s in tcia_series:
                coll = str(s.get("Collection", "CPTAC"))
                pid = str(s["PatientID"]).strip()
                uid = str(s["SeriesInstanceUID"]).strip()
                dst_zip = tcia_dir / coll / pid / f"{uid}.zip"
                s_rec = {**s, "rel_zip_path": dst_zip.relative_to(raw_dir).as_posix()}
                mfh.write(json.dumps(s_rec) + "\n")
        meta_tmp.replace(tcia_dir / "series_metadata.jsonl")

        tcia_failed = 0
        for idx, s in enumerate(tcia_series, start=1):
            coll = str(s.get("Collection", "CPTAC"))
            pid = str(s["PatientID"]).strip()
            uid = str(s["SeriesInstanceUID"]).strip()
            dst_zip = tcia_dir / coll / pid / f"{uid}.zip"
            img_url = (
                f"{tcia_base}/series/{uid}.zip"
                if is_tcia_file_mirror
                else f"{tcia_base}/getImage?{urllib.parse.urlencode({'SeriesInstanceUID': uid})}"
            )
            try:
                if _download_stream(
                    img_url,
                    dst_zip,
                    verify_checksums=False,
                    expect_zip=not is_tcia_file_mirror,
                    timeout=300.0,
                ):
                    dl_tcia += 1
            except Exception as err:
                tcia_failed += 1
                print(
                    f"  [WARN:TCIA] Skipping series {uid} ({coll}/{pid}) after retries: {err}",
                    file=sys.stderr,
                )
            if idx % 20 == 0 or idx == len(tcia_series):
                print(
                    f"  [TCIA {idx}/{len(tcia_series)}] +{dl_tcia:,} newly downloaded "
                    f"(failed={tcia_failed})"
                )

    print(
        f"[DONE:cptac] Raw files ready in {raw_dir} | "
        f"cases={len(cases):,} | gdc_files_fetched={dl_gdc:,}/{len(gdc_files):,} | "
        f"tcia_series_fetched={dl_tcia:,}/{len(tcia_series):,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
