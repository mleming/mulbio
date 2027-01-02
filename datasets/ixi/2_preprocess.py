#!/usr/bin/env python3
"""
datasets/ixi/2_preprocess.py

Step 2 (`1_raw` -> `2_preprocessed`) for IXI multi-contrast brain MRI:
  - Streams `.nii.gz` / `.nii` scans directly from `datasets/ixi/1_raw/IXI-*.tar`
    archives (or reads extracted files in `1_raw/`) without duplicating raw bytes.
  - Parses `IXI.xls` (via `xlrd`, `openpyxl`, `.csv`/`.tsv`, or a built-in zero-dep
    OLE2/BIFF8 `.xls` reader) to attach `age_years`, `sex`, `height_cm`, `weight_kg`,
    and study acquisition dates (`STUDY_DATE`).
  - Extracts scanner site covariates from IXI filenames (`Guys` = Philips 1.5T,
    `HH` = Philips 3.0T, `IOP` = GE 1.5T) for `site_probe` and Stage-2 MUCRAN.
  - Reorients volumes to canonical RAS+ 3D NIfTI-1 (`.nii.gz`) under:
        datasets/ixi/2_preprocessed/<IXI###>/im/brain/<YYYY-MM-DD>_d+00000_<Site>_<ScanID>_<Contrast>.nii.gz
        datasets/ixi/2_preprocessed/<IXI###>/subject_timeline.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import struct
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mulbio.data.imaging import normalize_body_part  # noqa: E402
from mulbio.data.utils import write_subject_timeline  # noqa: E402
from mulbio.inputs import require_nibabel  # noqa: E402

COHORT_DIR = Path(__file__).resolve().parent
RAW_DIR = COHORT_DIR / "1_raw"
PREPROC_DIR = COHORT_DIR / "2_preprocessed"

DATASET_NAME = "ixi"
DEFAULT_ANCHOR_ISO = "2005-06-01"
MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "20.0"))

IXI_FILENAME_RE = re.compile(
    r"^(?P<ixi_num>IXI\d+)-(?P<site>[A-Za-z0-9]+)-(?P<scan_id>[A-Za-z0-9]+)-(?P<seq>[A-Za-z0-9_-]+?)\.(?:nii\.gz|nii)$",
    re.IGNORECASE,
)

SITE_SCANNER_SPECS: dict[str, dict[str, Any]] = {
    "GUYS": {
        "site_id": "Guys",
        "hospital_name": "Guy's Hospital London",
        "scanner_manufacturer": "Philips",
        "scanner_model": "Gyroscan Intera",
        "field_strength": 1.5,
    },
    "HH": {
        "site_id": "HH",
        "hospital_name": "Hammersmith Hospital London",
        "scanner_manufacturer": "Philips",
        "scanner_model": "Intera",
        "field_strength": 3.0,
    },
    "IOP": {
        "site_id": "IOP",
        "hospital_name": "Institute of Psychiatry London",
        "scanner_manufacturer": "GE",
        "scanner_model": "Signa",
        "field_strength": 1.5,
    },
}


@dataclass(frozen=True)
class RawVolumeSource:
    subject_id: str
    site_code: str
    scan_id: str
    modality_subtype: str
    series_tag: str
    source_kind: str  # "file" or "tar"
    outer_path: Path
    member_name: str = ""

    @property
    def source_rel_label(self) -> str:
        if self.source_kind == "tar":
            return f"{self.outer_path.name}:{self.member_name}"
        return self.outer_path.name


def ensure_local_space(target_dir: Path, min_free_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"[DISK GUARDRAIL] {free_gb:.2f} GB free in {target_dir} < {min_free_gb:.1f} GB required."
        )


def normalize_ixi_subject_id(raw_id: Any) -> str:
    s = str(raw_id or "").strip().upper()
    if s.endswith(".0"):
        s = s[:-2]
    m = re.match(r"^(?:IXI[_-]?)?(\d+)$", s)
    if not m:
        return ""
    return f"IXI{int(m.group(1)):03d}"


def normalize_sequence_subtype(raw_seq: str) -> str:
    up = raw_seq.strip().upper()
    if up in ("T1", "T1W"):
        return "T1w"
    if up in ("T2", "T2W"):
        return "T2w"
    if up == "PD":
        return "PD"
    if up == "MRA":
        return "MRA"
    if up.startswith("DTI"):
        return up.replace("-", "_")
    return re.sub(r"[^A-Za-z0-9_]+", "_", raw_seq).strip("_") or "T1w"


def _excel_serial_to_iso(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, (datetime, date)):
        return val.strftime("%Y-%m-%d")
    s = str(val).strip()
    if not s or s.upper() in {"NA", "NAN", "NONE", "NULL"}:
        return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s[:10], fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    try:
        serial = float(s)
        if 10_000 <= serial <= 60_000:
            d = date(1899, 12, 30) + timedelta(days=int(round(serial)))
            if 1990 <= d.year <= 2030:
                return d.isoformat()
    except ValueError:
        pass
    return None


def _decode_rk_number(rk: int) -> float:
    is_mul100 = bool(rk & 0x01)
    is_int = bool(rk & 0x02)
    if is_int:
        signed = rk >> 2
        if signed & 0x20000000:
            signed -= 0x40000000
        val = float(signed)
    else:
        raw_u64 = (rk & 0xFFFFFFFC) << 32
        (val,) = struct.unpack("<d", struct.pack("<Q", raw_u64))
    return (val / 100.0) if is_mul100 else val


def _read_biff8_xls_rows_pure(xls_path: Path) -> list[dict[str, Any]]:
    """Zero-dependency OLE2 + BIFF8 first-worksheet reader for `IXI.xls`."""
    blob = xls_path.read_bytes()
    if blob[:8] != b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise ValueError(f"{xls_path} is not an OLE2 compound `.xls` file.")

    sec_shift = struct.unpack_from("<H", blob, 30)[0]
    sec_size = 1 << sec_shift
    num_fat_secs = struct.unpack_from("<I", blob, 44)[0]
    dir_start = struct.unpack_from("<I", blob, 48)[0]
    mini_cutoff = struct.unpack_from("<I", blob, 56)[0]
    minifat_start = struct.unpack_from("<I", blob, 60)[0]
    difat_start = struct.unpack_from("<I", blob, 68)[0]
    num_difat = struct.unpack_from("<I", blob, 72)[0]

    def _sec_bytes(sid: int) -> bytes:
        off = 512 + sid * sec_size
        return blob[off : off + sec_size]

    difat = [s for s in struct.unpack_from("<109I", blob, 76) if s < 0xFFFFFFFC]
    cur_dif = difat_start
    for _ in range(num_difat):
        if cur_dif >= 0xFFFFFFFC:
            break
        raw_s = _sec_bytes(cur_dif)
        entries = struct.unpack(f"<{sec_size // 4}I", raw_s)
        difat.extend(s for s in entries[:-1] if s < 0xFFFFFFFC)
        cur_dif = entries[-1]

    fat: list[int] = []
    for f_sid in difat[:num_fat_secs]:
        raw_s = _sec_bytes(f_sid)
        fat.extend(struct.unpack(f"<{sec_size // 4}I", raw_s))

    def _read_chain(start_sid: int, total_size: int | None = None) -> bytes:
        parts: list[bytes] = []
        sid = start_sid
        seen: set[int] = set()
        while sid < 0xFFFFFFFC and sid not in seen and sid < len(fat):
            seen.add(sid)
            parts.append(_sec_bytes(sid))
            sid = fat[sid]
        joined = b"".join(parts)
        return joined[:total_size] if total_size is not None else joined

    dir_bytes = _read_chain(dir_start)
    wb_stream: bytes | None = None
    root_start = 0xFFFFFFFF
    root_size = 0

    entries_list: list[tuple[str, int, int, int]] = []
    for off in range(0, len(dir_bytes), 128):
        ent = dir_bytes[off : off + 128]
        if len(ent) < 128:
            break
        nlen = struct.unpack_from("<H", ent, 64)[0]
        obj_type = ent[66]
        if nlen <= 2 or obj_type == 0:
            continue
        name = ent[: max(0, nlen - 2)].decode("utf-16le", errors="ignore")
        start_s = struct.unpack_from("<I", ent, 116)[0]
        sz = struct.unpack_from("<I", ent, 120)[0]
        if obj_type == 5:
            root_start, root_size = start_s, sz
        entries_list.append((name, obj_type, start_s, sz))

    for name, obj_type, start_s, sz in entries_list:
        if obj_type == 2 and name.lower() in ("workbook", "book"):
            if (
                sz < mini_cutoff
                and root_start < 0xFFFFFFFC
                and minifat_start < 0xFFFFFFFC
            ):
                mini_stream = _read_chain(root_start, root_size)
                mfat_bytes = _read_chain(minifat_start)
                mfat = struct.unpack(f"<{len(mfat_bytes) // 4}I", mfat_bytes)
                m_parts: list[bytes] = []
                msid = start_s
                seen_m: set[int] = set()
                while msid < 0xFFFFFFFC and msid not in seen_m and msid < len(mfat):
                    seen_m.add(msid)
                    m_parts.append(mini_stream[msid * 64 : (msid + 1) * 64])
                    msid = mfat[msid]
                wb_stream = b"".join(m_parts)[:sz]
            else:
                wb_stream = _read_chain(start_s, sz)
            break

    if wb_stream is None:
        raise ValueError(f"No Workbook stream found inside {xls_path}")

    sst: list[str] = []
    cells: dict[tuple[int, int], Any] = {}
    in_first_sheet = False
    bof_depth = 0
    seen_first_worksheet = False

    pos = 0
    records: list[tuple[int, bytes]] = []
    while pos + 4 <= len(wb_stream):
        rec_id, rec_len = struct.unpack_from("<HH", wb_stream, pos)
        pos += 4
        records.append((rec_id, wb_stream[pos : pos + rec_len]))
        pos += rec_len

    idx_r = 0
    while idx_r < len(records):
        rid, rdata = records[idx_r]
        if rid == 0x00FC and len(rdata) >= 8:
            unique_strings = struct.unpack_from("<I", rdata, 4)[0]
            frags = [rdata]
            j = idx_r + 1
            while j < len(records) and records[j][0] == 0x003C:
                frags.append(records[j][1])
                j += 1

            f_idx = 0
            f_pos = 8

            # `frags` is rebound every iteration; bound as a default so the closure
            # cannot read a later iteration's value if this call ever moves.
            def _ensure(need: int, frags: list[bytes] = frags) -> bool:
                nonlocal f_idx, f_pos
                while f_idx < len(frags) and f_pos + need > len(frags[f_idx]):
                    if f_pos < len(frags[f_idx]):
                        return False
                    f_idx += 1
                    f_pos = 0
                return f_idx < len(frags)

            for _ in range(unique_strings):
                if not _ensure(3):
                    break
                buf = frags[f_idx]
                cch = struct.unpack_from("<H", buf, f_pos)[0]
                flags = buf[f_pos + 2]
                f_pos += 3
                is_16 = bool(flags & 0x01)
                has_ext = bool(flags & 0x04)
                has_rich = bool(flags & 0x08)
                rt_runs = (
                    struct.unpack_from("<H", frags[f_idx], f_pos)[0] if has_rich else 0
                )
                if has_rich:
                    f_pos += 2
                ext_sz = (
                    struct.unpack_from("<I", frags[f_idx], f_pos)[0] if has_ext else 0
                )
                if has_ext:
                    f_pos += 4

                chars: list[str] = []
                rem = cch
                while rem > 0 and f_idx < len(frags):
                    cur_b = frags[f_idx]
                    if f_pos >= len(cur_b):
                        f_idx += 1
                        if f_idx >= len(frags):
                            break
                        is_16 = bool(frags[f_idx][0] & 0x01)
                        f_pos = 1
                        cur_b = frags[f_idx]
                    step = 2 if is_16 else 1
                    take = min(rem, (len(cur_b) - f_pos) // step)
                    raw_slice = cur_b[f_pos : f_pos + take * step]
                    chars.append(
                        raw_slice.decode(
                            "utf-16le" if is_16 else "latin1", errors="replace"
                        )
                    )
                    f_pos += take * step
                    rem -= take
                sst.append("".join(chars))

                skip = rt_runs * 4 + ext_sz
                while skip > 0 and f_idx < len(frags):
                    avail = len(frags[f_idx]) - f_pos
                    if skip <= avail:
                        f_pos += skip
                        skip = 0
                    else:
                        skip -= avail
                        f_idx += 1
                        f_pos = 0
            idx_r = j
            continue
        idx_r += 1

    for rid, rdata in records:
        if rid == 0x0809 and len(rdata) >= 4:
            substream_type = struct.unpack_from("<H", rdata, 2)[0]
            if substream_type == 0x0010 and not seen_first_worksheet:
                in_first_sheet = True
                seen_first_worksheet = True
                bof_depth = 1
            elif in_first_sheet:
                bof_depth += 1
            continue
        if rid == 0x000A:
            if in_first_sheet:
                bof_depth -= 1
                if bof_depth <= 0:
                    break
            continue
        if not in_first_sheet or bof_depth != 1:
            continue

        if rid == 0x00FD and len(rdata) >= 10:
            r, c, _, sst_i = struct.unpack_from("<HHHI", rdata, 0)
            if sst_i < len(sst):
                cells[(r, c)] = sst[sst_i]
        elif rid == 0x0204 and len(rdata) >= 8:
            r, c, _, slen = struct.unpack_from("<HHHH", rdata, 0)
            cells[(r, c)] = rdata[8 : 8 + slen].decode("latin1", errors="replace")
        elif rid == 0x0203 and len(rdata) >= 14:
            r, c, _, val = struct.unpack_from("<HHHd", rdata, 0)
            cells[(r, c)] = val
        elif rid == 0x027E and len(rdata) >= 10:
            r, c, _, rk = struct.unpack_from("<HHHi", rdata, 0)
            cells[(r, c)] = _decode_rk_number(rk)
        elif rid == 0x00BD and len(rdata) >= 6:
            r, c_first = struct.unpack_from("<HH", rdata, 0)
            c_last = struct.unpack_from("<H", rdata, len(rdata) - 2)[0]
            off_m = 4
            for col in range(c_first, c_last + 1):
                if off_m + 6 <= len(rdata) - 2:
                    _, rk = struct.unpack_from("<Hi", rdata, off_m)
                    cells[(r, col)] = _decode_rk_number(rk)
                    off_m += 6

    if not cells:
        return []
    max_r = max(r for r, _ in cells)
    max_c = max(c for _, c in cells)
    headers = [str(cells.get((0, c), "")).strip() for c in range(max_c + 1)]
    out_rows: list[dict[str, Any]] = []
    for r in range(1, max_r + 1):
        row_dict = {
            headers[c]: cells.get((r, c)) for c in range(max_c + 1) if headers[c]
        }
        if any(v is not None and str(v).strip() != "" for v in row_dict.values()):
            out_rows.append(row_dict)
    return out_rows


def _load_spreadsheet_rows(raw_dir: Path) -> list[dict[str, Any]]:
    for cand_csv in (
        *sorted(raw_dir.glob("IXI*.csv")),
        *sorted(raw_dir.glob("IXI*.tsv")),
    ):
        delim = "\t" if cand_csv.suffix.lower() == ".tsv" else ","
        with open(cand_csv, encoding="utf-8", errors="ignore", newline="") as fh:
            return list(csv.DictReader(fh, delimiter=delim))

    for cand_xlsx in sorted(raw_dir.glob("IXI*.xlsx")):
        try:
            import openpyxl  # type: ignore[import-not-found]

            wb = openpyxl.load_workbook(cand_xlsx, read_only=True, data_only=True)
            ws = wb.active
            it = ws.iter_rows(values_only=True)
            hdr = [str(h or "").strip() for h in next(it)]
            return [
                {hdr[i]: row[i] for i in range(min(len(hdr), len(row))) if hdr[i]}
                for row in it
            ]
        except Exception:
            pass

    for cand_xls in sorted(raw_dir.glob("IXI*.xls")):
        if cand_xls.suffix.lower() != ".xls":
            continue
        try:
            import xlrd  # type: ignore[import-not-found]

            book = xlrd.open_workbook(str(cand_xls))
            sheet = book.sheet_by_index(0)
            hdr = [str(sheet.cell_value(0, c)).strip() for c in range(sheet.ncols)]
            rows: list[dict[str, Any]] = []
            for r in range(1, sheet.nrows):
                d: dict[str, Any] = {}
                for c in range(sheet.ncols):
                    if not hdr[c]:
                        continue
                    cell = sheet.cell(r, c)
                    if cell.ctype == xlrd.XL_CELL_DATE:
                        dt_tup = xlrd.xldate_as_tuple(cell.value, book.datemode)
                        d[hdr[c]] = f"{dt_tup[0]:04d}-{dt_tup[1]:02d}-{dt_tup[2]:02d}"
                    else:
                        d[hdr[c]] = cell.value
                rows.append(d)
            return rows
        except Exception:
            return _read_biff8_xls_rows_pure(cand_xls)

    return []


def load_ixi_demographics(raw_dir: Path) -> dict[str, dict[str, Any]]:
    rows = _load_spreadsheet_rows(raw_dir)
    by_sid: dict[str, dict[str, Any]] = {}

    for row in rows:
        norm_row = {str(k).strip().upper(): v for k, v in row.items() if k}
        raw_id = (
            norm_row.get("IXI_ID") or norm_row.get("SUBJECT_ID") or norm_row.get("ID")
        )
        sid = normalize_ixi_subject_id(raw_id)
        if not sid:
            continue

        covs: dict[str, Any] = {}
        sex_key = next((k for k in norm_row if k.startswith("SEX")), None)
        if sex_key is not None and norm_row[sex_key] is not None:
            sv = str(norm_row[sex_key]).strip().lower()
            if sv in ("1", "1.0", "m", "male"):
                covs["sex"] = "M"
            elif sv in ("2", "2.0", "f", "female"):
                covs["sex"] = "F"

        age_raw = norm_row.get("AGE") or norm_row.get("AGE_YEARS")
        study_iso = _excel_serial_to_iso(norm_row.get("STUDY_DATE"))
        dob_iso = _excel_serial_to_iso(norm_row.get("DOB"))

        age_val: float | None = None
        if age_raw is not None:
            try:
                cand_a = float(age_raw)
                if 10.0 <= cand_a <= 115.0:
                    age_val = round(cand_a, 4)
            except (TypeError, ValueError):
                pass
        if age_val is None and study_iso and dob_iso:
            diff_y = (
                date.fromisoformat(study_iso) - date.fromisoformat(dob_iso)
            ).days / 365.25
            if 10.0 <= diff_y <= 115.0:
                age_val = round(diff_y, 4)
        if age_val is not None:
            covs["age_years"] = age_val

        for src_col, dst_col, lo, hi in (
            ("HEIGHT", "height_cm", 100.0, 240.0),
            ("WEIGHT", "weight_kg", 30.0, 280.0),
        ):
            if norm_row.get(src_col) is not None:
                try:
                    fv = float(norm_row[src_col])
                    if lo <= fv <= hi:
                        covs[dst_col] = round(fv, 2)
                except (TypeError, ValueError):
                    pass

        by_sid[sid] = {
            "static_covariates": covs,
            "study_date_iso": study_iso or DEFAULT_ANCHOR_ISO,
        }
    return by_sid


def discover_ixi_volumes(
    raw_dir: Path, include_dti: bool = False
) -> list[RawVolumeSource]:
    found: list[RawVolumeSource] = []
    seen_keys: set[tuple[str, str]] = set()

    def _register(fname: str, kind: str, outer: Path, member: str = "") -> None:
        base = Path(fname).name
        if base.startswith("."):
            return
        m = IXI_FILENAME_RE.match(base)
        if not m:
            return
        sid = normalize_ixi_subject_id(m.group("ixi_num"))
        site = m.group("site").strip()
        scan_id = m.group("scan_id").strip()
        subtype = normalize_sequence_subtype(m.group("seq"))
        if subtype.startswith("DTI") and not include_dti:
            return
        series_tag = f"{site}_{scan_id}_{subtype}"
        dedup_k = (sid, series_tag)
        if dedup_k in seen_keys:
            return
        seen_keys.add(dedup_k)
        found.append(
            RawVolumeSource(
                subject_id=sid,
                site_code=site,
                scan_id=scan_id,
                modality_subtype=subtype,
                series_tag=series_tag,
                source_kind=kind,
                outer_path=outer,
                member_name=member,
            )
        )

    for p in sorted(raw_dir.rglob("*")):
        if p.is_file() and p.name.lower().endswith((".nii.gz", ".nii")):
            _register(p.name, "file", p)

    for tp in sorted(raw_dir.glob("*.tar")):
        try:
            with tarfile.open(tp, mode="r:*") as tf:
                for member in tf:
                    if member.isfile() and member.name.lower().endswith(
                        (".nii.gz", ".nii")
                    ):
                        _register(member.name, "tar", tp, member.name)
        except (tarfile.TarError, OSError):
            continue

    return sorted(found, key=lambda s: (s.subject_id, s.series_tag))


def canonicalize_ixi_volume(
    src: RawVolumeSource, dst_nii_gz: Path
) -> tuple[list[int], list[float]]:
    """Convert raw IXI NIfTI (from file or `.tar` stream) into canonical RAS+ 3D `.nii.gz`."""
    nib = require_nibabel("IXI NIfTI canonicalization")
    if src.source_kind == "file":
        img_ras = nib.as_closest_canonical(nib.load(str(src.outer_path)))
        arr = np.asarray(img_ras.get_fdata(dtype=np.float32), dtype=np.float32)
        affine = np.asarray(img_ras.affine, dtype=np.float32)
        spacing = [
            float(z) if float(z) > 0 else 1.0 for z in img_ras.header.get_zooms()[:3]
        ]
    else:
        suffix = ".nii.gz" if src.member_name.lower().endswith(".nii.gz") else ".nii"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp_in:
            with tarfile.open(src.outer_path, mode="r:*") as tf:
                fh = tf.extractfile(src.member_name)
                if fh is None:
                    raise FileNotFoundError(src.member_name)
                shutil.copyfileobj(fh, tmp_in)
            tmp_in.flush()
            img_ras = nib.as_closest_canonical(nib.load(tmp_in.name))
            arr = np.asarray(img_ras.get_fdata(dtype=np.float32), dtype=np.float32)
            affine = np.asarray(img_ras.affine, dtype=np.float32)
            spacing = [
                float(z) if float(z) > 0 else 1.0
                for z in img_ras.header.get_zooms()[:3]
            ]

    if arr.ndim == 4:
        arr = arr[..., 0]
    while arr.ndim > 3:
        arr = arr[..., 0]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    while len(spacing) < 3:
        spacing.append(1.0)

    out_img = nib.Nifti1Image(arr, affine)
    out_img.header.set_zooms(tuple(spacing[:3]))
    out_img.set_qform(affine, code=1)
    out_img.set_sform(affine, code=1)

    tmp_out = dst_nii_gz.parent / f".tmp_{dst_nii_gz.name}"
    nib.save(out_img, str(tmp_out))
    tmp_out.replace(dst_nii_gz)
    return [int(x) for x in arr.shape[:3]], [round(float(z), 6) for z in spacing[:3]]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="IXI Step 2 (1_raw tarballs + IXI.xls -> 2_preprocessed RAS+ NIfTIs)."
    )
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--out-dir", type=Path, default=PREPROC_DIR)
    p.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Restrict to specific IXI IDs (e.g. IXI002 IXI012).",
    )
    p.add_argument(
        "--max-subjects",
        type=int,
        default=0,
        help="0 = process all discovered subjects.",
    )
    p.add_argument("--body-part", type=str, default="brain")
    p.add_argument(
        "--include-dti",
        action="store_true",
        help="Include DTI volumes if IXI-DTI.tar is present.",
    )
    p.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_dir = args.raw_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    body_part = normalize_body_part(args.body_part)

    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"IXI raw directory not found: {raw_dir}. Run `1_download.py` first."
        )

    sources = discover_ixi_volumes(raw_dir, include_dti=args.include_dti)
    if not sources:
        raise FileNotFoundError(
            f"No IXI `.tar` archives or `IXI*-Site-Scan-Mod.nii.gz` files found under {raw_dir}."
        )

    demo_by_sid = load_ixi_demographics(raw_dir)
    grouped: dict[str, list[RawVolumeSource]] = {}
    for src in sources:
        grouped.setdefault(src.subject_id, []).append(src)

    sids = sorted(grouped.keys())
    if args.subjects:
        wanted = {normalize_ixi_subject_id(s) for s in args.subjects}
        sids = [s for s in sids if s in wanted]
    if args.max_subjects and args.max_subjects > 0:
        sids = sids[: args.max_subjects]

    if args.dry_run:
        n_vols = sum(len(grouped[s]) for s in sids)
        print(
            f"[DRY-RUN] IXI 2_preprocess: {len(sids)} subject(s), {n_vols} multi-contrast volume(s), "
            f"demographics matched={sum(1 for s in sids if s in demo_by_sid)} -> {out_dir}"
        )
        return 0

    nib = require_nibabel("IXI Step 2 preprocessing")
    out_dir.mkdir(parents=True, exist_ok=True)
    written = skipped = 0

    for sid in sids:
        subj_sources = grouped[sid]
        demo_info = demo_by_sid.get(sid, {})
        t0_iso = str(demo_info.get("study_date_iso") or DEFAULT_ANCHOR_ISO)
        base_covs = dict(demo_info.get("static_covariates") or {})
        site_spec = SITE_SCANNER_SPECS.get(
            subj_sources[0].site_code.upper(),
            {"site_id": subj_sources[0].site_code},
        )
        static_covs = {**site_spec, **base_covs}

        subj_dir = out_dir / sid
        im_bp_dir = subj_dir / "im" / body_part
        im_bp_dir.mkdir(parents=True, exist_ok=True)

        events: list[dict[str, Any]] = []
        for src in subj_sources:
            ensure_local_space(out_dir, args.min_free_gb)
            out_name = f"{t0_iso}_d+00000_{src.series_tag}.nii.gz"
            dst_nii = im_bp_dir / out_name

            if dst_nii.is_file() and not args.overwrite:
                img = nib.load(str(dst_nii))
                native_shape = [int(x) for x in img.shape[:3]]
                spacing = [round(float(z), 6) for z in img.header.get_zooms()[:3]]
                skipped += 1
            else:
                native_shape, spacing = canonicalize_ixi_volume(src, dst_nii)
                written += 1

            events.append(
                {
                    "modality": "im",
                    "body_part": body_part,
                    "rel_path": f"im/{body_part}/{out_name}",
                    "acq_date_iso": t0_iso,
                    "days_from_t0": 0,
                    "series_description": src.series_tag,
                    "modality_subtype": src.modality_subtype,
                    "native_shape": native_shape,
                    "voxel_spacing_mm": spacing,
                    "source_raw": src.source_rel_label,
                }
            )

        # Through the shared writer: this payload happens to be complete today,
        # and routing it keeps it complete if the schema gains a field.
        tl_path = write_subject_timeline(
            dataset=DATASET_NAME,
            tier="2_preprocessed",
            subject_id=sid,
            t0_iso=t0_iso,
            t0_source=(
                "ixi_study_date" if sid in demo_by_sid else "ixi_default_anchor"
            ),
            date_shift_note="",
            static_covariates=static_covs,
            censoring={},
            modalities_present=["im"],
        )
        # Cohort-specific provenance; `tensorize` looks events up by `rel_path`.
        tl_doc = json.loads(tl_path.read_text(encoding="utf-8"))
        tl_doc["num_events"] = len(events)
        tl_doc["events"] = events
        tmp_tl = subj_dir / ".tmp_subject_timeline.json"
        tmp_tl.write_text(json.dumps(tl_doc, indent=2) + "\n", encoding="utf-8")
        tmp_tl.replace(tl_path)

    print(
        f"[DONE] IXI 2_preprocessed ready in {out_dir} | "
        f"subjects={len(sids)} | volumes written={written}, skipped={skipped}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
