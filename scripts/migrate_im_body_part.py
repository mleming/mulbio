#!/usr/bin/env python3
"""
Repository-wide migration script adopting `<subject_id>/im/<body_part>/`
(with `im/brain/` for all neuroimaging cohorts preprocessed to date).

Works from either `~/mulbio/migrate_im_body_part.py` or `~/mulbio/scripts/migrate_im_body_part.py`.

Usage:
    python3 migrate_im_body_part.py --dry-run
    python3 migrate_im_body_part.py
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import sys
import tempfile
from typing import Any

CANONICAL_BODY_PARTS: tuple[str, ...] = (
    "brain",
    "head_neck",
    "chest",
    "cardiac",
    "abdomen",
    "pelvis",
    "spine",
    "msk",
    "breast",
    "retina",
    "whole_body",
)
BODY_PART_ALT = "|".join(CANONICAL_BODY_PARTS)
BRAIN_COHORTS = {"adni", "oasis", "abide"}
FENCE = "`" * 3

SKIP_WALK_DIRS = {
    ".git",
    ".venv",
    "venv",
    "ENV",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
    "site",
    "mlruns",
    "mlartifacts",
    "checkpoints",
    "logs",
    "1_raw",
    "2_preprocessed",
    "3_tensor",
    "raw",
    "preprocessed",
    "tensor",
    "tensors",
}


class PatchReport:
    def __init__(self, dry_run: bool) -> None:
        self.dry_run = dry_run
        self.moved_files: list[str] = []
        self.updated_timelines: list[str] = []
        self.updated_pt_shards: list[str] = []
        self.updated_code_files: list[str] = []
        self.updated_doc_files: list[str] = []

    def summary(self) -> str:
        mode = "DRY-RUN" if self.dry_run else "APPLIED"
        lines = [
            f"\n=== im/<body_part> Migration Summary ({mode}) ===",
            f"  Moved Tier-2/Tier-3 imaging files : {len(self.moved_files)}",
            f"  Updated timeline/manifest JSONs   : {len(self.updated_timelines)}",
            f"  Updated Tier-3 .pt metadata dicts : {len(self.updated_pt_shards)}",
            f"  Updated code/config/test files    : {len(self.updated_code_files)}",
            f"  Updated README/Markdown docs      : {len(self.updated_doc_files)}",
        ]
        for label, items in (
            ("Code/Configs", self.updated_code_files),
            ("Docs/READMEs", self.updated_doc_files),
            ("Timelines", self.updated_timelines),
        ):
            if items:
                lines.append(f"\n  [{label}]")
                for item in items:
                    lines.append(f"    - {item}")
        return "\n".join(lines)


def write_python_checked(path: Path, new_text: str, repo_root: Path, report: PatchReport) -> bool:
    old_text = path.read_text(encoding="utf-8") if path.is_file() else None
    if old_text == new_text:
        return False
    ast.parse(new_text, filename=str(path))
    rel = str(path.relative_to(repo_root))
    if not report.dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".tmp_{path.name}"
        tmp.write_text(new_text, encoding="utf-8")
        tmp.replace(path)
    report.updated_code_files.append(rel)
    return True


def write_text_if_changed(
    path: Path,
    new_text: str,
    repo_root: Path,
    bucket: list[str],
    dry_run: bool,
) -> bool:
    old_text = path.read_text(encoding="utf-8") if path.is_file() else None
    if old_text == new_text:
        return False
    rel = str(path.relative_to(repo_root))
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".tmp_{path.name}"
        tmp.write_text(new_text, encoding="utf-8")
        tmp.replace(path)
    bucket.append(rel)
    return True


# ==============================================================================
# 1. On-Disk Folder Structure, Timeline JSON & .pt Metadata Migration
# ==============================================================================

_TIMELINE_REL_IM_RE = re.compile(
    rf"^(?:(?P<prefix>[^/]+)/)?im/(?!(?:{BODY_PART_ALT})/)(?P<rest>.+)$"
)


def _rewrite_timeline_obj(obj: Any) -> tuple[Any, bool]:
    changed = False
    if isinstance(obj, list):
        out_list = []
        for item in obj:
            new_item, c = _rewrite_timeline_obj(item)
            out_list.append(new_item)
            changed = changed or c
        return out_list, changed

    if isinstance(obj, dict):
        out_dict = dict(obj)
        for k, v in list(out_dict.items()):
            if isinstance(v, str) and k in {
                "rel_path",
                "path",
                "file",
                "tensor_path",
                "preproc_path",
                "tier2_rel_path",
                "tier3_rel_path",
            }:
                norm_v = v.replace("\\", "/")
                m = _TIMELINE_REL_IM_RE.match(norm_v)
                if m:
                    pref = f"{m.group('prefix')}/" if m.group("prefix") else ""
                    out_dict[k] = f"{pref}im/brain/{m.group('rest')}"
                    changed = True
            elif isinstance(v, (dict, list)):
                new_v, c = _rewrite_timeline_obj(v)
                if c:
                    out_dict[k] = new_v
                    changed = True

        mod = out_dict.get("modality")
        rel_p = str(out_dict.get("rel_path", ""))
        if (mod == "im" or rel_p.startswith("im/") or "/im/" in rel_p) and "body_part" not in out_dict:
            if mod == "im" or "im/brain/" in rel_p:
                out_dict["body_part"] = "brain"
                changed = True
        return out_dict, changed

    return obj, False


def _patch_pt_shard_metadata(pt_path: Path, repo_root: Path, report: PatchReport) -> None:
    try:
        import numpy as np
        import torch
    except ImportError:
        return

    try:
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"[WARN] Skipping .pt metadata check on {pt_path}: {exc}")
        return

    if not isinstance(payload, dict):
        return

    changed = False
    if payload.get("body_part") != "brain":
        payload["body_part"] = "brain"
        changed = True

    for key, val in list(payload.items()):
        if isinstance(val, np.ndarray):
            payload[key] = torch.from_numpy(val.copy())
            changed = True
        elif isinstance(val, np.generic):
            payload[key] = torch.tensor(val.item())
            changed = True

    if changed:
        rel = str(pt_path.relative_to(repo_root))
        if not report.dry_run:
            tmp_pt = pt_path.parent / f".tmp_{pt_path.name}"
            torch.save(payload, tmp_pt)
            tmp_pt.replace(pt_path)
        report.updated_pt_shards.append(rel)


def migrate_on_disk_tiers(repo_root: Path, report: PatchReport) -> None:
    for root_name in ("datasets", "data"):
        base_dir = repo_root / root_name
        if not base_dir.is_dir():
            continue
        for cohort_dir in sorted(p for p in base_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            for tier_name in ("2_preprocessed", "3_tensor"):
                tier_dir = cohort_dir / tier_name
                if not tier_dir.is_dir():
                    continue

                for top_json in sorted(tier_dir.glob("*.json")):
                    if "split" in top_json.name:
                        continue
                    try:
                        data = json.loads(top_json.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    new_data, changed = _rewrite_timeline_obj(data)
                    if changed:
                        write_text_if_changed(
                            top_json,
                            json.dumps(new_data, indent=2) + "\n",
                            repo_root,
                            report.updated_timelines,
                            report.dry_run,
                        )

                for subj_dir in sorted(p for p in tier_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
                    im_dir = subj_dir / "im"
                    if im_dir.is_dir():
                        loose_files = sorted(
                            f for f in im_dir.iterdir()
                            if f.is_file() and f.name != ".DS_Store" and not f.name.startswith(".tmp_")
                        )
                        if loose_files:
                            brain_dir = im_dir / "brain"
                            if not report.dry_run:
                                brain_dir.mkdir(parents=True, exist_ok=True)
                            for src_f in loose_files:
                                dst_f = brain_dir / src_f.name
                                rel_move = f"{src_f.relative_to(repo_root)} -> {dst_f.relative_to(repo_root)}"
                                if not report.dry_run and not dst_f.exists():
                                    shutil.move(str(src_f), str(dst_f))
                                report.moved_files.append(rel_move)

                        if tier_name == "3_tensor":
                            scan_target = (im_dir / "brain") if (im_dir / "brain").is_dir() else im_dir
                            for pt_f in sorted(scan_target.glob("*.pt")):
                                if not pt_f.name.startswith(".tmp_"):
                                    _patch_pt_shard_metadata(pt_f, repo_root, report)

                    for subj_json in sorted(subj_dir.glob("*.json")):
                        try:
                            data = json.loads(subj_json.read_text(encoding="utf-8"))
                        except Exception:
                            continue
                        new_data, changed = _rewrite_timeline_obj(data)
                        if changed:
                            write_text_if_changed(
                                subj_json,
                                json.dumps(new_data, indent=2) + "\n",
                                repo_root,
                                report.updated_timelines,
                                report.dry_run,
                            )


# ==============================================================================
# 2. Core Library Patchers (imaging.py, utils.py, dataset.py, trainer.py)
# ==============================================================================

IMAGING_ADDITION = """

CANONICAL_BODY_PARTS: tuple[str, ...] = (
    "brain",
    "head_neck",
    "chest",
    "cardiac",
    "abdomen",
    "pelvis",
    "spine",
    "msk",
    "breast",
    "retina",
    "whole_body",
)
DEFAULT_IMAGING_BODY_PART: str = "brain"

_BODY_PART_ALIASES: dict[str, str] = {
    "brain": "brain",
    "neuro": "brain",
    "cranium": "brain",
    "skull": "brain",
    "head": "brain",
    "head_neck": "head_neck",
    "headneck": "head_neck",
    "neck": "head_neck",
    "chest": "chest",
    "thorax": "chest",
    "lung": "chest",
    "lungs": "chest",
    "cxr": "chest",
    "cardiac": "cardiac",
    "heart": "cardiac",
    "abdomen": "abdomen",
    "abdominal": "abdomen",
    "liver": "abdomen",
    "pelvis": "pelvis",
    "pelvic": "pelvis",
    "prostate": "pelvis",
    "spine": "spine",
    "spinal": "spine",
    "msk": "msk",
    "knee": "msk",
    "shoulder": "msk",
    "extremity": "msk",
    "breast": "breast",
    "mammogram": "breast",
    "retina": "retina",
    "eye": "retina",
    "fundus": "retina",
    "oct": "retina",
    "whole_body": "whole_body",
    "wholebody": "whole_body",
    "total_body": "whole_body",
}


def normalize_body_part(body_part: str | None, default: str = DEFAULT_IMAGING_BODY_PART) -> str:
    \"\"\"Normalize an anatomical region label onto `CANONICAL_BODY_PARTS`.\"\"\"
    if not body_part:
        return default
    cleaned = body_part.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in CANONICAL_BODY_PARTS:
        return cleaned
    if cleaned in _BODY_PART_ALIASES:
        return _BODY_PART_ALIASES[cleaned]
    raise ValueError(
        f"Unsupported imaging body_part={body_part!r}; expected one of {CANONICAL_BODY_PARTS}."
    )


def extract_im_body_part(rel_path: object, default: str = DEFAULT_IMAGING_BODY_PART) -> str:
    \"\"\"Extract `<body_part>` from `im/<body_part>/<file>` or `<sid>/im/<body_part>/<file>`.\"\"\"
    parts = [p for p in str(rel_path).replace("\\\\", "/").split("/") if p and p != "."]
    if "im" in parts:
        idx = parts.index("im")
        if idx + 2 < len(parts):
            cand = parts[idx + 1].lower()
            return _BODY_PART_ALIASES.get(cand, cand)
    return default
"""


def patch_imaging_py(repo_root: Path, report: PatchReport) -> None:
    p = repo_root / "src" / "mulbio" / "data" / "imaging.py"
    if not p.is_file():
        return
    src = p.read_text(encoding="utf-8")
    if "CANONICAL_BODY_PARTS" in src:
        return
    new_src = src.rstrip() + "\n" + IMAGING_ADDITION
    write_python_checked(p, new_src, repo_root, report)


def _find_after_imports_lineno(src: str) -> int:
    tree = ast.parse(src)
    insert_after = 0
    for idx, node in enumerate(tree.body):
        if idx == 0 and isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
            insert_after = node.end_lineno or insert_after
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            insert_after = node.end_lineno or insert_after
            continue
        break
    return insert_after


def _replace_ast_spans(src: str, replacements: list[tuple[tuple[int, int, int, int], str]]) -> str:
    if not replacements:
        return src
    lines = src.splitlines(keepends=True)
    line_starts = [0]
    for ln in lines:
        line_starts.append(line_starts[-1] + len(ln))

    offset_edits: list[tuple[int, int, str]] = []
    for (sl, sc, el, ec), rep in replacements:
        start_idx = line_starts[sl - 1] + sc
        end_idx = line_starts[el - 1] + ec
        offset_edits.append((start_idx, end_idx, rep))

    out = src
    for s_idx, e_idx, rep in sorted(offset_edits, key=lambda x: x[0], reverse=True):
        out = out[:s_idx] + rep + out[e_idx:]
    return out


def _body_has_nested_dir_scan(stmts: list[ast.stmt]) -> bool:
    """Return True if `stmts` contain a child `for`/`with` loop scanning subdirectories."""
    for stmt in stmts:
        for child in ast.walk(stmt):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Attribute) and child.func.attr in {"iterdir", "glob", "rglob"}:
                    return True
                if ast.unparse(child.func) in {
                    "os.scandir",
                    "scandir",
                    "_scandir_recursive_files",
                    "_iter_files_recursive",
                }:
                    return True
    return False


DATASET_HELPERS = """
import contextlib as _contextlib
import os as _os
from pathlib import Path as _Path
from mulbio.data.imaging import CANONICAL_BODY_PARTS, DEFAULT_IMAGING_BODY_PART, extract_im_body_part


def _iter_files_recursive(root_dir: _Path) -> list[_Path]:
    \"\"\"Recursively list files inside a modality directory (supporting `im/<body_part>/*`).\"\"\"
    if not root_dir.is_dir():
        return []
    return sorted(
        p for p in root_dir.rglob("*")
        if p.is_file() and not p.name.startswith((".", ".tmp_"))
    )


@_contextlib.contextmanager
def _scandir_recursive_files(root_dir: _os.PathLike[str] | str):
    \"\"\"Recursive `os.scandir` file iterator preserving `os.DirEntry` objects across `im/<body_part>/`.\"\"\"
    def _walk(d: _os.PathLike[str] | str):
        with _os.scandir(d) as scan_it:
            entries = sorted(scan_it, key=lambda e: e.name)
        for ent in entries:
            if ent.name.startswith((".", ".tmp_")):
                continue
            if ent.is_dir(follow_symlinks=False):
                yield from _walk(ent.path)
            else:
                yield ent
    yield _walk(root_dir)


def _matches_modality_filter(modality: str, rel_path: str, allowed: object) -> bool:
    if not allowed:
        return True
    allowed_set = {str(m) for m in allowed}  # type: ignore[attr-defined]
    if modality in allowed_set:
        return True
    if modality == "im":
        bp = extract_im_body_part(rel_path, default=DEFAULT_IMAGING_BODY_PART)
        return f"im/{bp}" in allowed_set
    return False
"""


DATASET_SPLITS_WRAPPER = """

# --- Compound `im/<body_part>` modality filter support ---
if "build_subject_dataset_splits" in globals() and not getattr(build_subject_dataset_splits, "_body_part_wrapped", False):
    _orig_build_subject_dataset_splits = build_subject_dataset_splits

    def build_subject_dataset_splits(*args, **kwargs):  # type: ignore[no-redef]
        req_mods = kwargs.get("modalities")
        if req_mods and any("/" in str(m) for m in req_mods):
            base_mods = list(dict.fromkeys(str(m).split("/", 1)[0] for m in req_mods))
            call_kwargs = dict(kwargs, modalities=base_mods)
            splits, assignment = _orig_build_subject_dataset_splits(*args, **call_kwargs)
            min_dyn = int(kwargs.get("min_dynamic_events", 1))
            for ds in splits.values():
                for sid in list(ds.subject_events.keys()):
                    kept = [
                        r for r in ds.subject_events[sid]
                        if _matches_modality_filter(r.modality, r.rel_path, req_mods)
                    ]
                    dyn_n = sum(1 for r in kept if not getattr(r, "is_static", False))
                    if kept and dyn_n >= min_dyn:
                        ds.subject_events[sid] = kept
                    else:
                        del ds.subject_events[sid]
                ds.subjects = [s for s in ds.subjects if s in ds.subject_events]
            return splits, assignment
        return _orig_build_subject_dataset_splits(*args, **kwargs)

    build_subject_dataset_splits._body_part_wrapped = True  # type: ignore[attr-defined]
"""


def _upgrade_innermost_file_scans(src: str, file_markers: tuple[str, ...]) -> tuple[str, bool]:
    """Upgrade ONLY innermost file-level `iterdir()` and `os.scandir()` loops, never outer subject/modality loops."""
    tree = ast.parse(src)
    span_edits: list[tuple[tuple[int, int, int, int], str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            if _body_has_nested_dir_scan(node.body):
                continue
            body_txt = "\n".join(ast.unparse(stmt) for stmt in node.body)
            if not any(m in body_txt for m in file_markers):
                continue
            target_var = ast.unparse(node.target).strip()
            if f"not {target_var}.is_dir()" in body_txt:
                continue
            for sub in ast.walk(node.iter):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "iterdir"
                    and not sub.args
                    and sub.end_lineno is not None
                    and sub.end_col_offset is not None
                ):
                    target_expr = ast.unparse(sub.func.value)
                    span_edits.append(
                        (
                            (sub.lineno, sub.col_offset, sub.end_lineno, sub.end_col_offset),
                            f"_iter_files_recursive({target_expr})",
                        )
                    )
        elif isinstance(node, ast.With):
            # Inside `with os.scandir(mod_dir) as it: for entry in it: ...`, check that
            # no nested directory scan exists anywhere inside `node.body`.
            if _body_has_nested_dir_scan(node.body):
                continue
            body_txt = "\n".join(ast.unparse(stmt) for stmt in node.body)
            if not any(m in body_txt for m in file_markers):
                continue
            for item in node.items:
                ctx = item.context_expr
                if (
                    isinstance(ctx, ast.Call)
                    and ast.unparse(ctx.func) in {"os.scandir", "scandir"}
                    and len(ctx.args) == 1
                    and ctx.end_lineno is not None
                    and ctx.end_col_offset is not None
                ):
                    # Verify the inner loop isn't filtering specifically for directories
                    if ".is_dir(" in body_txt and ".is_file(" not in body_txt:
                        continue
                    arg_expr = ast.unparse(ctx.args[0])
                    span_edits.append(
                        (
                            (ctx.lineno, ctx.col_offset, ctx.end_lineno, ctx.end_col_offset),
                            f"_scandir_recursive_files({arg_expr})",
                        )
                    )

    if not span_edits:
        return src, False
    return _replace_ast_spans(src, span_edits), True


def patch_dataset_py(repo_root: Path, report: PatchReport) -> None:
    p = repo_root / "src" / "mulbio" / "data" / "dataset.py"
    if not p.is_file():
        return
    src = p.read_text(encoding="utf-8")

    # 1. Upgrade 1-level `.glob("*.pt")` to `.rglob("*.pt")` and `*/*/*.pt` to `*/*/**/*.pt`
    src = re.sub(r'\.glob\(\s*(["\'])\*\.pt\1\s*\)', r'.rglob(\1*.pt\1)', src)
    src = src.replace("*/*/*.pt", "*/*/**/*.pt")

    # 2. Relax strict 2-part or 3-part relative-path depth guards if present
    src = re.sub(r"len\(([^)]+\.parts)\)\s*!=\s*2\b", r"len(\1) < 2", src)
    src = re.sub(r"len\(([^)]+\.parts)\)\s*!=\s*3\b", r"len(\1) < 3", src)

    # 3. Upgrade only innermost file-level `iterdir()` / `os.scandir()` loops
    src, _ = _upgrade_innermost_file_scans(src, ('".pt"', "'.pt'"))

    # 4. Inject helpers after top-level imports
    if "_matches_modality_filter" not in src:
        after_ln = _find_after_imports_lineno(src)
        lines = src.splitlines(keepends=True)
        src = "".join(lines[:after_ln]) + "\n" + DATASET_HELPERS + "\n" + "".join(lines[after_ln:])

    # 5. Add `body_part`, `sub_modality`, and `rel_path`/`abs_path` normalization on `TensorEventRecord`
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "TensorEventRecord":
            existing_names = {
                getattr(item, "name", None)
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AnnAssign))
            }
            is_namedtuple = any("NamedTuple" in ast.unparse(b) for b in node.bases)
            has_post_init = "__post_init__" in existing_names
            if "body_part" not in existing_names and node.end_lineno is not None:
                indent = " " * node.body[0].col_offset
                addition_lines: list[str] = []
                if not is_namedtuple and not has_post_init:
                    addition_lines.extend(
                        [
                            "",
                            f"{indent}def __post_init__(self) -> None:",
                            f'{indent}    if getattr(self, "modality", None) == "im" and hasattr(self, "abs_path") and hasattr(self, "rel_path"):',
                            f"{indent}        ap = _Path(self.abs_path)",
                            f'{indent}        if not ap.exists() and ap.parent.name == "im":',
                            f"{indent}            cand = ap.parent / DEFAULT_IMAGING_BODY_PART / ap.name",
                            f"{indent}            if cand.exists():",
                            f'{indent}                object.__setattr__(self, "abs_path", cand)',
                            f"{indent}                ap = cand",
                            f'{indent}        if ap.parent.parent.name == "im":',
                            f"{indent}            bp = ap.parent.name",
                            f'{indent}            rp_parts = [x for x in str(self.rel_path).replace("\\\\", "/").split("/") if x]',
                            f'{indent}            if len(rp_parts) == 2 and rp_parts[0] == "im":',
                            f'{indent}                object.__setattr__(self, "rel_path", f"im/{{bp}}/{{ap.name}}")',
                            f'{indent}            elif len(rp_parts) == 3 and rp_parts[1] == "im":',
                            f'{indent}                object.__setattr__(self, "rel_path", f"{{rp_parts[0]}}/im/{{bp}}/{{ap.name}}")',
                        ]
                    )
                addition_lines.extend(
                    [
                        "",
                        f"{indent}@property",
                        f"{indent}def body_part(self) -> str | None:",
                        f'{indent}    if self.modality != "im":',
                        f"{indent}        return None",
                        f"{indent}    return extract_im_body_part(self.rel_path, default=DEFAULT_IMAGING_BODY_PART)",
                        "",
                        f"{indent}@property",
                        f"{indent}def sub_modality(self) -> str:",
                        f"{indent}    bp = self.body_part",
                        f'{indent}    return f"im/{{bp}}" if bp else self.modality',
                    ]
                )
                lines = src.splitlines(keepends=True)
                ins_at = node.end_lineno
                src = "".join(lines[:ins_at]) + "\n".join(addition_lines) + "\n" + "".join(lines[ins_at:])
            break

    # 6. Update VisitViewDataset (if present) to bucket by `(modality, body_part)`
    if "class VisitViewDataset" in src and "by_mod.setdefault(rec.modality, [])" in src:
        src = src.replace(
            "by_mod: dict[str, list[TensorEventRecord]] = {}",
            "by_mod: dict[tuple[str, str | None], list[TensorEventRecord]] = {}",
        )
        src = src.replace(
            "by_mod.setdefault(rec.modality, []).append(rec)",
            "by_mod.setdefault((rec.modality, rec.body_part), []).append(rec)",
        )
        src = src.replace(
            "for mod in sorted(by_mod):",
            "for mod_key in sorted(by_mod, key=lambda k: (k[0], k[1] or '')):\n                mod = mod_key[0]",
        )
        src = src.replace("by_mod[mod]", "by_mod[mod_key]")

    # 7. Append compound `im/<body_part>` split filter wrapper
    if "_body_part_wrapped" not in src:
        src = src.rstrip() + "\n" + DATASET_SPLITS_WRAPPER

    write_python_checked(p, src, repo_root, report)


UTILS_SCAN_HELPERS = """
import contextlib as _u_contextlib
import os as _u_os
from pathlib import Path as _u_Path


def _iter_files_recursive(root_dir: _u_Path) -> list[_u_Path]:
    if not root_dir.is_dir():
        return []
    return sorted(
        p for p in root_dir.rglob("*")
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
"""


def patch_utils_py(repo_root: Path, report: PatchReport) -> None:
    p = repo_root / "src" / "mulbio" / "data" / "utils.py"
    if not p.is_file():
        return
    src = p.read_text(encoding="utf-8")
    orig = src

    src = re.sub(r'\.glob\(\s*(["\'])\*\.(nii\.gz|nii\*|nii|pt)\1\s*\)', r'.rglob(\1*.\2\1)', src)
    src = re.sub(
        r"\bmod_dir\s*/\s*(new_name|new_fname|renamed_name)\b",
        r"fpath.parent / \1",
        src,
    )
    src, used_helpers = _upgrade_innermost_file_scans(
        src,
        (".nii", ".pt", ".parquet"),
    )
    if used_helpers and "def _iter_files_recursive" not in src:
        after_ln = _find_after_imports_lineno(src)
        lines = src.splitlines(keepends=True)
        src = "".join(lines[:after_ln]) + "\n" + UTILS_SCAN_HELPERS + "\n" + "".join(lines[after_ln:])

    if src != orig:
        write_python_checked(p, src, repo_root, report)


def patch_trainer_py(repo_root: Path, report: PatchReport) -> None:
    p = repo_root / "trainer.py"
    if not p.is_file():
        return
    src = p.read_text(encoding="utf-8")

    src = re.sub(r'\.glob\(\s*([\'"])\*/\*/\*\.pt\1\s*\)', r'.glob(\1*/*/**/*.pt\1)', src)
    src = re.sub(r'\.glob\(\s*([\'"])\*/im/\*\.pt\1\s*\)', r'.rglob(\1*.pt\1)', src)

    target_line = 'modalities=data_cfg.get("modalities") or tier_mods,'
    replacement_line = (
        'modalities=data_cfg.get("modalities") '
        'or ([f"im/{data_cfg[\'body_part\']}"] if modality == "im" and data_cfg.get("body_part") else tier_mods),'
    )
    if target_line in src and "data_cfg['body_part']" not in src:
        src = src.replace(target_line, replacement_line)

    write_python_checked(p, src, repo_root, report)


# ==============================================================================
# 3. OASIS 3-Step Pipeline (`1_download.py`, `2_preprocess.py`, `3_tensorize.py`)
# ==============================================================================

OASIS_1_DOWNLOAD = """#!/usr/bin/env python3
\"\"\"
datasets/oasis/1_download.py

Downloads OASIS neuroimaging archives into `datasets/oasis/1_raw/`:
  1. Open-access OASIS-1 cross-sectional discs (`--oasis1-disc 1 [2 ...]`, no login).
  2. Open-access OASIS-2 longitudinal MRI parts (`--oasis2-part 1 [2]`, no login).
  3. Credentialed OASIS-3 NITRC-IR / XNAT REST sessions (`--sessions`, `--sessions-file`,
     or `--oasis3-auto-limit N`), reading credentials from `~/.netrc`,
     `~/.config/mulbio/secrets.env`, `NITRC_USERNAME`/`NITRC_PASSWORD`, or TTY prompt.
\"\"\"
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

try:
    from _download_utils import DEFAULT_SECRETS_ENV, cohort_raw_dir
except ImportError:
    DEFAULT_SECRETS_ENV = Path.home() / ".config" / "mulbio" / "secrets.env"

    def cohort_raw_dir(script_file: str | Path, override: Path | None = None) -> Path:
        return override.resolve() if override is not None else Path(script_file).resolve().parent / "1_raw"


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
    return val.replace("\\\\", "\\\\\\\\").replace('"', '\\\\"')


def open_xnat_jsession(user: str, password: str) -> str:
    curl_cfg = f'user = "{_escape_curl_cfg(user)}:{_escape_curl_cfg(password)}"\\n'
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
    url = (
        f"{XNAT_HOST}/data/archive/projects/OASIS3/experiments"
        "?xsiType=xnat:mrSessionData&format=csv&columns=label,subject_label"
    )
    res = subprocess.run(
        ["curl", "-sS", "-f", "-L", "--config", "-", url],
        input=f'cookie = "JSESSIONID={jsession}"\\n',
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"Unable to list OASIS-3 experiments from {XNAT_HOST} (exit {res.returncode}).")
    labels = sorted(
        {
            (row.get("label") or row.get("ID") or "").strip()
            for row in csv.DictReader(io.StringIO(res.stdout))
            if (row.get("label") or row.get("ID") or "").strip().startswith("OAS3")
            and "_MR_" in (row.get("label") or row.get("ID") or "")
        }
    )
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
            input=f'cookie = "JSESSIONID={jsession}"\\n',
            check=False,
        )
        if res.returncode != 0 or not zip_part.is_file() or not zipfile.is_zipfile(zip_part):
            zip_part.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to download valid ZIP for {exp_id} (curl exit {res.returncode}).")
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
    parser.add_argument("--oasis1-disc", type=int, nargs="+", choices=range(1, 13), default=None)
    parser.add_argument("--oasis2-part", type=int, nargs="+", choices=[1, 2], default=None)
    parser.add_argument("--sessions", nargs="*", default=[])
    parser.add_argument("--sessions-file", type=Path, default=None)
    parser.add_argument("--oasis3-auto-limit", type=int, default=None)
    parser.add_argument("--scan-type", type=str, default="T1w")
    parser.add_argument("--user", type=str, default=None)
    parser.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    raw_dir = cohort_raw_dir(__file__, args.dest)
    ran_any = False
    if args.oasis1_disc:
        for disc in args.oasis1_disc:
            _download_open_tarball(
                raw_dir, f"oasis_cross-sectional_disc{disc}.tar.gz", f"disc{disc}", args.min_free_gb, args.force
            )
        ran_any = True
    if args.oasis2_part:
        for part in args.oasis2_part:
            _download_open_tarball(
                raw_dir, f"OAS2_RAW_PART{part}.tar.gz", f"OAS2_RAW_PART{part}", args.min_free_gb, args.force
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
        download_oasis3_sessions(
            raw_dir, list(dict.fromkeys(sessions)), args.scan_type, jsession, args.min_free_gb, args.force
        )
        ran_any = True

    if not ran_any:
        raise SystemExit(
            "Specify --oasis1-disc 1, --oasis2-part 1, or --sessions / --sessions-file / --oasis3-auto-limit."
        )
    print(f"[1_download] Complete. Raw OASIS files ready in {raw_dir}")


if __name__ == "__main__":
    main()
"""


OASIS_2_PREPROCESS = """#!/usr/bin/env python3
\"\"\"
datasets/oasis/2_preprocess.py

Harmonizes raw OASIS neuroimaging archives from `datasets/oasis/1_raw/` into
standardized, canonical RAS+ 3D NIfTI-1 volumes under `im/<body_part>/`:
    datasets/oasis/2_preprocessed/<subject_id>/im/brain/<YYYY-MM-DD>_d+<NNNNN>_<series>.nii.gz
    datasets/oasis/2_preprocessed/<subject_id>/subject_timeline.json
\"\"\"
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date, timedelta
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import nibabel as nib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mulbio.data.imaging import CANONICAL_BODY_PARTS, normalize_body_part  # noqa: E402

COHORT_DIR = Path(__file__).resolve().parent
RAW_DIR = COHORT_DIR / "1_raw"
PREPROC_DIR = COHORT_DIR / "2_preprocessed"

MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))
ANCHOR_EPOCH = date(2000, 1, 1)

SUBJECT_ID_RE = re.compile(r"(OAS[12]_\\d{4}|OAS[34]\\d{4,5})")
SESSION_ID_RE = re.compile(r"(OAS[12]_\\d{4}_MR\\d+|OAS[34]\\d{4,5}_MR_d\\d+)")
OASIS3_DAY_RE = re.compile(r"(?:_MR_d|ses-d|_d)(\\d{3,5})\\b")
OASIS_MR_VISIT_RE = re.compile(r"_MR(\\d+)\\b")
EXCLUDE_MASK_RE = re.compile(
    r"(?:^|[/._-])(fsl_seg|fseg|dseg|aseg|aparc|seg|label|probmask|brainmask)(?:$|[/._-])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RawScanCandidate:
    path: Path
    subject_id: str
    session_id: str
    raw_study_day: int
    series_tag: str
    modality_subtype: str


def ensure_local_space(target_dir: Path, min_free_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(f"[DISK GUARDRAIL] {free_gb:.2f} GB free in {target_dir} < {min_free_gb:.1f} GB required.")


def maybe_convert_dicom_dirs(raw_dir: Path) -> None:
    dcm_dirs = {
        dcm_file.parent
        for dcm_file in raw_dir.rglob("*.dcm")
        if not any(dcm_file.parent.glob("*.nii*"))
    }
    if not dcm_dirs or shutil.which("dcm2niix") is None:
        return
    for ddir in sorted(dcm_dirs):
        subprocess.run(["dcm2niix", "-z", "y", "-b", "y", "-f", "%p_%s", "-o", str(ddir), str(ddir)], check=False)


def load_optional_mr_delays(raw_dir: Path) -> dict[str, int]:
    delays: dict[str, int] = {}
    for csv_path in sorted(raw_dir.rglob("*.csv")):
        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames or "MRI ID" not in reader.fieldnames or "MR Delay" not in reader.fieldnames:
                    continue
                for row in reader:
                    mri_id = (row.get("MRI ID") or "").strip()
                    delay_str = (row.get("MR Delay") or "").strip()
                    if mri_id and delay_str.lstrip("-").isdigit():
                        delays[mri_id] = max(0, int(delay_str))
        except OSError:
            continue
    return delays


def _strip_scan_ext(name: str) -> str:
    for ext in (".nifti.img", ".nifti.hdr", ".nii.gz", ".nii", ".img", ".hdr"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return Path(name).stem


def _infer_modality_subtype(path_str: str) -> str:
    low = path_str.lower()
    if "flair" in low:
        return "FLAIR"
    if "t2star" in low or "t2_gre" in low or "swi" in low:
        return "T2star"
    if "t2w" in low or "_t2_" in low:
        return "T2w"
    if "t1w" in low or "mpr" in low:
        return "T1w"
    return "MRI"


def _sanitize_tag(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_") or "scan"


def discover_raw_scans(
    raw_dir: Path,
    oasis1_variant: str = "raw",
    mr_delays: dict[str, int] | None = None,
) -> dict[str, list[RawScanCandidate]]:
    mr_delays = mr_delays or {}
    found: list[Path] = []
    for ext in ("*.nii.gz", "*.nii", "*.img"):
        for p in raw_dir.rglob(ext):
            if p.name.startswith((".", "._", ".tmp_")):
                continue
            if EXCLUDE_MASK_RE.search(str(p.relative_to(raw_dir))):
                continue
            if p.suffix.lower() == ".img":
                if not p.with_suffix(".hdr").is_file():
                    continue
                if p.with_suffix(".nii").is_file() or p.with_suffix(".nii.gz").is_file():
                    continue
            found.append(p)

    by_session: dict[str, list[Path]] = {}
    for p in sorted(set(found)):
        joined = "/".join(p.parts)
        sm = SESSION_ID_RE.search(joined)
        subm = SUBJECT_ID_RE.search(joined)
        sess_key = sm.group(1) if sm else (subm.group(1) if subm else _strip_scan_ext(p.name))
        by_session.setdefault(sess_key, []).append(p)

    by_subject: dict[str, list[RawScanCandidate]] = {}
    for sess_id, paths in sorted(by_session.items()):
        raw_sub = [p for p in paths if "RAW" in p.parts]
        subj111_sub = [p for p in paths if "SUBJ_111" in p.parts]
        t88_sub = [p for p in paths if "T88_111" in p.parts and "masked" not in p.name.lower()]
        if oasis1_variant == "raw" and raw_sub:
            chosen = raw_sub
        elif oasis1_variant == "subj111" and subj111_sub:
            chosen = subj111_sub
        elif oasis1_variant == "t88" and t88_sub:
            chosen = t88_sub
        else:
            chosen = raw_sub or subj111_sub or paths

        for idx, p in enumerate(chosen, start=1):
            joined = "/".join(p.parts)
            subm = SUBJECT_ID_RE.search(joined)
            subject_id = subm.group(1) if subm else sess_id.split("_")[0]
            day_match = OASIS3_DAY_RE.search(joined)
            mr_match = OASIS_MR_VISIT_RE.search(sess_id) or OASIS_MR_VISIT_RE.search(joined)
            if sess_id in mr_delays:
                study_day = mr_delays[sess_id]
            elif day_match:
                study_day = int(day_match.group(1))
            elif mr_match:
                study_day = max(0, (int(mr_match.group(1)) - 1) * 365)
            else:
                study_day = 0

            stem = _strip_scan_ext(p.name)
            short_stem = stem[len(subject_id) :].lstrip("_") if stem.startswith(subject_id) else stem
            parent_hint = p.parent.name if p.parent.name not in {"RAW", "anat", "im", sess_id} else ""
            raw_tag = f"{parent_hint}_{short_stem}" if parent_hint and parent_hint not in short_stem else short_stem
            if len(chosen) > 1 and raw_tag == sess_id:
                raw_tag = f"{raw_tag}_s{idx}"
            by_subject.setdefault(subject_id, []).append(
                RawScanCandidate(
                    path=p,
                    subject_id=subject_id,
                    session_id=sess_id,
                    raw_study_day=study_day,
                    series_tag=_sanitize_tag(raw_tag),
                    modality_subtype=_infer_modality_subtype(joined),
                )
            )
    return by_subject


def canonicalize_to_nifti(src_path: Path, dst_nii_gz: Path) -> tuple[list[int], list[float]]:
    img_ras = nib.as_closest_canonical(nib.load(str(src_path)))
    arr = np.asarray(img_ras.get_fdata(dtype=np.float32), dtype=np.float32)
    while arr.ndim > 3:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D anatomical volume in {src_path}, got shape {arr.shape}.")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    spacing = [float(z) if float(z) > 0 else 1.0 for z in img_ras.header.get_zooms()[:3]]
    while len(spacing) < 3:
        spacing.append(1.0)
    affine = np.asarray(img_ras.affine, dtype=np.float32)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0]).astype(np.float32)

    out_img = nib.Nifti1Image(arr, affine)
    out_img.header.set_zooms(tuple(spacing[:3]))
    out_img.set_qform(affine, code=1)
    out_img.set_sform(affine, code=1)

    tmp_nii = dst_nii_gz.parent / f".tmp_{dst_nii_gz.name}"
    nib.save(out_img, str(tmp_nii))
    tmp_nii.replace(dst_nii_gz)
    return [int(x) for x in arr.shape], [round(s, 6) for s in spacing[:3]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess OASIS 1_raw scans into 2_preprocessed/<sid>/im/brain/.")
    parser.add_argument("--body-part", default="brain", choices=CANONICAL_BODY_PARTS)
    parser.add_argument("--oasis1-variant", choices=["raw", "subj111", "t88"], default="raw")
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    body_part = normalize_body_part(args.body_part)
    if not RAW_DIR.is_dir():
        raise FileNotFoundError(f"{RAW_DIR} does not exist. Run datasets/oasis/1_download.py first.")

    maybe_convert_dicom_dirs(RAW_DIR)
    by_subject = discover_raw_scans(RAW_DIR, oasis1_variant=args.oasis1_variant, mr_delays=load_optional_mr_delays(RAW_DIR))
    if not by_subject:
        raise FileNotFoundError(f"No anatomical NIfTI or Analyze (.hdr/.img) scans found in {RAW_DIR}.")

    subject_ids = sorted(by_subject)[: args.max_subjects] if args.max_subjects else sorted(by_subject)
    PREPROC_DIR.mkdir(parents=True, exist_ok=True)
    written = skipped = 0

    for sid in subject_ids:
        cands = sorted(by_subject[sid], key=lambda c: (c.raw_study_day, c.series_tag, str(c.path)))
        t0_day = min(c.raw_study_day for c in cands)
        subj_dir = PREPROC_DIR / sid
        im_bp_dir = subj_dir / "im" / body_part
        im_bp_dir.mkdir(parents=True, exist_ok=True)

        seen_stems: set[str] = set()
        timeline_events: list[dict[str, object]] = []
        for cand in cands:
            ensure_local_space(PREPROC_DIR, args.min_free_gb)
            rel_day = max(0, cand.raw_study_day - t0_day)
            acq_iso = (ANCHOR_EPOCH + timedelta(days=rel_day)).isoformat()
            stem = f"{acq_iso}_d+{rel_day:05d}_{cand.series_tag}"
            if stem in seen_stems:
                rep = 2
                while f"{stem}_r{rep}" in seen_stems:
                    rep += 1
                stem = f"{stem}_r{rep}"
            seen_stems.add(stem)

            out_nii = im_bp_dir / f"{stem}.nii.gz"
            if out_nii.is_file() and not args.overwrite:
                img = nib.load(str(out_nii))
                native_shape = [int(x) for x in img.shape[:3]]
                spacing = [round(float(z), 6) for z in img.header.get_zooms()[:3]]
                skipped += 1
            else:
                native_shape, spacing = canonicalize_to_nifti(cand.path, out_nii)
                written += 1

            timeline_events.append(
                {
                    "modality": "im",
                    "body_part": body_part,
                    "rel_path": f"im/{body_part}/{out_nii.name}",
                    "acq_date_iso": acq_iso,
                    "days_from_t0": rel_day,
                    "series_description": cand.series_tag,
                    "modality_subtype": cand.modality_subtype,
                    "session_id": cand.session_id,
                    "native_shape": native_shape,
                    "voxel_spacing_mm": spacing,
                    "source_raw_rel_path": str(cand.path.relative_to(RAW_DIR)),
                }
            )

        tl_payload = {
            "dataset": "oasis",
            "subject_id": sid,
            "t0_iso": ANCHOR_EPOCH.isoformat(),
            "num_events": len(timeline_events),
            "events": timeline_events,
        }
        tmp_tl = subj_dir / ".tmp_subject_timeline.json"
        tmp_tl.write_text(json.dumps(tl_payload, indent=2) + "\\n", encoding="utf-8")
        tmp_tl.replace(subj_dir / "subject_timeline.json")
        print(f"[2_preprocess] {sid}: {len(timeline_events)} RAS+ volume(s) -> {im_bp_dir}")

    print(f"[DONE] OASIS 2_preprocessed ready in {PREPROC_DIR} | subjects={len(subject_ids)} | written={written}, skipped={skipped}")


if __name__ == "__main__":
    main()
"""


OASIS_3_TENSORIZE = """#!/usr/bin/env python3
\"\"\"
datasets/oasis/3_tensorize.py

Strictly compiles canonical RAS+ `.nii.gz` scans from
`datasets/oasis/2_preprocessed/<subject_id>/im/<body_part>/` into resampled,
foreground-normalized PyTorch `.pt` tensors under:
    datasets/oasis/3_tensor/<subject_id>/im/<body_part>/<YYYY-MM-DD>_d+<NNNNN>_<series>.pt
\"\"\"
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mulbio.data.imaging import DEFAULT_IMAGING_BODY_PART, extract_im_body_part, normalize_body_part  # noqa: E402

COHORT_DIR = Path(__file__).resolve().parent
PREPROC_DIR = COHORT_DIR / "2_preprocessed"
TENSOR_DIR = COHORT_DIR / "3_tensor"

MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))
TIER2_NAME_RE = re.compile(
    r"^(?P<acq_iso>\\d{4}-\\d{2}-\\d{2}(?:T\\d{4})?)_d(?P<days>[+-]\\d+)_(?P<series>.+)\\.nii\\.gz$"
)


def ensure_local_space(target_dir: Path, min_free_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(f"[DISK GUARDRAIL] {free_gb:.2f} GB free in {target_dir} < {min_free_gb:.1f} GB required.")


def _rescale_affine_for_cubic_grid(affine: np.ndarray, orig_shape: tuple[int, int, int], grid_size: int) -> np.ndarray:
    scales = np.array([s / float(grid_size) for s in orig_shape], dtype=np.float32)
    out_aff = affine.astype(np.float32).copy()
    rot_zoom = out_aff[:3, :3]
    out_aff[:3, 3] = out_aff[:3, 3] + rot_zoom @ (0.5 * (scales - 1.0))
    out_aff[:3, :3] = rot_zoom * scales[None, :]
    return out_aff


def parse_tier2_metadata(
    nii_path: Path,
    subj_dir: Path,
    timeline_lookup: dict[str, dict[str, object]],
) -> tuple[str, dict[str, object]]:
    rel_key = nii_path.relative_to(subj_dir).as_posix()
    bp = normalize_body_part(extract_im_body_part(rel_key, default=DEFAULT_IMAGING_BODY_PART))
    if rel_key in timeline_lookup:
        meta = dict(timeline_lookup[rel_key])
        meta.setdefault("body_part", bp)
        return bp, meta

    m = TIER2_NAME_RE.match(nii_path.name)
    if not m:
        raise ValueError(f"Tier-2 file {nii_path} does not match `<YYYY-MM-DD>_d+<NNNNN>_<series>.nii.gz`.")
    series = m.group("series")
    low = series.lower()
    subtype = "FLAIR" if "flair" in low else ("T2w" if "t2" in low else "T1w")
    return bp, {
        "body_part": bp,
        "acq_date_iso": m.group("acq_iso"),
        "days_from_t0": int(m.group("days")),
        "series_description": series,
        "modality_subtype": subtype,
    }


def compile_nifti_to_tensor(
    nii_path: Path,
    body_part: str,
    meta: dict[str, object],
    grid_size: int,
    out_dtype: torch.dtype,
) -> dict[str, object]:
    img = nib.load(str(nii_path))
    arr = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D Tier-2 NIfTI in {nii_path}, got shape {arr.shape}.")

    orig_shape = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    rescaled_affine = _rescale_affine_for_cubic_grid(np.asarray(img.affine, dtype=np.float32), orig_shape, grid_size)

    vol = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    vol = F.interpolate(vol, size=(grid_size, grid_size, grid_size), mode="trilinear", align_corners=False).squeeze(0)

    fg_mask = vol.abs() > 1e-5
    if int(fg_mask.sum().item()) > 64:
        fg_vals = vol[fg_mask]
        vol = torch.where(fg_mask, (vol - fg_vals.mean()) / fg_vals.std().clamp(min=1e-6), torch.zeros_like(vol))
    else:
        vol = (vol - vol.mean()) / vol.std().clamp(min=1e-6)

    return {
        "volume": vol.to(dtype=out_dtype).contiguous(),
        "body_part": body_part,
        "affine": torch.from_numpy(rescaled_affine),
        "orig_shape": torch.tensor(orig_shape, dtype=torch.long),
        "voxel_spacing_mm": torch.tensor(zooms, dtype=torch.float32),
        "acq_date_iso": str(meta["acq_date_iso"]),
        "days_from_t0": torch.tensor(float(meta["days_from_t0"]), dtype=torch.float32),
        "series_description": str(meta["series_description"]),
        "modality_subtype": str(meta["modality_subtype"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile OASIS 2_preprocessed/<sid>/im/<body_part>/ into 3_tensor.")
    parser.add_argument("--body-part", default="all", help="Filter body_part (e.g., 'brain') or 'all'.")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not PREPROC_DIR.is_dir():
        raise FileNotFoundError(f"{PREPROC_DIR} not found. Run `python3 datasets/oasis/2_preprocess.py` first.")

    subject_dirs = sorted(
        d for d in PREPROC_DIR.iterdir()
        if d.is_dir() and not d.name.startswith(".") and (d / "im").is_dir()
    )
    if not subject_dirs:
        raise FileNotFoundError(f"No `<sid>/im/` directories found in {PREPROC_DIR}.")
    if args.max_subjects is not None:
        subject_dirs = subject_dirs[: args.max_subjects]

    filter_bp = None if args.body_part == "all" else normalize_body_part(args.body_part)
    out_dtype = torch.float16 if args.dtype == "float16" else torch.float32
    TENSOR_DIR.mkdir(parents=True, exist_ok=True)
    written = skipped = multi_view_visits = total_visits = 0

    for subj_dir in subject_dirs:
        sid = subj_dir.name
        nii_files = sorted(
            p for p in (subj_dir / "im").rglob("*.nii.gz")
            if p.is_file() and not p.name.startswith((".", ".tmp_"))
        )
        if not nii_files:
            continue

        timeline_lookup: dict[str, dict[str, object]] = {}
        tl_file = subj_dir / "subject_timeline.json"
        if tl_file.is_file():
            tl_data = json.loads(tl_file.read_text(encoding="utf-8"))
            for ev in tl_data.get("events", []):
                if isinstance(ev, dict) and "rel_path" in ev:
                    timeline_lookup[str(ev["rel_path"])] = ev

        visit_counts: dict[tuple[str, int], int] = {}
        subj_written = 0
        for nii_path in nii_files:
            ensure_local_space(TENSOR_DIR, args.min_free_gb)
            bp, meta = parse_tier2_metadata(nii_path, subj_dir, timeline_lookup)
            if filter_bp and bp != filter_bp:
                continue

            day_int = int(round(float(meta["days_from_t0"])))
            visit_counts[(bp, day_int)] = visit_counts.get((bp, day_int), 0) + 1

            out_im_bp_dir = TENSOR_DIR / sid / "im" / bp
            out_im_bp_dir.mkdir(parents=True, exist_ok=True)
            stem = nii_path.name[: -len(".nii.gz")]
            out_pt = out_im_bp_dir / f"{stem}.pt"
            if out_pt.is_file() and not args.overwrite:
                skipped += 1
                continue

            payload = compile_nifti_to_tensor(nii_path, bp, meta, args.grid_size, out_dtype)
            tmp_pt = out_im_bp_dir / f".tmp_{stem}.pt"
            torch.save(payload, tmp_pt)
            tmp_pt.replace(out_pt)
            written += 1
            subj_written += 1

        total_visits += len(visit_counts)
        multi_view_visits += sum(1 for count in visit_counts.values() if count >= 2)
        print(f"[3_tensorize] {sid}: {len(visit_counts)} visit bucket(s), {subj_written} new shard(s) -> {TENSOR_DIR / sid / 'im'}")

    q_frac = (multi_view_visits / total_visits) if total_visits else 0.0
    print(
        f"[DONE] OASIS 3_tensor ready in {TENSOR_DIR} | subjects={len(subject_dirs)} | "
        f"written={written}, skipped={skipped} | good-view visits={multi_view_visits}/{total_visits} (q={q_frac:.3f})"
    )


if __name__ == "__main__":
    main()
"""


def install_oasis_scripts(repo_root: Path, report: PatchReport) -> None:
    oasis_dir = repo_root / "datasets" / "oasis"
    write_python_checked(oasis_dir / "1_download.py", OASIS_1_DOWNLOAD, repo_root, report)
    write_python_checked(oasis_dir / "2_preprocess.py", OASIS_2_PREPROCESS, repo_root, report)
    write_python_checked(oasis_dir / "3_tensorize.py", OASIS_3_TENSORIZE, repo_root, report)
    legacy_raw_py = oasis_dir / "1_raw.py"
    if legacy_raw_py.is_file():
        if not report.dry_run:
            legacy_raw_py.unlink()
        report.updated_code_files.append(f"{legacy_raw_py.relative_to(repo_root)} (removed legacy script)")


# ==============================================================================
# 4. Existing Cohort Scripts, Viewers/Jobs, Configs & Tests
# ==============================================================================

_PY_PATH_DIV_IM_RE = re.compile(
    rf'(?:(?<=\s)|(?<=[\w\)\]]))/\s*(["\'])im\1'
    rf'(?!\s*/\s*(?:["\'](?:{BODY_PART_ALT})["\']|body_part\b|bp\b))'
)
_PY_PATH_CTOR_IM_RE = re.compile(
    rf'\bPath\(\s*(["\'])im\1\s*\)'
    rf'(?!\s*/\s*(?:["\'](?:{BODY_PART_ALT})["\']|body_part\b|bp\b))'
)
_PY_OS_JOIN_IM_RE = re.compile(
    rf'(os\.path\.join\([^)]*?,\s*)(["\'])im\2'
    rf'(?!\s*,\s*(?:["\'](?:{BODY_PART_ALT})["\']|body_part\b|bp\b))'
)
_STR_IM_SLASH_RE = re.compile(
    rf'(?<![A-Za-z0-9_.-])im/'
    rf'(?!(?:{BODY_PART_ALT}|\{{body_part\}}|\{{bp\}}|<body_part>)(?:/|["\'\s`)]|$))'
)


def _rewrite_brain_python_source(src: str) -> str:
    """Rewrite `<sid>/im/` directory constructions and string paths to `im/brain/`."""
    out = _PY_PATH_DIV_IM_RE.sub(r'/ \1im\1 / \1brain\1', src)
    out = _PY_PATH_CTOR_IM_RE.sub(r'Path(\1im\1) / \1brain\1', out)
    out = _PY_OS_JOIN_IM_RE.sub(r'\1\2im\2, \2brain\2', out)

    if re.search(r'^\s*MODALITY\s*=\s*["\']im["\']\s*$', out, flags=re.MULTILINE):
        out = re.sub(
            rf'/\s*MODALITY\b(?!\s*/\s*(?:["\'](?:{BODY_PART_ALT})["\']|body_part\b|bp\b))',
            '/ MODALITY / "brain"',
            out,
        )
        out = re.sub(
            rf'\{{MODALITY\}}/(?!(?:{BODY_PART_ALT}|\{{body_part\}}|\{{bp\}})/)',
            '{MODALITY}/brain/',
            out,
        )

    rewritten_lines: list[str] = []
    for line in out.splitlines(keepends=True):
        if "://" in line:
            rewritten_lines.append(line)
        else:
            rewritten_lines.append(_STR_IM_SLASH_RE.sub("im/brain/", line))
    out = "".join(rewritten_lines)

    out = out.replace("3_tensor/*/*/*.pt", "3_tensor/*/im/brain/*.pt")
    return out


def patch_cohort_and_test_scripts(repo_root: Path, report: PatchReport) -> None:
    targets: list[Path] = []
    datasets_dir = repo_root / "datasets"
    if datasets_dir.is_dir():
        for cohort_dir in sorted(p for p in datasets_dir.iterdir() if p.is_dir() and p.name != "oasis"):
            if cohort_dir.name in BRAIN_COHORTS:
                targets.extend(sorted(cohort_dir.glob("*.py")))
            else:
                for py_f in sorted(cohort_dir.glob("*.py")):
                    txt = py_f.read_text(encoding="utf-8")
                    if '/ "im"' in txt or "/ 'im'" in txt or '"im/' in txt or "'im/" in txt:
                        targets.append(py_f)

    tests_dir = repo_root / "tests"
    if tests_dir.is_dir():
        for py_f in sorted(tests_dir.rglob("*.py")):
            if py_f.name != "test_im_body_part_layout.py":
                targets.append(py_f)

    for py_path in targets:
        src = py_path.read_text(encoding="utf-8")
        new_src = _rewrite_brain_python_source(src)
        write_python_checked(py_path, new_src, repo_root, report)


def patch_utility_scripts(repo_root: Path, report: PatchReport) -> None:
    scripts_dir = repo_root / "scripts"
    if not scripts_dir.is_dir():
        return
    this_script = Path(__file__).resolve()

    for py_path in sorted(scripts_dir.rglob("*.py")):
        if py_path.resolve() == this_script:
            continue
        src = py_path.read_text(encoding="utf-8")
        out = src

        out = re.sub(r'\.glob\(\s*(["\'])\*\.(nii\.gz|nii\*|nii|pt)\1\s*\)', r'.rglob(\1*.\2\1)', out)
        out = out.replace("*/*/*.pt", "*/*/**/*.pt")
        out = out.replace("*/im/*.nii.gz", "*/im/*/*.nii.gz")
        out = out.replace("*/im/*.nii", "*/im/*/*.nii")
        out = out.replace("*/im/*.pt", "*/im/*/*.pt")

        lines: list[str] = []
        for line in out.splitlines(keepends=True):
            if "://" not in line and any(tok in line for tok in ("002_S_", "OAS", "adni", "oasis", "abide")):
                line = _STR_IM_SLASH_RE.sub("im/brain/", line)
            lines.append(line)
        out = "".join(lines)

        write_python_checked(py_path, out, repo_root, report)


def patch_configs(repo_root: Path, report: PatchReport) -> None:
    configs_dir = repo_root / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)

    trainer_txt = (repo_root / "trainer.py").read_text(encoding="utf-8") if (repo_root / "trainer.py").is_file() else ""
    supports_view_mode = 'mode == "view"' in trainer_txt or "mode == 'view'" in trainer_txt

    for cfg_path in sorted(configs_dir.glob("*.json")):
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        model_cfg = cfg.get("model", {})
        data_cfg = cfg.get("data", {})
        if isinstance(model_cfg, dict) and model_cfg.get("modality") == "im" and isinstance(data_cfg, dict):
            changed = False
            if data_cfg.get("body_part") != "brain":
                data_cfg["body_part"] = "brain"
                changed = True
            mods = data_cfg.get("modalities")
            if mods == ["im"]:
                data_cfg["modalities"] = ["im/brain"]
                changed = True
            if changed:
                write_text_if_changed(
                    cfg_path,
                    json.dumps(cfg, indent=2) + "\n",
                    repo_root,
                    report.updated_code_files,
                    report.dry_run,
                )

    oasis_cfg_path = configs_dir / "oasis_im.json"
    if not oasis_cfg_path.is_file():
        oasis_data: dict[str, Any] = {
            "dataset": "oasis",
            "body_part": "brain",
            "modalities": ["im/brain"],
            "mode": "view" if supports_view_mode else "subject",
            "index_source": "auto",
            "ratios": [0.8, 0.1, 0.1],
            "split_file": "datasets/oasis/3_tensor/splits_seed42.json",
            "max_patches": 512,
            "allow_synthetic_fallback": False,
        }
        if supports_view_mode:
            oasis_data["visit_window_days"] = 7.0
            oasis_data["sample_unit"] = "visit"
            oasis_data["crop_scale"] = [0.40, 0.90]
            oasis_data["view_mask_ratio"] = 0.15
        else:
            oasis_data["max_events_per_subject"] = 4

        oasis_cfg = {
            "model": {
                "modality": "im",
                "in_channels": 1,
                "patch_size": 16,
                "embed_dim": 256,
                "num_heads": 4,
                "depth": 4,
            },
            "data": oasis_data,
            "training": {
                "seed": 42,
                "batch_size": 2,
                "num_workers": 2,
                "lr": 0.0003,
                "weight_decay": 0.02,
                "epochs": 10,
                "mask_ratio": 0.25,
                "ema_momentum": 0.996,
            },
            "mlflow": {"enabled": True},
        }
        write_text_if_changed(
            oasis_cfg_path,
            json.dumps(oasis_cfg, indent=2) + "\n",
            repo_root,
            report.updated_code_files,
            report.dry_run,
        )


BODY_PART_UNIT_TEST = """\"\"\"Tests for `<subject_id>/im/<body_part>/` Tier-3 discovery and compound modality filtering.\"\"\"
from __future__ import annotations

from pathlib import Path
import torch

from mulbio.data.dataset import build_subject_dataset_splits
from mulbio.data.imaging import extract_im_body_part, normalize_body_part


def test_body_part_normalization_and_extraction() -> None:
    assert normalize_body_part("BRAIN") == "brain"
    assert normalize_body_part("Thorax") == "chest"
    assert extract_im_body_part("im/brain/2000-01-01_d+00000_mpr1.pt") == "brain"
    assert extract_im_body_part("002_S_0413/im/chest/2000-01-01_d+00000_cxr.pt") == "chest"
    assert extract_im_body_part("im/legacy_flat_scan.pt") == "brain"


def test_tier3_nested_im_body_part_splits(tmp_path: Path) -> None:
    for idx in range(1, 5):
        sid = f"SUBJ_{idx:03d}"
        brain_dir = tmp_path / sid / "im" / "brain"
        chest_dir = tmp_path / sid / "im" / "chest"
        brain_dir.mkdir(parents=True)
        chest_dir.mkdir(parents=True)
        torch.save(
            {"volume": torch.zeros(1, 16, 16, 16), "body_part": "brain", "days_from_t0": torch.tensor(0.0)},
            brain_dir / "2000-01-01_d+00000_t1w.pt",
        )
        torch.save(
            {"volume": torch.zeros(1, 16, 16, 16), "body_part": "chest", "days_from_t0": torch.tensor(0.0)},
            chest_dir / "2000-01-01_d+00000_cxr.pt",
        )

    splits_all, _ = build_subject_dataset_splits(
        dataset="oasis",
        tier_root=tmp_path,
        index_source="filesystem",
        ratios=(0.5, 0.25, 0.25),
        seed=42,
        modalities=["im"],
    )
    sample_sid = splits_all["train"].subjects[0]
    recs_all = splits_all["train"].subject_events[sample_sid]
    assert {r.modality for r in recs_all} == {"im"}
    assert {r.body_part for r in recs_all} == {"brain", "chest"}

    splits_brain, _ = build_subject_dataset_splits(
        dataset="oasis",
        tier_root=tmp_path,
        index_source="filesystem",
        ratios=(0.5, 0.25, 0.25),
        seed=42,
        modalities=["im/brain"],
    )
    recs_brain = splits_brain["train"].subject_events[splits_brain["train"].subjects[0]]
    assert len(recs_brain) == 1
    assert recs_brain[0].body_part == "brain"
    assert recs_brain[0].sub_modality == "im/brain"
    assert "im/brain/" in recs_brain[0].rel_path
"""


def install_body_part_unit_test(repo_root: Path, report: PatchReport) -> None:
    test_path = repo_root / "tests" / "test_im_body_part_layout.py"
    write_python_checked(test_path, BODY_PART_UNIT_TEST, repo_root, report)


# ==============================================================================
# 5. Repository-Wide README & Markdown Documentation Updates
# ==============================================================================

_MD_TREE_IM_LINE_RE = re.compile(r"^(?P<prefix>[\s│|]*(?:├──|└──|\+--|`--)\s*)im/(?P<comment>\s*(?:#.*)?)$")
_MD_NEXT_ALREADY_BP_RE = re.compile(rf"(?:├──|└──|\+--|`--)\s*(?:{BODY_PART_ALT}|<body_part>)/")


def _rewrite_markdown_content(text: str, md_path: Path) -> str:
    is_brain_cohort_doc = any(part in BRAIN_COHORTS for part in md_path.parts)
    raw_lines = text.splitlines(keepends=True)
    out_lines: list[str] = []

    for i, line in enumerate(raw_lines):
        m = _MD_TREE_IM_LINE_RE.match(line.rstrip("\r\n"))
        if m:
            next_line = raw_lines[i + 1] if (i + 1) < len(raw_lines) else ""
            if not _MD_NEXT_ALREADY_BP_RE.search(next_line):
                nl = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
                label = "im/brain/" if is_brain_cohort_doc else "im/<body_part>/"
                comment = m.group("comment")
                if not is_brain_cohort_doc and not comment.strip():
                    comment = "  # e.g., im/brain/, im/chest/"
                out_lines.append(f"{m.group('prefix')}{label}{comment}{nl}")
                continue

        if "://" in line:
            out_lines.append(line)
            continue

        if not is_brain_cohort_doc and ("<subject_id>/im/" in line or "<sid>/im/" in line):
            if not any(tok in line for tok in ("MPRAGE", "T1w", "002_S_", "OAS", "adni", "oasis", "abide")):
                line = re.sub(
                    rf"(<(?:subject_id|sid)>/)im/(?!(?:{BODY_PART_ALT}|<body_part>)/)",
                    r"\1im/<body_part>/",
                    line,
                )

        line = _STR_IM_SLASH_RE.sub("im/brain/", line)
        line = line.replace("3_tensor/*/*/*.pt", "3_tensor/*/im/brain/*.pt")
        out_lines.append(line)

    return "".join(out_lines)


def _build_datasets_root_readme() -> str:
    return "\n".join(
        [
            "# MulBio Datasets (`datasets/`)",
            "",
            "Cohort-specific acquisition, harmonization, and tensorization pipelines live strictly under `datasets/<cohort>/`, decoupled from the core `src/mulbio/` modeling package.",
            "",
            "## Three-Tier Cohort Contract",
            "",
            "Each cohort directory implements three sequential, resumable stages (except manual-portal cohorts such as ADNI LONI where `1_download.py` is omitted):",
            "",
            "1. **`1_download.py`** -> `datasets/<cohort>/1_raw/`",
            "   Mirrors untouched upstream files using credentials stored outside the repository (`~/.netrc` or `~/.config/mulbio/secrets.env` with `0600` permissions) and verifies checksum manifests.",
            "2. **`2_preprocess.py`** -> `datasets/<cohort>/2_preprocessed/<subject_id>/`",
            "   Harmonizes raw files into inspectable clinical/scientific formats (canonical RAS+ `.nii.gz`, standardized `.parquet`, cleaned notes, or phased VCF shards) and writes `subject_timeline.json` anchored to each subject's `t0_iso` (`YYYY-MM-DD_d+NNNNN_<desc>`).",
            "3. **`3_tensorize.py`** -> `datasets/<cohort>/3_tensor/<subject_id>/`",
            "   Compiles `2_preprocessed/` artifacts into `weights_only=True` PyTorch `.pt` dictionaries consumed by `trainer.py`.",
            "",
            "## Anatomical Subfolders Under `im/<body_part>/`",
            "",
            "Medical imaging across Tiers 2 and 3 is partitioned by anatomical region under `<subject_id>/im/<body_part>/` so multi-organ cohorts never mix incompatible geometries or pair cross-organ scans as same-visit JEPA views:",
            "",
            f"{FENCE}text",
            "datasets/<cohort>/",
            "├── 1_download.py",
            "├── 2_preprocess.py",
            "├── 3_tensorize.py",
            "├── 1_raw/",
            "├── 2_preprocessed/",
            "│   └── <subject_id>/",
            "│       ├── subject_timeline.json",
            "│       ├── im/",
            "│       │   └── brain/          # Canonical regions: brain, head_neck, chest, cardiac,",
            "│       │       └── *.nii.gz    # abdomen, pelvis, spine, msk, breast, retina, whole_body",
            "│       ├── ehr_tab/",
            "│       ├── ehr_txt/",
            "│       └── gen/",
            "└── 3_tensor/",
            "    └── <subject_id>/",
            "        └── im/",
            "            └── brain/",
            "                └── *.pt",
            f"{FENCE}",
            "",
            'Training configurations can target all imaging regions (`"modalities": ["im"]`) or a single anatomical specialist (`"body_part": "brain"`, `"modalities": ["im/brain"]`).',
            "",
        ]
    )


def _build_oasis_readme() -> str:
    return "\n".join(
        [
            "# OASIS Neuroimaging (`datasets/oasis/`)",
            "",
            "Three-stage pipeline for OASIS-1 (cross-sectional), OASIS-2 (longitudinal), and OASIS-3 (NITRC-IR / XNAT) brain MRI scans targeting `im/brain/`.",
            "",
            "## Pipeline Usage",
            "",
            f"{FENCE}bash",
            "# 1. Download open-access OASIS-1 Disc 1 (no login) or credentialed OASIS-3 sessions",
            "python3 datasets/oasis/1_download.py --oasis1-disc 1",
            "",
            "# 2. Harmonize Analyze/NIfTI volumes to canonical RAS+ 3D NIfTI-1 in 2_preprocessed/<sid>/im/brain/",
            "python3 datasets/oasis/2_preprocess.py --body-part brain",
            "",
            "# 3. Compile Tier-2 RAS+ NIfTIs into 128^3 foreground-normalized .pt shards in 3_tensor/<sid>/im/brain/",
            "python3 datasets/oasis/3_tensorize.py --body-part brain --grid-size 128",
            "",
            "# 4. Train Stage-1 brain ImagingJEPA",
            "python3 trainer.py configs/oasis_im.json",
            f"{FENCE}",
            "",
        ]
    )


def patch_markdown_docs(repo_root: Path, report: PatchReport) -> None:
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_WALK_DIRS and not d.startswith(".tmp_"))
        root_path = Path(root)
        for fname in sorted(files):
            if not fname.lower().endswith(".md"):
                continue
            md_path = root_path / fname
            old_txt = md_path.read_text(encoding="utf-8")
            new_txt = _rewrite_markdown_content(old_txt, md_path)
            write_text_if_changed(md_path, new_txt, repo_root, report.updated_doc_files, report.dry_run)

    ds_readme = repo_root / "datasets" / "README.md"
    if not ds_readme.is_file():
        write_text_if_changed(ds_readme, _build_datasets_root_readme(), repo_root, report.updated_doc_files, report.dry_run)

    oasis_readme = repo_root / "datasets" / "oasis" / "README.md"
    write_text_if_changed(oasis_readme, _build_oasis_readme(), repo_root, report.updated_doc_files, report.dry_run)


# ==============================================================================
# 6. Post-Patch Syntax & Runtime Verification
# ==============================================================================

def verify_migration(repo_root: Path) -> None:
    print("\n[VERIFY] Compiling modified Python modules ...")
    for py_file in [
        repo_root / "src" / "mulbio" / "data" / "imaging.py",
        repo_root / "src" / "mulbio" / "data" / "utils.py",
        repo_root / "src" / "mulbio" / "data" / "dataset.py",
        repo_root / "trainer.py",
        repo_root / "datasets" / "oasis" / "1_download.py",
        repo_root / "datasets" / "oasis" / "2_preprocess.py",
        repo_root / "datasets" / "oasis" / "3_tensorize.py",
        repo_root / "tests" / "test_im_body_part_layout.py",
    ]:
        if py_file.is_file():
            py_compile.compile(str(py_file), doraise=True)

    sys.path.insert(0, str(repo_root / "src"))
    from mulbio.data.dataset import build_subject_dataset_splits
    from mulbio.data.imaging import extract_im_body_part, normalize_body_part

    assert normalize_body_part("brain") == "brain"
    assert extract_im_body_part("im/brain/scan.pt") == "brain"

    try:
        import torch
    except ImportError:
        print("[VERIFY] PyTorch not active in current shell; syntax & helpers verified.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        for idx in range(1, 5):
            sid = f"S_{idx:03d}"
            for bp in ("brain", "chest"):
                bp_dir = tmp_root / sid / "im" / bp
                bp_dir.mkdir(parents=True)
                torch.save(
                    {"volume": torch.zeros(1, 8, 8, 8), "body_part": bp, "days_from_t0": torch.tensor(0.0)},
                    bp_dir / f"2000-01-01_d+00000_{bp}.pt",
                )
        splits, _ = build_subject_dataset_splits(
            dataset="oasis",
            tier_root=tmp_root,
            index_source="filesystem",
            ratios=(0.5, 0.25, 0.25),
            seed=42,
            modalities=["im/brain"],
        )
        tr_sid = splits["train"].subjects[0]
        evs = splits["train"].subject_events[tr_sid]
        assert len(evs) == 1 and evs[0].modality == "im" and evs[0].body_part == "brain"

    adni_t3 = repo_root / "datasets" / "adni" / "3_tensor"
    if adni_t3.is_dir() and any(adni_t3.rglob("*.pt")):
        adni_pts = sorted(adni_t3.rglob("*.pt"))
        assert all("/im/brain/" in p.as_posix() for p in adni_pts if "/im/" in p.as_posix()), (
            "Found unmigrated ADNI imaging .pt outside im/brain/!"
        )
        print(f"[VERIFY] Confirmed {len(adni_pts)} ADNI Tier-3 .pt shard(s) under im/brain/.")

    print("[VERIFY] All syntax, path-extraction, and `im/brain` split-filtering checks passed.")


def resolve_repo_root(explicit_root: Path | None) -> Path:
    if explicit_root is not None:
        root = explicit_root.resolve()
        if (root / "src" / "mulbio").is_dir():
            return root
        raise SystemExit(f"Could not locate `src/mulbio` under {root}.")

    script_path = Path(__file__).resolve()
    candidates = [
        script_path.parent,
        script_path.parents[1] if len(script_path.parents) > 1 else script_path.parent,
        Path.cwd().resolve(),
    ]
    for cand in candidates:
        if (cand / "src" / "mulbio").is_dir():
            return cand
    raise SystemExit("Could not locate `src/mulbio`. Run from `~/mulbio` or pass `--repo-root ~/mulbio`.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None, help="Path to mulbio repo root.")
    parser.add_argument("--dry-run", action="store_true", help="Preview affected files and moves without writing.")
    args = parser.parse_args()

    repo_root = resolve_repo_root(args.repo_root)
    report = PatchReport(dry_run=args.dry_run)
    migrate_on_disk_tiers(repo_root, report)
    patch_imaging_py(repo_root, report)
    patch_utils_py(repo_root, report)
    patch_dataset_py(repo_root, report)
    patch_trainer_py(repo_root, report)
    install_oasis_scripts(repo_root, report)
    patch_cohort_and_test_scripts(repo_root, report)
    patch_utility_scripts(repo_root, report)
    patch_configs(repo_root, report)
    install_body_part_unit_test(repo_root, report)
    patch_markdown_docs(repo_root, report)

    print(report.summary())
    if not args.dry_run:
        verify_migration(repo_root)


if __name__ == "__main__":
    main()
