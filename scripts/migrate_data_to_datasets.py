#!/usr/bin/env python3
"""
scripts/migrate_data_to_datasets.py

1. Moves Python library modules from ./data/*.py into ./src/mulbio/data/
   (merging any exports from ./data/__init__.py and deleting it so ./datasets
   is not a Python package).
2. Adjusts Path(__file__) parent depth in moved modules (depth 1 -> depth 3).
3. Rewrites `from data.<mod>` / `import data.<mod>` -> `mulbio.data.<mod>` and
   updates `REPO_ROOT / "data"` & `"data/<cohort_or_tier>"` paths across .py files,
   configs/*.json, and .gitignore.
4. Atomically renames ./data -> ./datasets.

Usage:
    python3 scripts/migrate_data_to_datasets.py --dry-run
    python3 scripts/migrate_data_to_datasets.py --apply
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
from pathlib import Path
import re
import shutil
import sys

SKIP_DIRS: set[str] = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "1_raw",
    "2_preprocessed",
    "3_tensor",
    "raw",
    "checkpoints",
    "logs",
    "mlruns",
    "site",
    "dist",
    "build",
}
TIER_DIR_RE = re.compile(r"^[0-9]+_")


def adjust_moved_module_file_anchors(text: str) -> str:
    """
    Update Path(__file__) anchors for modules moving from `<repo>/data/<m>.py`
    (depth 1) to `<repo>/src/mulbio/data/<m>.py` (depth 3), pointing former
    `<repo>/data` anchors at `<repo>/datasets`.
    """
    # `<repo>` anchors: .parent.parent or .parents[1] -> .parents[3]
    text = re.sub(
        r"Path\(__file__\)(?:\.resolve\(\))?\.parent\.parent(?![s.])",
        "Path(__file__).resolve().parents[3]",
        text,
    )
    text = re.sub(
        r"Path\(__file__\)(?:\.resolve\(\))?\.parents\[1\]",
        "Path(__file__).resolve().parents[3]",
        text,
    )
    # `<repo>/data` anchors: .parent or .parents[0] -> (parents[3] / "datasets")
    text = re.sub(
        r"Path\(__file__\)(?:\.resolve\(\))?\.parent(?![s.])",
        '(Path(__file__).resolve().parents[3] / "datasets")',
        text,
    )
    text = re.sub(
        r"Path\(__file__\)(?:\.resolve\(\))?\.parents\[0\]",
        '(Path(__file__).resolve().parents[3] / "datasets")',
        text,
    )
    return text


def rewrite_python_source(text: str, moved_stems: tuple[str, ...], *, is_moved_module: bool = False) -> str:
    """Rewrite `data.<mod>` imports and top-level `data/` path references."""
    out = adjust_moved_module_file_anchors(text) if is_moved_module else text

    if moved_stems:
        mods_alt = "|".join(re.escape(m) for m in moved_stems)
        # `from data.utils import ...` -> `from mulbio.data.utils import ...`
        out = re.sub(
            rf"^(\s*from\s+)data\.({mods_alt})\b",
            r"\1mulbio.data.\2",
            out,
            flags=re.MULTILINE,
        )
        # `import data.utils` -> `import mulbio.data.utils`
        out = re.sub(
            rf"^(\s*import\s+)data\.({mods_alt})\b",
            r"\1mulbio.data.\2",
            out,
            flags=re.MULTILINE,
        )
        # `from data import utils, collate` -> `from mulbio.data import utils, collate`
        out = re.sub(
            rf"^(\s*from\s+)data(\s+import\s+(?:{mods_alt})\b)",
            r"\1mulbio.data\2",
            out,
            flags=re.MULTILINE,
        )

    # `REPO_ROOT / "data"` (or PROJECT_ROOT / ROOT_DIR / BASE_DIR) -> `... / "datasets"`
    out = re.sub(
        r'(\b(?:REPO_ROOT|PROJECT_ROOT|ROOT_DIR|ROOT|BASE_DIR|WORKSPACE_ROOT)\s*/\s*)(["\'])data\2',
        r"\1\2datasets\2",
        out,
    )
    # `Path(__file__).resolve().parent.parent / "data"` in scripts/*.py -> `... / "datasets"`
    out = re.sub(
        r'(Path\(__file__\)(?:\.resolve\(\))?(?:\.parent\.parent|\.parents\[\d+\])\s*/\s*)(["\'])data\2',
        r"\1\2datasets\2",
        out,
    )
    # `Path("data")` -> `Path("datasets")`
    out = re.sub(
        r'\bPath\(\s*(["\'])data\1\s*\)',
        r"Path(\1datasets\1)",
        out,
    )
    # String / f-string dataset paths: `"data/adni/..."`, `"data/preprocessed"`, `f"data/{ds}/3_tensor"`
    out = re.sub(
        r'((?:^|[^A-Za-z0-9_/.-])f?["\'])data/(preprocessed|raw|adni|mimic_iv|mimic|1000_genomes|abide|eicu|oasis|\{[^"\']+\}|<[^>]+>)',
        r"\1datasets/\2",
        out,
    )
    return out


def iter_repo_python_files(repo_root: Path, old_data_dir: Path) -> list[Path]:
    """Collect .py files across the repo while pruning heavy dataset tiers."""
    py_files: list[Path] = []
    for root, dirs, files in os.walk(repo_root):
        root_path = Path(root)

        # Prune heavy/irrelevant directories in-place
        pruned: list[str] = []
        for d in dirs:
            if d in SKIP_DIRS or TIER_DIR_RE.match(d):
                continue
            # Cap recursion inside ./data (or ./datasets) to depth <= 2 (`data/<cohort>/*.py`)
            try:
                rel_to_data = (root_path / d).relative_to(old_data_dir)
                if len(rel_to_data.parts) > 2:
                    continue
            except ValueError:
                pass
            pruned.append(d)
        dirs[:] = sorted(pruned)

        for fname in sorted(files):
            if fname.endswith(".py"):
                py_files.append(root_path / fname)
    return py_files


def rewrite_json_obj(obj: object) -> object:
    """Recursively replace leading `'data/'` path strings in JSON config values."""
    if isinstance(obj, dict):
        return {k: rewrite_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rewrite_json_obj(v) for v in obj]
    if isinstance(obj, str) and (obj == "data" or obj.startswith("data/")):
        return "datasets" + obj[4:]
    return obj


def update_gitignore(gitignore_path: Path, apply: bool) -> bool:
    if not gitignore_path.is_file():
        return False
    orig = gitignore_path.read_text(encoding="utf-8")
    updated = re.sub(r"^(\s*/?)data(/|\*|$)", r"\1datasets\2", orig, flags=re.MULTILINE)

    guard_rule = "/datasets/*/[0-9]_*/"
    if "datasets" not in updated:
        updated = updated.rstrip() + f"\n\n# Cohort data tiers\n{guard_rule}\n/datasets/raw/\n"

    if updated != orig:
        print(f"[gitignore] {'Updated' if apply else 'Would update'} {gitignore_path.name}")
        if apply:
            gitignore_path.write_text(updated, encoding="utf-8")
        return True
    return False


def preview_diff(label: str, before: str, after: str, max_lines: int = 24) -> None:
    diff = list(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
            lineterm="",
            n=1,
        )
    )
    if not diff:
        return
    shown = diff[:max_lines]
    for line in shown:
        print(f"    {line}")
    if len(diff) > max_lines:
        print(f"    ... ({len(diff) - max_lines} more diff lines)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Move data/*.py -> src/mulbio/data/ and rename data/ -> datasets/.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd(), help="Path to mulbio repository root.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview moves and edits without writing (default).")
    mode.add_argument("--apply", action="store_true", help="Execute file moves, rewrites, and directory rename.")
    args = parser.parse_args()

    apply = bool(args.apply)
    repo_root = args.repo_root.resolve()
    old_data_dir = repo_root / "data"
    new_datasets_dir = repo_root / "datasets"
    pkg_data_dir = repo_root / "src" / "mulbio" / "data"

    if not pkg_data_dir.is_dir():
        print(f"ERROR: Expected package directory not found: {pkg_data_dir}", file=sys.stderr)
        return 1
    if not old_data_dir.exists():
        print(f"ERROR: Source directory not found: {old_data_dir}", file=sys.stderr)
        return 1
    if new_datasets_dir.exists():
        print(f"ERROR: Target directory already exists: {new_datasets_dir}", file=sys.stderr)
        return 1
    if old_data_dir.is_mount():
        print(
            f"ERROR: {old_data_dir} is an active filesystem mountpoint. Unmount/remount at "
            f"{new_datasets_dir} (or symlink) rather than calling os.rename.",
            file=sys.stderr,
        )
        return 1

    banner = "APPLYING MIGRATION" if apply else "DRY RUN (pass --apply to execute)"
    print(f"=== {banner} in {repo_root} ===")

    top_py = sorted(old_data_dir.glob("*.py"))
    init_py = old_data_dir / "__init__.py"
    modules_to_move = [p for p in top_py if p.name != "__init__.py"]
    moved_stems = tuple(sorted(p.stem for p in modules_to_move))

    # Check for target filename collisions before mutating anything
    collisions = [p.name for p in modules_to_move if (pkg_data_dir / p.name).exists()]
    if collisions:
        print(f"ERROR: Target files already exist in {pkg_data_dir}: {collisions}", file=sys.stderr)
        return 1

    # 1. Move & rewrite top-level ./data/*.py -> ./src/mulbio/data/*.py
    for src_mod in modules_to_move:
        dst_mod = pkg_data_dir / src_mod.name
        orig_text = src_mod.read_text(encoding="utf-8")
        new_text = rewrite_python_source(orig_text, moved_stems, is_moved_module=True)
        print(f"[move] {src_mod.relative_to(repo_root)} -> {dst_mod.relative_to(repo_root)}")
        if new_text != orig_text:
            preview_diff(str(dst_mod.relative_to(repo_root)), orig_text, new_text)
        if apply:
            dst_mod.write_text(new_text, encoding="utf-8")
            src_mod.unlink()

    # 2. Merge non-duplicate exports from data/__init__.py into src/mulbio/data/__init__.py & delete data/__init__.py
    if init_py.is_file():
        old_init = rewrite_python_source(init_py.read_text(encoding="utf-8"), moved_stems, is_moved_module=True)
        pkg_init_path = pkg_data_dir / "__init__.py"
        pkg_init = pkg_init_path.read_text(encoding="utf-8") if pkg_init_path.is_file() else ""
        meaningful_lines = [
            ln for ln in old_init.splitlines() if ln.strip() and not ln.strip().startswith("#")
        ]
        missing_lines = [ln for ln in meaningful_lines if ln.strip() not in pkg_init]
        if missing_lines:
            merged_init = pkg_init.rstrip() + "\n\n# Tier-3 longitudinal data exports\n" + "\n".join(missing_lines) + "\n"
            print(f"[merge] {init_py.relative_to(repo_root)} -> {pkg_init_path.relative_to(repo_root)} (+{len(missing_lines)} lines)")
            if apply:
                pkg_init_path.write_text(merged_init, encoding="utf-8")
        print(f"[remove] {init_py.relative_to(repo_root)} (keep ./datasets non-package)")
        if apply:
            init_py.unlink()
            shutil.rmtree(old_data_dir / "__pycache__", ignore_errors=True)

    # 3. Rewrite imports & paths across remaining repo Python files
    moved_set = set(top_py)
    for py_path in iter_repo_python_files(repo_root, old_data_dir):
        if py_path in moved_set or py_path.resolve() == Path(__file__).resolve():
            continue
        orig_text = py_path.read_text(encoding="utf-8")
        new_text = rewrite_python_source(orig_text, moved_stems, is_moved_module=False)
        if new_text != orig_text:
            rel = py_path.relative_to(repo_root)
            print(f"[edit py] {rel}")
            preview_diff(str(rel), orig_text, new_text, max_lines=12)
            if apply:
                py_path.write_text(new_text, encoding="utf-8")

    # 4. Update configs/*.json path strings ("data/..." -> "datasets/...")
    configs_dir = repo_root / "configs"
    if configs_dir.is_dir():
        for cfg_path in sorted(configs_dir.glob("*.json")):
            try:
                raw_cfg = cfg_path.read_text(encoding="utf-8")
                parsed = json.loads(raw_cfg)
            except Exception as exc:
                print(f"[warn] Skipping malformed JSON {cfg_path.name}: {exc}")
                continue
            rewritten = rewrite_json_obj(parsed)
            new_cfg = json.dumps(rewritten, indent=2) + "\n"
            if rewritten != parsed:
                rel = cfg_path.relative_to(repo_root)
                print(f"[edit json] {rel}")
                preview_diff(str(rel), raw_cfg, new_cfg, max_lines=10)
                if apply:
                    cfg_path.write_text(new_cfg, encoding="utf-8")

    # 5. Update .gitignore
    update_gitignore(repo_root / ".gitignore", apply=apply)

    # 6. Atomic directory rename ./data -> ./datasets
    print(f"[rename] {old_data_dir.relative_to(repo_root)}/ -> {new_datasets_dir.relative_to(repo_root)}/")
    if apply:
        old_data_dir.rename(new_datasets_dir)
        print("\nMigration complete. Run `pip install -e . --no-deps` so `mulbio.data.*` resolves everywhere.")
    else:
        print("\nDry run finished. Review the diffs above, then re-run with `--apply`.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())