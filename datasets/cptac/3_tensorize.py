#!/usr/bin/env python3
"""Step 3 (`2_preprocessed` -> `3_tensor`) via `mulbio.data.tensorize`."""
from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
for _p in (SRC_DIR, REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mulbio.data.tensorize import run_tensorize_cli  # noqa: E402

DATASET_NAME = Path(__file__).resolve().parent.name


def main(argv: list[str] | None = None) -> int:
    return run_tensorize_cli(DATASET_NAME, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
