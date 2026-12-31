"""Entry point for the `mulbio-submit` detached job launcher and status tracker."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path


def _resolve_launcher_script() -> Path:
    here = Path(__file__).resolve()
    candidates = (
        here.parents[2] / "scripts" / "submit_job.py",
        Path.cwd().resolve() / "scripts" / "submit_job.py",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "mulbio-submit must be run from a MulBio source checkout containing "
        "`scripts/submit_job.py` (with `datasets/`, `configs/`, and `logs/`)."
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Invoke the `mulbio-submit` interactive job launcher."""
    try:
        script_path = _resolve_launcher_script()
    except FileNotFoundError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2

    spec = importlib.util.spec_from_file_location("_mulbio_submit_job", script_path)
    if spec is None or spec.loader is None:
        print(f"Error: could not load {script_path}", file=sys.stderr)
        return 2
    module = importlib.util.module_from_spec(spec)
    sys.modules["_mulbio_submit_job"] = module
    spec.loader.exec_module(module)
    return int(module.main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
