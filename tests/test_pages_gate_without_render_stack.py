"""Stage 5 must run on the standard library alone.

It once needed torch, numpy and matplotlib because it trained a model and plotted the
result; the deploy job could therefore only run `--validate-only`, and that gate broke
twice on imports evaluated before the lazy block (a module-level `import matplotlib`,
then a `@torch.no_grad()` decorator).

Since measurement moved to `run_stage4_eval.py`, stage 5 reads JSON and writes JSON.
These tests pin the stronger property that replaced the old one: not that a missing
render stack fails politely, but that a full render succeeds without it.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "build_pages_assets.py"

#: Names that must no longer appear at module scope in build_pages_assets.py at all.
LAZY_NAMES = {
    "torch",
    "np",
    "plt",
    "matplotlib",
    "F",
    "ImagingLatentCVAE",
    "EHRJEPA",
    "ModalityFusionBlock",
    "GenomicJEPA",
    "ImagingJEPA",
    "SharedLatentSpace",
    "CensoredSurvivalHead",
    "crossmodal_probe_matrix",
    "linear_probe",
    "psnr",
    "ssim",
    "concordance_index",
    "brier_score",
    "calibration_curve",
    "expected_calibration_error",
}


def _import_time_uses() -> list[tuple[int, str]]:
    """Top-level expressions and decorators referencing a lazily imported name."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    found: list[tuple[int, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Try)):
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Only decorators and argument defaults run at import; bodies do not.
            targets: list[ast.AST] = list(node.decorator_list)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                targets += [d for d in node.args.defaults if d is not None]
                targets += [d for d in node.args.kw_defaults if d is not None]
        else:
            targets = [node]
        for target in targets:
            for sub in ast.walk(target):
                if isinstance(sub, ast.Name) and sub.id in LAZY_NAMES:
                    found.append((sub.lineno, sub.id))
    return sorted(set(found))


def test_no_import_time_use_of_the_lazy_render_stack() -> None:
    offenders = _import_time_uses()
    assert not offenders, (
        "build_pages_assets.py uses lazily imported names at import time, which breaks "
        f"--validate-only where the render stack is absent: {offenders}. "
        "Move decorators such as @torch.no_grad() into the function body."
    )


@pytest.fixture()
def blocked_stack(tmp_path: Path) -> Path:
    """A PYTHONPATH entry that makes torch and matplotlib unimportable."""
    for name in ("torch", "matplotlib"):
        (tmp_path / f"{name}.py").write_text(
            f"raise ImportError(\"No module named '{name}'\")\n", encoding="utf-8"
        )
    return tmp_path


def _run(args: list[str], blocked: Path) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(blocked),
        "PYTHONPATH": str(blocked),
    }
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
        timeout=300,
    )


def test_validate_only_succeeds_without_torch_or_matplotlib(
    blocked_stack: Path,
) -> None:
    result = _run(["--validate-only"], blocked_stack)
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "VALID" in result.stdout


def test_a_full_render_succeeds_without_torch_or_matplotlib(
    blocked_stack: Path, tmp_path: Path
) -> None:
    """Not merely the gate: the whole render runs with the stack absent.

    This is the observable half of the stage 4/5 split. Stage 5 has no model to load and
    no tensor to read, so the deploy job can build the site itself rather than only
    checking one somebody else built.
    """
    import json

    results = tmp_path / "results" / "m1"
    results.mkdir(parents=True)
    (results / "stage4_evaluation.json").write_text(
        json.dumps(
            {
                "source": "tier3_real",
                "probe_space": "fused",
                "probes": {"fused": {}},
                "availability": {"n_test": 7},
                "unavailable": {},
            }
        ),
        encoding="utf-8",
    )
    (results / "index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "model_id": "m1",
                "model_label": "M1",
                "source": "tier3_real",
                "generated_at": "2026-01-01T00:00:00+00:00",
                "batteries": {"stage4_evaluation": "stage4_evaluation.json"},
                "cohort": {"n_subjects": 9, "n_test": 7},
                "provenance": {"cohorts": {"adni": 9}},
                "checkpoints": {},
            }
        ),
        encoding="utf-8",
    )
    result = _run(
        ["--results", str(results), "--out", str(tmp_path / "web"), "--model-id", "m1"],
        blocked_stack,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "manifest validated" in result.stdout
    assert (tmp_path / "web" / "models" / "m1" / "manifest.json").is_file()


def test_rendering_without_a_results_folder_is_refused(
    blocked_stack: Path, tmp_path: Path
) -> None:
    """Stage 5 has nothing to fall back to, and must say so rather than invent one."""
    result = _run(["--out", str(tmp_path / "out")], blocked_stack)
    assert result.returncode == 2, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "--results is required" in result.stderr
    assert "Traceback" not in result.stderr


def test_importing_mulbio_does_not_drag_in_torch() -> None:
    """
    `--validate-only` must run on the standard library alone, and it reaches
    `mulbio._env` for the install hint. If the package's __init__ imports its
    torch-backed exports eagerly, that gate stops working and `mulbio --help` pays
    for a torch import before printing anything.
    """
    # Force the repo under test onto the path. Without this the subprocess imports
    # whichever mulbio happens to be pip-installed in the environment, so the test
    # silently reports on a different checkout than the one being tested.
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r})\n"
        "import mulbio\n"
        "assert 'torch' not in sys.modules, 'importing mulbio pulled in torch'\n"
        "from mulbio._env import install_hint\n"
        "assert install_hint('mulbio[imaging]')\n"
        "assert mulbio.EHRJEPA is not None\n"  # lazy export still resolves
        "print('OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    assert (
        "OK" in result.stdout
    ), f"stdout={result.stdout}\nstderr={result.stderr[-1500:]}"


def test_install_hint_routes_around_pep_668() -> None:
    """On an externally managed interpreter a bare `pip install` cannot succeed."""
    import sysconfig

    from mulbio._env import install_hint

    real_prefix, real_base, real_get = sys.prefix, sys.base_prefix, sysconfig.get_path
    marked = Path(tempfile.mkdtemp())
    (marked / "EXTERNALLY-MANAGED").write_text("")
    try:
        sys.prefix = sys.base_prefix = "/usr"
        sysconfig.get_path = lambda n, *a, **k: (  # type: ignore[assignment]
            str(marked) if n == "stdlib" else real_get(n, *a, **k)
        )
        managed = install_hint("mulbio[imaging]")
        assert "python3 -m venv" in managed
        assert "externally managed" in managed

        sys.prefix = "/tmp/venv"  # now inside a venv
        assert (
            install_hint("mulbio[imaging]").strip() == 'pip install "mulbio[imaging]"'
        )
    finally:
        sys.prefix, sys.base_prefix, sysconfig.get_path = (
            real_prefix,
            real_base,
            real_get,
        )


def test_extras_spec_is_quoted_for_the_shell() -> None:
    """Unquoted brackets are glob characters in zsh, which is macOS's default shell."""
    from mulbio._env import install_hint

    assert '"mulbio[imaging]"' in install_hint("mulbio[imaging]")
    assert install_hint('-e ".[pages]"').strip() == 'pip install -e ".[pages]"'
