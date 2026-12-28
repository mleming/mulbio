"""The Pages deploy job runs `--validate-only` without torch or matplotlib installed.

That step only reads JSON and checks files exist, so it must not need the render stack.
It has broken twice: once on a module-level `import matplotlib`, and once on a
`@torch.no_grad()` decorator, which is evaluated at import time even though the import
itself is lazy. These tests cover both the structural rule and the actual behaviour.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "build_pages_assets.py"

#: Names bound inside the optional-import try block in build_pages_assets.py.
LAZY_NAMES = {
    "torch", "np", "plt", "matplotlib", "F",
    "ImagingLatentCVAE", "EHRJEPA", "ModalityFusionBlock", "GenomicJEPA",
    "ImagingJEPA", "SharedLatentSpace", "CensoredSurvivalHead",
    "crossmodal_probe_matrix", "linear_probe", "psnr", "ssim",
    "concordance_index", "brier_score", "calibration_curve",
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
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT), timeout=300,
    )


def test_validate_only_succeeds_without_torch_or_matplotlib(blocked_stack: Path) -> None:
    result = _run(["--validate-only"], blocked_stack)
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "VALID" in result.stdout


def test_rendering_without_the_stack_fails_cleanly(blocked_stack: Path, tmp_path: Path) -> None:
    """A missing render stack should be a named error, not a traceback."""
    result = _run(["--out", str(tmp_path / "out")], blocked_stack)
    assert result.returncode == 2, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "pages" in result.stderr.lower()
    assert "Traceback" not in result.stderr
