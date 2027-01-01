"""CI must keep checking every directory of Python that it is supposed to check.

The failure this guards is silent. `scripts/` sat outside both `ruff` and `mypy`
for the life of the project -- 10,145 lines, including a 3,668-line job launcher
and the Hugging Face uploader -- and nothing anywhere said so. Type-checking it
for the first time turned up a call that passed a `str` to a function expecting
an exception (swallowing every HTTP status the Hub returned), a provenance field
declared `dict[str, int]` that only ever held a list, and a call to a
`huggingface_hub` method that no longer exists.

A directory can be dropped from a CI command in a one-word edit. Nothing else in
the suite would notice, so this test reads the workflow and checks the scope
itself.

The exclusions below are deliberate and must stay justified. Deleting an entry
here without widening CI is the regression this test exists to catch.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"

# Top-level directories holding Python that CI deliberately does not check, each
# with the reason. An entry is a debt, not a decision to forget.
RUFF_EXCLUDED: dict[str, str] = {}
MYPY_EXCLUDED: dict[str, str] = {
    "tests": "test bodies are deliberately loose about types.",
    "cloud_api": "ruff-only so far; never been type-checked.",
}


def _ci_text() -> str:
    assert CI_WORKFLOW.is_file(), f"missing CI workflow at {CI_WORKFLOW}"
    return CI_WORKFLOW.read_text(encoding="utf-8")


def _command_targets(tool: str) -> set[str]:
    """Top-level directory names `tool` is pointed at anywhere in the CI workflow.

    Two shapes count, because `datasets/` cannot be passed to mypy as a path: every
    cohort holds a `1_download.py`, so one invocation maps many files onto the same
    module name and silently skips all but one. CI therefore drives that tree with
    `find ... | xargs -n1 mypy`, and this reads both forms.

    Args:
        tool: The command as it appears in the workflow, e.g. `ruff check` or
            `mypy`.

    Returns:
        The first path segment of every path-looking argument, so `src/mulbio`
        and `src/` both report as `src`.
    """
    targets: set[str] = set()
    steps = 0
    for match in re.finditer(r"^\s*run:\s*(?P<cmd>.+)$", _ci_text(), re.MULTILINE):
        cmd = match.group("cmd")
        if not re.search(rf"(?:^|[|\s]){re.escape(tool)}(?:\s|$)", cmd):
            continue
        steps += 1
        found = re.match(r"find\s+(?P<root>\S+)", cmd)
        if found is not None:
            targets.add(found.group("root").strip("/").split("/")[0])
            continue
        args = re.search(rf"\b{re.escape(tool)}\s+(?P<args>.+)$", cmd)
        if args is None:
            continue
        for arg in args.group("args").split():
            if arg.startswith("-"):
                continue
            targets.add(arg.strip("/").split("/")[0])
    assert steps, f"no CI step runs `{tool}` in {CI_WORKFLOW.name}"
    return targets


def _top_level_python_dirs() -> set[str]:
    """Every top-level directory that contains at least one `.py` file."""
    found = set()
    for child in REPO_ROOT.iterdir():
        if not child.is_dir() or child.name.startswith("."):
            continue
        if next(child.rglob("*.py"), None) is not None:
            found.add(child.name)
    return found


@pytest.mark.parametrize(
    ("tool", "excluded"),
    [("ruff check", RUFF_EXCLUDED), ("mypy", MYPY_EXCLUDED)],
    ids=["ruff", "mypy"],
)
def test_ci_checks_every_python_directory(tool: str, excluded: dict[str, str]) -> None:
    """Scope is derived from the filesystem, never from a list written here.

    A hardcoded list is how the last coverage guard in this repo certified its own
    blind spot: it enumerated the modules it knew about and reported full coverage
    while `trainer.py` sat outside the enumeration. So the expected set is read off
    the repository, and anything absent must be excused above by name.
    """
    expected = _top_level_python_dirs() - set(excluded)
    actual = _command_targets(tool)
    missing = sorted(expected - actual)
    assert not missing, (
        f"these directories hold Python that `{tool}` does not check: "
        + ", ".join(missing)
        + ". Add them to the CI step, or record why not in this file."
    )


@pytest.mark.parametrize(
    ("tool", "excluded"),
    [("ruff check", RUFF_EXCLUDED), ("mypy", MYPY_EXCLUDED)],
    ids=["ruff", "mypy"],
)
def test_exclusions_are_real_directories(tool: str, excluded: dict[str, str]) -> None:
    """An exclusion for a directory that no longer exists is stale permission.

    Left in place it silently excuses a future directory that happens to reuse the
    name.
    """
    stale = sorted(name for name in excluded if not (REPO_ROOT / name).is_dir())
    assert not stale, (
        f"`{tool}` exclusions name directories that do not exist: "
        + ", ".join(stale)
        + ". Remove them."
    )


@pytest.mark.parametrize(
    ("tool", "excluded"),
    [("ruff check", RUFF_EXCLUDED), ("mypy", MYPY_EXCLUDED)],
    ids=["ruff", "mypy"],
)
def test_excluded_directories_are_not_also_checked(
    tool: str, excluded: dict[str, str]
) -> None:
    """If CI started checking an excluded directory, the debt entry is the stale one.

    Without this, an exclusion would sit in the file forever, suggesting a gap that
    has actually been closed.
    """
    both = sorted(set(excluded) & _command_targets(tool))
    assert not both, (
        f"`{tool}` now checks these, so their exclusions are obsolete: "
        + ", ".join(both)
        + ". Delete the entries."
    )


def test_scripts_is_checked_by_both_tools() -> None:
    """An explicit floor for the directory this test was written for.

    The derived check above would pass if `scripts/` were added to `RUFF_EXCLUDED`
    and `MYPY_EXCLUDED` instead of to CI. That is exactly the move this guards.
    """
    for tool in ("ruff check", "mypy"):
        assert "scripts" in _command_targets(tool), (
            f"`scripts/` must stay in the CI `{tool}` step: it holds the job "
            "launcher, the Hub uploader and the Stage-3 trainers."
        )
