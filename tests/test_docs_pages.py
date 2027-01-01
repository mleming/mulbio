"""The documentation pages have to keep describing the code that exists.

Prose drifts silently: nothing fails when a page names a module that moved or a
script that was deleted, and the published quickstart on this project's front
page had been calling `CensoredSurvivalHead` as a top-level `mulbio` export --
which it is not, so the very first code a reader copies raised `ImportError`.

These check the claims a reader would act on: that the quickstart imports
resolve, that every script in `scripts/` is documented and every documented
script exists, and that the pages do not point at the retired root `trainer.py`.
They deliberately do not check prose, only things with a machine-checkable
referent.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS = REPO_ROOT / "docs"
SCRIPTS_README = REPO_ROOT / "scripts" / "README.md"


def _code_blocks(path: Path, lang: str) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return re.findall(rf"```{lang}\n(.*?)```", text, re.S)


def test_the_quickstart_imports_resolve() -> None:
    """Every `from mulbio... import X` on the front page must name something that
    is actually exported from where the page says it is."""
    import importlib

    blocks = _code_blocks(DOCS / "index.md", "python")
    assert blocks, "no python blocks found in index.md"
    checked = 0
    for block in blocks:
        for node in ast.parse(block).body:
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if not node.module.startswith("mulbio"):
                continue
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), (
                    f"docs/index.md imports {alias.name!r} from {node.module!r}, "
                    "which does not export it"
                )
                checked += 1
    assert checked >= 3, f"only {checked} documented imports were checked"


def test_the_quickstart_calls_name_real_methods() -> None:
    """Parsed from the page, not a hand-kept list: a method renamed in the code
    and left stale in the docs has to fail here, and a hardcoded list cannot do
    that because it never reads the page.
    """
    import importlib

    blocks = _code_blocks(DOCS / "index.md", "python")
    # Map the names the page binds to the classes it imported them from.
    bound: dict[str, object] = {}
    for block in blocks:
        for node in ast.parse(block).body:
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("mulbio")
            ):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    bound[alias.asname or alias.name] = getattr(module, alias.name, None)

    # Track `x = SomeClass(...)` so `x.method(...)` can be resolved back to it.
    instances: dict[str, object] = {}
    checked = 0
    for block in blocks:
        tree = ast.parse(block)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id in bound
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                instances[node.targets[0].id] = bound[node.value.func.id]
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
            ):
                owner = instances.get(node.func.value.id)
                if owner is None:
                    continue
                assert hasattr(owner, node.func.attr), (
                    f"docs/index.md calls {owner.__name__}.{node.func.attr}(), "
                    "which no longer exists"
                )
                checked += 1
    assert checked >= 4, f"only {checked} documented method calls were resolved"


def test_every_script_is_documented() -> None:
    """A script nobody documents is a script nobody finds."""
    readme = SCRIPTS_README.read_text(encoding="utf-8")
    missing = [p.name for p in sorted((REPO_ROOT / "scripts").glob("*.py")) if p.name not in readme]
    assert not missing, f"scripts/README.md does not mention: {missing}"


def test_the_scripts_readme_names_no_script_that_was_deleted() -> None:
    """The inverse drift: prose outliving the file it describes."""
    readme = SCRIPTS_README.read_text(encoding="utf-8")
    named = {
        m
        for m in re.findall(r"`?scripts/([a-z_]+\.py)`?", readme)
        if not m.startswith(("1_", "2_", "3_"))
    }
    gone = sorted(n for n in named if not (REPO_ROOT / "scripts" / n).is_file())
    assert not gone, f"scripts/README.md documents scripts that no longer exist: {gone}"


@pytest.mark.parametrize("page", sorted(p.name for p in DOCS.glob("*.md")), ids=lambda n: str(n))
def test_no_page_points_at_the_retired_root_trainer(page: str) -> None:
    """`trainer.py` moved into the package and the root path was dropped, so any
    `python trainer.py` in the docs is a command that now fails."""
    text = (DOCS / page).read_text(encoding="utf-8")
    assert "python trainer.py" not in text and "python3 trainer.py" not in text, (
        f"docs/{page} still tells the reader to run the retired root trainer.py; "
        "it is `mulbio-train` or `python -m mulbio.training.trainer`"
    )


def test_every_documented_tier_directory_is_the_real_layout() -> None:
    """The tier names are a contract the ETL scripts enforce; if the page drifts
    from `mulbio.data.utils.VALID_TIERS` it is describing a layout that does not
    exist."""
    from mulbio.data.utils import VALID_TIERS

    text = (DOCS / "datasets.md").read_text(encoding="utf-8")
    for tier in VALID_TIERS:
        assert f"`{tier}/`" in text, f"datasets.md does not document the {tier!r} tier"


def test_the_nav_lists_every_page() -> None:
    """A page outside the nav is built but unreachable -- which is how
    `benchmarks.md` sat unlinked."""
    nav = (REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    orphans = [p.name for p in sorted(DOCS.glob("*.md")) if p.name not in nav]
    assert not orphans, f"pages exist but are not in the mkdocs nav: {orphans}"
