"""The API reference has to keep showing types and parameter descriptions.

mkdocstrings renders signatures without any type annotations unless
`show_signature_annotations` is set, and runs Args/Returns together as prose
unless `docstring_section_style` is `table`. Both are off by default, so the
reference silently degrades to a list of bare names if either is dropped --
nothing fails, the pages just stop being useful.

These check the settings that carry that weight, and that the public symbols
most likely to be called from outside still describe their arguments.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MKDOCS = REPO_ROOT / "mkdocs.yml"

# Options whose absence quietly removes information from every rendered page.
REQUIRED_OPTIONS = {
    "show_signature_annotations": "true",
    "docstring_section_style": "table",
    "docstring_style": "google",
    "show_docstring_raises": "true",
    "show_docstring_returns": "true",
    "parameter_headings": "true",
}


@pytest.mark.parametrize(("option", "value"), sorted(REQUIRED_OPTIONS.items()))
def test_the_reference_keeps_rendering_detail(option: str, value: str) -> None:
    """Read as text rather than parsed YAML: pyyaml is not a test dependency and
    the assertion is about the literal setting either way."""
    text = MKDOCS.read_text(encoding="utf-8")
    assert f"{option}: {value}" in text, (
        f"mkdocs.yml no longer sets {option}: {value}; the API reference loses "
        "type annotations or parameter tables without it"
    )


def test_private_helpers_stay_out_but_dunder_protocol_stays_in() -> None:
    """`__getitem__` and `__len__` are the Dataset protocol and their return
    shapes are what a caller needs; a bare `!^_` filter would drop them."""
    text = MKDOCS.read_text(encoding="utf-8")
    assert '- "!^_[^_]"' in text, "the filter no longer keeps dunder methods"


# The surface a user calls directly. Each entry is (module, qualified name).
PUBLIC_API = [
    ("models/imaging_jepa", "ImagingJEPA"),
    ("models/imaging_jepa", "ImagingJEPA.encode"),
    ("models/imaging_jepa", "ImagingJEPA.forward_jepa"),
    ("models/ehr_jepa", "EHRJEPA"),
    ("models/ehr_jepa", "EHRJEPA.encode"),
    ("models/ehr_jepa", "EHRJEPA.forward_jepa"),
    ("models/genomic_jepa", "GenomicJEPA"),
    ("models/genomic_jepa", "GenomicJEPA.encode_windows"),
    ("models/genomic_jepa", "GenomicJEPA.forward_window_jepa"),
    ("data/ehr", "EHRSequenceDataset"),
    ("data/imaging", "VolumePatchDataset"),
    ("data/preprocessed", "PreprocessedDirectoryDataset"),
    ("data/preprocessed", "PairedMultimodalDataset"),
]


def _docstring_for(module: str, qualname: str) -> str:
    """The docstring of `qualname`, or of its `__init__` when that is where a
    class records its arguments."""
    tree = ast.parse((REPO_ROOT / "src" / "mulbio" / f"{module}.py").read_text())
    parts = qualname.split(".")
    node: ast.AST = tree
    for part in parts:
        found = None
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef | ast.FunctionDef) and child.name == part:
                found = child
                break
        assert found is not None, f"{qualname} not found in {module}"
        node = found
    own = ast.get_docstring(node) or ""
    if isinstance(node, ast.ClassDef) and "Args:" not in own:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef) and child.name == "__init__":
                return own + "\n" + (ast.get_docstring(child) or "")
    return own


@pytest.mark.parametrize(("module", "qualname"), PUBLIC_API, ids=lambda v: str(v))
def test_the_public_api_describes_its_arguments(module: str, qualname: str) -> None:
    doc = _docstring_for(module, qualname)
    assert doc.strip(), f"{qualname} has no docstring at all"
    assert "Args:" in doc, (
        f"{qualname} does not describe its arguments, so the reference renders a "
        "bare signature with no explanation of what to pass"
    )


def test_the_flat_genomic_path_still_warns_that_it_fabricates_inputs() -> None:
    """`encode` hashes positions into token ids and zeroes the functional
    vectors, which is not what a window-trained trunk was fitted on. Evaluating
    through it produced latents with almost no variance. If the warning is ever
    dropped, the next person loses days to it."""
    doc = _docstring_for("models/genomic_jepa", "GenomicJEPA.encode")
    assert "Warning:" in doc, "the flat-path warning was removed from `encode`"
    assert "encode_windows" in doc, "the warning no longer names the correct path"
