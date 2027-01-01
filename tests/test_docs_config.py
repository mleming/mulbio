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
import re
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
    ("data/imaging", "normalize_body_part"),
    ("data/imaging", "extract_im_body_part"),
    ("hub", "parse_cadd_hf_spec"),
    ("hub", "download_cadd_from_hf"),
    ("hub", "upload_cadd_to_hf"),
    ("models/genomic_jepa", "TypedSetTokenEmbedder.forward"),
    ("models/genomic_jepa", "WindowSetPooler.forward"),
    ("models/heads", "PhenotypeProbeHead.forward"),
]


def _documented_modules() -> list[str]:
    """Module paths the API reference actually renders, read from its own pages.

    Derived rather than hand-listed: a hardcoded list silently excluded
    `mulbio.training.trainer` when the trainer moved into the package, so the
    coverage check reported a clean sweep while the largest module in the
    project was neither rendered nor audited. Reading the `:::` directives means
    the check and the published reference cannot disagree.
    """
    found: list[str] = []
    for page in sorted((REPO_ROOT / "docs" / "api").glob("*.md")):
        for dotted in re.findall(r"^::: (\S+)", page.read_text(encoding="utf-8"), re.M):
            if dotted.startswith("mulbio."):
                found.append(dotted[len("mulbio.") :].replace(".", "/"))
    return sorted(set(found))


def _has_args_section(doc: str) -> bool:
    """True when `doc` carries a real Google-style `Args:` section header.

    Anchored to a whole line rather than matched as a substring: a docstring that
    merely mentions the word, or a header misspelled `NotArgs:`, must not count
    as documenting anything.
    """
    return any(line.strip() == "Args:" for line in doc.splitlines())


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
    if isinstance(node, ast.ClassDef) and not _has_args_section(own):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef) and child.name == "__init__":
                return own + "\n" + (ast.get_docstring(child) or "")
    return own


@pytest.mark.parametrize(("module", "qualname"), PUBLIC_API, ids=lambda v: str(v))
def test_the_public_api_describes_its_arguments(module: str, qualname: str) -> None:
    doc = _docstring_for(module, qualname)
    assert doc.strip(), f"{qualname} has no docstring at all"
    assert _has_args_section(doc), (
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


def _args_gaps_by_module() -> dict[str, int]:
    """Public symbols per module that take arguments and document none of them."""

    def arg_count(fn: ast.FunctionDef) -> int:
        n = len(fn.args.args) + len(fn.args.kwonlyargs)
        if fn.args.args and fn.args.args[0].arg in ("self", "cls"):
            n -= 1
        return n

    gaps: dict[str, int] = {}
    for module in _documented_modules():
        path = REPO_ROOT / "src" / "mulbio" / f"{module}.py"
        if not path.exists():
            continue
        count = 0
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                init = next(
                    (
                        c
                        for c in node.body
                        if isinstance(c, ast.FunctionDef) and c.name == "__init__"
                    ),
                    None,
                )
                if init is not None and arg_count(init) > 0:
                    combined = (
                        (ast.get_docstring(node) or "") + "\n" + (ast.get_docstring(init) or "")
                    )
                    if not _has_args_section(combined):
                        count += 1
                for sub in node.body:
                    if not isinstance(sub, ast.FunctionDef):
                        continue
                    if sub.name == "__init__" or arg_count(sub) == 0:
                        continue
                    if sub.name.startswith("_") and not sub.name.startswith("__"):
                        continue
                    if not _has_args_section(ast.get_docstring(sub) or ""):
                        count += 1
            elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                if arg_count(node) > 0 and not _has_args_section(ast.get_docstring(node) or ""):
                    count += 1
        if count:
            gaps[module] = count
    return gaps


# Modules whose public arguments are fully documented, and must stay that way.
# These are the entry points a user calls directly.
FULLY_DOCUMENTED = [
    "models/genomic_jepa",
    "models/imaging_jepa",
    "models/ehr_jepa",
    "models/latent_space",
    "models/heads",
    "data/preprocessed",
    "data/genomics",
    "data/imaging",
    "data/ehr",
    "hub",
    "training/trainer",
    "training/loops",
]

# Everything else, with the number of undocumented symbols it had when the whole
# package was first pulled into the reference. A ratchet, not a target: the test
# fails if any number rises, so documentation can only improve. Lower an entry
# when you document a module, and delete it when the module reaches zero.
ARGS_GAP_BASELINE = {
    "api": 11,
    "config_schema": 2,
    "data/collate": 5,
    "data/dataset": 8,
    "data/demographics": 3,
    "data/discovery": 4,
    "data/ehr_tab_utils": 2,
    "data/ehr_tab_vocab": 4,
    "data/genomic_views": 3,
    "data/genomics_utils": 12,
    "data/image_augment": 13,
    "data/official_splits": 5,
    "data/splits": 8,
    "data/survival": 3,
    "data/tensorize": 15,
    "data/utils": 35,
    "data/variant_annotation": 16,
    "device": 5,
    "distributed": 6,
    "eval/benchmarks": 11,
    "eval/clinical": 9,
    "eval/covariates": 5,
    "eval/genomic_streams": 9,
    "eval/leaderboard": 6,
    "eval/real_cohort": 1,
    "eval/real_data": 20,
    "eval/real_stages": 5,
    "eval/reconstruction": 5,
    "eval/simulated_cohort": 2,
    "inputs": 4,
    "models/base": 3,
    "models/cvae_decoders": 15,
    "models/fusion": 1,
    "models/fusion_objective": 2,
    "models/good_views": 2,
    # Landed upstream in 644f488 with no argument docs; recorded as debt rather
    # than invented here, the same way the other modules' gaps are recorded.
    "models/procrustes_align": 9,
    "models/predictor": 2,
    "models/spatial_autoencoder": 15,
    "models/spatial_flow_decoder": 14,
    "models/text_decoder": 7,
    "models/text_encoder": 4,
    "pipeline": 6,
    "provenance": 4,
    "runner": 1,
    "stage_config": 1,
    "submit": 1,
    "view/cli": 2,
    "view/genomics": 27,
    "view/medical": 11,
    "view/tabular": 5,
    "view/text": 5,
}


@pytest.mark.parametrize("module", FULLY_DOCUMENTED, ids=lambda m: str(m))
def test_the_entry_points_document_every_argument(module: str) -> None:
    """No gap is tolerated in the modules a user calls directly."""
    gaps = _args_gaps_by_module()
    assert module not in gaps, (
        f"{module} has {gaps.get(module)} public symbol(s) taking arguments with no "
        "Args section; it is an entry point and must stay fully documented"
    )


def test_documentation_coverage_never_regresses() -> None:
    """A ratchet over the rest of the package.

    370 symbols across 50 modules took arguments and documented none of them when
    every module was first pulled into the reference. Demanding all of them at
    once would invite filler -- `model: The model.` is worse than a bare
    signature, because it looks like documentation. So this pins the count per
    module and fails only on an increase.
    """
    current = _args_gaps_by_module()
    worse = {
        m: (n, ARGS_GAP_BASELINE.get(m, 0))
        for m, n in current.items()
        if n > ARGS_GAP_BASELINE.get(m, 0)
    }
    assert not worse, (
        "undocumented arguments increased in: "
        + ", ".join(f"{m} {was} -> {now}" for m, (now, was) in sorted(worse.items()))
        + ". Document the new symbols, or this is a regression."
    )


def test_the_baseline_does_not_claim_more_gaps_than_exist() -> None:
    """Keeps the ratchet honest: once a module is documented its entry must come
    down, or the slack silently permits a future regression."""
    current = _args_gaps_by_module()
    stale = {
        m: (ARGS_GAP_BASELINE[m], current.get(m, 0))
        for m in ARGS_GAP_BASELINE
        if ARGS_GAP_BASELINE[m] > current.get(m, 0)
    }
    assert not stale, (
        "these modules are better documented than the baseline claims; lower the "
        "entries so the ratchet keeps holding: "
        + ", ".join(f"{m} {was} -> {now}" for m, (was, now) in sorted(stale.items()))
    )


# The public surface: what `pip install mulbio` is for. Deriving the coverage
# scope from the docs means a module dropped from the reference silently leaves
# the audit too, so the entry points are pinned here as a floor.
MUST_BE_DOCUMENTED = [
    "mulbio.hub",
    "mulbio.training.trainer",
    "mulbio.training.loops",
    "mulbio.models.genomic_jepa",
    "mulbio.models.imaging_jepa",
    "mulbio.models.ehr_jepa",
    "mulbio.models.latent_space",
    "mulbio.models.heads",
    "mulbio.data.preprocessed",
    "mulbio.data.genomics",
    "mulbio.data.imaging",
    "mulbio.data.ehr",
]


@pytest.mark.parametrize("dotted", MUST_BE_DOCUMENTED, ids=lambda d: str(d))
def test_the_public_entry_points_are_in_the_reference(dotted: str) -> None:
    """`mulbio.training.trainer` was absent from every page for its whole life in
    the package: it moved in, and the reference was never told. The module is
    1,537 lines and is what `mulbio-train` runs, while its 62-line sibling
    `loops` was rendered. Nothing failed, because nothing checked."""
    rendered = {f"mulbio.{m.replace('/', '.')}" for m in _documented_modules()}
    assert dotted in rendered, (
        f"{dotted} is not pulled into docs/api/*.md by a `:::` directive, so it "
        "renders nowhere in the published reference"
    )
