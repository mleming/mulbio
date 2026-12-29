"""
Vector figure output and the cohort composition block.

The failure these guard against is a quiet one: a figure whose declared formats
do not all exist ships a broken image or a dead download link, and neither is
visible in a build log.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "build_pages_assets.py"


def _module():
    spec = importlib.util.spec_from_file_location("bpa_fmt", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bpa_fmt"] = mod
    spec.loader.exec_module(mod)
    return mod


def _prov(m):
    """A Provenance with every field filled; only `source` is read here."""
    return m.Provenance(
        source="test", git_commit="abc1234", git_dirty=False,
        generated_at="2026-01-01T00:00:00Z", seed=0, device="cpu",
        torch_version="x", mulbio_version="y",
    )


def _manifest(root: Path, figures: list[dict]) -> None:
    (root / "stages" / "s1").mkdir(parents=True, exist_ok=True)
    (root / "stages" / "s1" / "metrics.json").write_text("{}", encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "generated_at": "2026-01-01T00:00:00Z", "provenance": {},
        "stages": [{"id": "s1", "metrics_path": "stages/s1/metrics.json", "figures": figures}],
    }), encoding="utf-8")


# --- format declarations ----------------------------------------------------

def test_display_format_is_first_and_pdf_is_present() -> None:
    """The page shows formats[0]; PDF is what belongs in a paper."""
    fmts = _module().FIGURE_FORMATS
    assert fmts[0] == "svg", "the page displays the first format, which should be vector"
    assert "pdf" in fmts and "png" in fmts


def test_every_declared_format_must_exist(tmp_path: Path) -> None:
    m = _module()
    for ext in ("svg", "png"):
        (tmp_path / "stages" / "s1").mkdir(parents=True, exist_ok=True)
        (tmp_path / "stages" / "s1" / f"fig.{ext}").write_bytes(b"x")
    # pdf is declared but never written.
    _manifest(tmp_path, [{"path": "stages/s1/fig.png", "formats": ["svg", "png", "pdf"]}])
    problems = m.validate_manifest(tmp_path)
    assert any("fig.pdf" in p for p in problems), problems


def test_all_formats_present_validates(tmp_path: Path) -> None:
    m = _module()
    (tmp_path / "stages" / "s1").mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png", "pdf"):
        (tmp_path / "stages" / "s1" / f"fig.{ext}").write_bytes(b"x")
    _manifest(tmp_path, [{"path": "stages/s1/fig.png", "formats": ["svg", "png", "pdf"]}])
    assert m.validate_manifest(tmp_path) == []


def test_a_figure_without_formats_still_validates(tmp_path: Path) -> None:
    """Manifests built before formats existed must keep validating."""
    m = _module()
    (tmp_path / "stages" / "s1").mkdir(parents=True, exist_ok=True)
    (tmp_path / "stages" / "s1" / "fig.png").write_bytes(b"x")
    _manifest(tmp_path, [{"path": "stages/s1/fig.png"}])
    assert m.validate_manifest(tmp_path) == []


# --- tabular inventory ------------------------------------------------------

def test_tabular_inventory_is_read_from_the_etl() -> None:
    """
    Generated from the cohort preprocessors rather than written by hand, so the
    page cannot drift from the code. If someone renames a feature group, this
    reflects it; if someone deletes the ETL, this notices.
    """
    inv = _module()._tabular_inventory()
    assert "eicu" in inv, "eicu's curated spec should be discoverable"
    eicu = inv["eicu"]
    assert eicu["selection"] == "curated"
    assert eicu["declared_total"] > 40, "eicu declares vitals, labs and categoricals"
    assert "LAB_SPECS" in eicu["groups"]
    # Names, not raw (name, column, lo, hi) tuples.
    assert all(isinstance(x, str) for x in eicu["groups"]["LAB_SPECS"]["examples"])


def test_the_two_cohorts_declare_different_selection_strategies() -> None:
    """
    eicu fixes its columns; mimic_iv resolves them from the data. That difference
    changes how any ehr_tab result should be read, so the page states it.
    """
    inv = _module()._tabular_inventory()
    assert inv["eicu"]["selection"] == "curated"
    assert inv["mimic_iv"]["selection"] == "data-resolved"


# --- composition ------------------------------------------------------------

def test_composition_counts_per_split_not_just_a_total() -> None:
    """A held-out number is only readable alongside the size of the split."""
    import torch

    m = _module()
    n = 40
    cohort = m.SyntheticCohort(
        subject_ids=[f"s{i}" for i in range(n)],
        cohort_of=["adni_like"] * 20 + ["oasis_like"] * 20,
        factors={}, targets={},
        im_patches=torch.zeros(n, 4, 8), volumes=torch.zeros(n, 1, 8, 8, 8),
        gen_pos=torch.zeros(n, 4), gen_dos=torch.zeros(n, 4),
        ehr={"ehr_tab": (torch.zeros(n, 2), torch.zeros(n, 2), torch.zeros(n, 2))},
        event_time=torch.ones(n), event_observed=torch.cat([torch.ones(10), torch.zeros(30)]),
        train_idx=torch.arange(0, 30), test_idx=torch.arange(30, n),
    )
    comp = m.build_cohort_composition(cohort, _prov(m))

    assert comp["splits"]["train"]["n_subjects"] == 30
    assert comp["splits"]["test"]["n_subjects"] == 10
    assert comp["n_subjects_total"] == n
    assert comp["splits"]["train"]["by_dataset"]["adni_like"] == 20
    assert comp["split_unit"] == "subject"
    # Events must be split-aware too: a survival claim needs the events in ITS split.
    assert comp["splits"]["train"]["events_observed"] == 10
    assert comp["splits"]["test"]["events_observed"] == 0
    assert comp["splits"]["test"]["censored"] == 10


def test_composition_reports_only_modalities_that_are_present() -> None:
    import torch

    m = _module()
    n = 8
    cohort = m.SyntheticCohort(
        subject_ids=[f"s{i}" for i in range(n)], cohort_of=["x"] * n,
        factors={}, targets={},
        im_patches=torch.zeros(n, 2, 4), volumes=torch.zeros(n, 1, 4, 4, 4),
        gen_pos=torch.zeros(0), gen_dos=torch.zeros(0),   # no genomics in this cohort
        ehr={"ehr_tab": (torch.zeros(n, 2), torch.zeros(n, 2), torch.zeros(n, 2))},
        event_time=torch.ones(n), event_observed=torch.zeros(n),
        train_idx=torch.arange(0, 6), test_idx=torch.arange(6, n),
    )
    comp = m.build_cohort_composition(cohort, _prov(m))
    assert "gen" not in comp["modalities"]
    assert "im" in comp["modalities"] and "ehr_tab" in comp["modalities"]
    assert "gen" not in comp["splits"]["train"]["by_modality"]


def test_composition_survives_a_build(tmp_path: Path) -> None:
    """End to end: the block lands in the manifest the page reads."""
    import pytest

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(tmp_path), "--epochs", "1",
         "--cohort-size", "40"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=900,
    )
    # Skip ONLY for a genuinely absent render stack. A broad `returncode != 0`
    # skip hid a bad invocation here and the test silently never ran.
    if result.returncode == 2 and "plotting stack" in result.stderr:
        pytest.skip("render stack not installed")
    assert result.returncode == 0, f"build failed:\n{result.stderr[-800:]}"
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    comp = manifest["cohort_composition"]
    assert comp["n_subjects_total"] > 0
    assert set(comp["splits"]) == {"train", "test"}
    assert comp["tabular"]["eicu"]["declared_total"] > 0
    for stage in manifest["stages"]:
        for fig in stage["figures"]:
            assert fig["formats"][0] == "svg"
