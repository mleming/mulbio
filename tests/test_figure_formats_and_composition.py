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
        source="test",
        git_commit="abc1234",
        git_dirty=False,
        generated_at="2026-01-01T00:00:00Z",
        seed=0,
        device="cpu",
        torch_version="x",
        mulbio_version="y",
    )


def _manifest(root: Path, figures: list[dict]) -> None:
    (root / "stages" / "s1").mkdir(parents=True, exist_ok=True)
    (root / "stages" / "s1" / "metrics.json").write_text("{}", encoding="utf-8")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at": "2026-01-01T00:00:00Z",
                "provenance": {},
                "stages": [
                    {
                        "id": "s1",
                        "metrics_path": "stages/s1/metrics.json",
                        "figures": figures,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


# --- format declarations ----------------------------------------------------


def test_display_format_is_first_and_pdf_is_present() -> None:
    """The page shows formats[0]; PDF is what belongs in a paper."""
    fmts = _module().FIGURE_FORMATS
    assert (
        fmts[0] == "svg"
    ), "the page displays the first format, which should be vector"
    assert "pdf" in fmts and "png" in fmts


def test_every_declared_format_must_exist(tmp_path: Path) -> None:
    m = _module()
    for ext in ("svg", "png"):
        (tmp_path / "stages" / "s1").mkdir(parents=True, exist_ok=True)
        (tmp_path / "stages" / "s1" / f"fig.{ext}").write_bytes(b"x")
    # pdf is declared but never written.
    _manifest(
        tmp_path, [{"path": "stages/s1/fig.png", "formats": ["svg", "png", "pdf"]}]
    )
    problems = m.validate_manifest(tmp_path)
    assert any("fig.pdf" in p for p in problems), problems


def test_all_formats_present_validates(tmp_path: Path) -> None:
    m = _module()
    (tmp_path / "stages" / "s1").mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png", "pdf"):
        (tmp_path / "stages" / "s1" / f"fig.{ext}").write_bytes(b"x")
    _manifest(
        tmp_path, [{"path": "stages/s1/fig.png", "formats": ["svg", "png", "pdf"]}]
    )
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
#
# Composition used to be computed from a simulated cohort inside the page builder. It is
# now `EvaluationCohort.availability()`, written by stage 4 from real subjects and read
# verbatim by stage 5. The properties worth protecting are the same ones: a held-out
# number is unreadable without its denominator, and a modality nobody has must not appear.


def _real_cohort(tmp_path, cohorts: dict[str, int], *, with_censoring: bool = False):
    """A real Tier-3 tree encoded by a real checkpoint -- no simulated cohort anywhere."""
    import torch

    from mulbio.eval.real_cohort import load_evaluation_cohort
    from mulbio.eval.real_data import index_tier3_subjects, load_trunks
    from mulbio.models.ehr_jepa import EHRJEPA

    torch.manual_seed(5)
    data = tmp_path / "datasets"
    for cohort, n in cohorts.items():
        for i in range(n):
            subject = data / cohort / "3_tensor" / f"sub-{i:03d}"
            (subject / "ehr_tab").mkdir(parents=True)
            torch.save(
                {"codes": torch.randint(1, 300, (16,)), "values": torch.randn(16)},
                subject / "ehr_tab" / f"2010-01-01_d+{i * 5:05d}_e.pt",
            )
            timeline = {
                "static_covariates": {
                    "age_years": 60.0 + i,
                    "sex": "M" if i % 2 else "F",
                }
            }
            if with_censoring:
                timeline["censoring"] = (
                    {"deceased": True, "death_days_from_t0": 100.0 + i}
                    if i % 4 == 0
                    else {"deceased": False, "censor_days_from_t0": 400.0 + i}
                )
            (subject / "subject_timeline.json").write_text(
                json.dumps(timeline), encoding="utf-8"
            )

    ckpt = tmp_path / "jepa_ehr_tab.pt"
    torch.save(
        EHRJEPA(vocab_size=512, embed_dim=32, num_heads=4, depth=2).state_dict(), ckpt
    )
    encoders, specs = load_trunks(
        {"ehr_tab": ckpt}, device=torch.device("cpu"), fallback_dim=32
    )
    return load_evaluation_cohort(
        index_tier3_subjects(data),
        encoders,
        specs,
        device=torch.device("cpu"),
        ehr_seq_len=16,
    )


def test_composition_counts_per_split_not_just_a_total(tmp_path: Path) -> None:
    """A held-out number is only readable alongside the size of the split."""
    cohort = _real_cohort(tmp_path, {"adni": 20, "oasis": 20}, with_censoring=True)
    comp = cohort.availability()

    assert comp["n_subjects_total"] == 40
    assert comp["split_unit"] == "subject"
    assert set(comp["splits"]) == {"train", "test"}
    assert (
        comp["splits"]["train"]["n_subjects"] + comp["splits"]["test"]["n_subjects"]
        == 40
    )
    assert (
        sum(comp["splits"]["train"]["by_dataset"].values())
        == comp["splits"]["train"]["n_subjects"]
    )
    assert set(comp["splits"]["train"]["by_dataset"]) <= {"adni", "oasis"}
    # Events must be split-aware too: a survival claim needs the events in ITS split.
    for split in ("train", "test"):
        block = comp["splits"][split]
        assert block["events_observed"] + block["censored"] <= block["n_subjects"]
    assert (
        comp["splits"]["train"]["events_observed"] > 0
    ), "this fixture buries a quarter of them"


def test_composition_reports_only_modalities_that_are_present(tmp_path: Path) -> None:
    """A cohort with no genomes must not show a `gen` panel at all."""
    cohort = _real_cohort(tmp_path, {"adni": 12})
    comp = cohort.availability()
    assert "gen" not in comp["modalities"]
    assert "im" not in comp["modalities"]
    assert "ehr_tab" in comp["modalities"]
    assert "gen" not in comp["splits"]["train"]["by_modality"]
    assert comp["splits"]["train"]["by_modality"]["ehr_tab"] > 0


def test_composition_survives_a_build(tmp_path: Path) -> None:
    """End to end: stage 4 writes it, stage 5 copies it into the manifest the page reads."""
    cohort = _real_cohort(tmp_path, {"adni": 16, "oasis": 12}, with_censoring=True)
    results = tmp_path / "results" / "m1"
    results.mkdir(parents=True)
    (results / "stage4_evaluation.json").write_text(
        json.dumps(
            {
                "source": "tier3_real",
                "probe_space": "ehr_tab",
                "probes": {"ehr_tab": {}},
                "availability": cohort.availability(),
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
                "cohort": cohort.availability(),
                "provenance": cohort.provenance,
                "checkpoints": {},
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "web"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--results",
            str(results),
            "--out",
            str(out),
            "--model-id",
            "m1",
            "--model-label",
            "M1",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, f"build failed:\n{result.stderr[-800:]}"
    manifest = json.loads((out / "models" / "m1" / "manifest.json").read_text())
    comp = manifest["cohort_composition"]["availability"]
    assert comp["n_subjects_total"] == 28
    assert set(comp["splits"]) == {"train", "test"}
    assert manifest["cohort_composition"]["source"] == "tier3_real"
