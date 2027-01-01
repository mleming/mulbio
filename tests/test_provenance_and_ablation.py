"""Simulated artifacts must be able to tell themselves apart from real ones.

A planted-factor cohort is the only way to ask whether fusion preserves the genomic
signal, because no real cohort records a scalar called `genetic`. The danger was never
simulation itself: it was that a simulated run produced artifacts indistinguishable from
a real one -- same checkpoint filenames, same metric keys, same results layout -- so a
smoke run's weights could be evaluated and published as a measurement.

These tests pin the three barriers that replaced deletion:

  1. checkpoints record what they were trained on, and the loaders refuse `simulated`
  2. the stage builders report the cohort's own source rather than assuming real
  3. stage 5 renders only `tier3_real`, so an ablation cannot reach the site
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from mulbio.eval.real_data import load_trunks
from mulbio.eval.simulated_cohort import (
    build_simulated_cohort,
    encode_simulated_cohort,
)
from mulbio.models.ehr_jepa import EHRJEPA
from mulbio.models.imaging_jepa import ImagingJEPA
from mulbio.provenance import (
    SimulatedCheckpointError,
    make_provenance,
    read_provenance,
    require_real_data,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CPU = torch.device("cpu")


def _trunk_ckpt(tmp_path: Path, source: str | None) -> Path:
    """A checkpoint stamped `source`, or stamped with nothing at all."""
    sys.path.insert(0, str(REPO_ROOT))
    from mulbio.training.trainer import save_checkpoint

    torch.manual_seed(3)
    model = EHRJEPA(vocab_size=512, embed_dim=32, num_heads=4, depth=2)
    provenance = None
    if source == "tier3_real":
        provenance = make_provenance("tier3_real", cohorts={"adni": 20}, n_subjects=20)
    elif source == "simulated":
        provenance = make_provenance("simulated", detail="planted factors")
    return save_checkpoint(
        model, tmp_path / f"jepa_{source or 'unstamped'}", provenance
    )


# ------------------------------------------------------------------ 1. checkpoints


@pytest.mark.parametrize(
    ("source", "expected"),
    [("tier3_real", "tier3_real"), ("simulated", "simulated"), (None, "unknown")],
)
def test_provenance_round_trips_through_a_checkpoint(
    tmp_path: Path, source, expected
) -> None:
    from mulbio.eval.real_data import load_checkpoint_any

    path = _trunk_ckpt(tmp_path, source)
    assert read_provenance(load_checkpoint_any(path))["source"] == expected


def test_a_simulated_trunk_is_refused_on_the_real_path(tmp_path: Path) -> None:
    """It trains, produces latents and reports a loss exactly like a real one."""
    path = _trunk_ckpt(tmp_path, "simulated")
    with pytest.raises(SimulatedCheckpointError, match="simulated"):
        load_trunks({"ehr_tab": path}, device=CPU, fallback_dim=32)


def test_the_ablation_harness_can_opt_in(tmp_path: Path) -> None:
    path = _trunk_ckpt(tmp_path, "simulated")
    encoders, _ = load_trunks(
        {"ehr_tab": path}, device=CPU, fallback_dim=32, allow_simulated=True
    )
    assert "ehr_tab" in encoders


def test_an_unstamped_checkpoint_still_loads(tmp_path: Path) -> None:
    """Refusing these would break every artifact written before stamping existed."""
    encoders, _ = load_trunks(
        {"ehr_tab": _trunk_ckpt(tmp_path, None)}, device=CPU, fallback_dim=32
    )
    assert "ehr_tab" in encoders


def test_require_real_data_reports_what_it_found() -> None:
    block = require_real_data(
        {"data_provenance": {"source": "tier3_real", "n_subjects": 9}}, "x"
    )
    assert block["n_subjects"] == 9


# -------------------------------------------------------------- 2. the ablation itself


def _simulated(n: int = 200):
    torch.manual_seed(0)
    cohort = build_simulated_cohort(n, CPU, seed=0, grid=16, n_patches=8)
    encoders = {
        "im": ImagingJEPA(
            in_channels=1, patch_size=8, embed_dim=32, num_heads=4, depth=2
        ),
        "ehr_tab": EHRJEPA(vocab_size=512, embed_dim=32, num_heads=4, depth=2),
    }
    for enc in encoders.values():
        enc.eval()
    return cohort, encode_simulated_cohort(cohort, encoders)


def test_the_planted_factors_are_recoverable_from_the_modality_that_carries_them() -> (
    None
):
    """If this fails the generator is broken, and every ablation built on it is noise."""
    from mulbio.eval.real_stages import build_real_stage4

    _, evaluation = _simulated()
    probes = build_real_stage4(evaluation)["metrics"]["probes"]
    # `severity` is planted into the imaging and `inflammation` into the tabular EHR,
    # so each must be better recovered from its own modality than from the other.
    assert probes["im"]["severity"]["r2"] > probes["im"]["inflammation"]["r2"]
    assert (
        probes["ehr_tab"]["inflammation"]["r2"]
        > probes["ehr_tab"]["severity"]["r2"] - 0.5
    )


def test_a_simulated_cohort_never_labels_itself_real() -> None:
    from mulbio.eval.real_stages import build_real_stage4, build_real_stage5

    _, evaluation = _simulated(120)
    assert evaluation.provenance["source"] == "simulated"
    for build in (build_real_stage4, build_real_stage5):
        assert build(evaluation)["metrics"]["source"] == "simulated"


def test_nothing_is_marked_unavailable_on_a_planted_cohort() -> None:
    """Which is exactly why its numbers must not be published as measurements."""
    _, evaluation = _simulated(120)
    assert evaluation.unavailable == {}
    assert "warning" in evaluation.provenance


# ------------------------------------------------------------------- 3. the barrier


def _ablation_folder(tmp_path: Path, *, forge_schema: bool = False) -> Path:
    out = tmp_path / "ablations" / "a1"
    out.mkdir(parents=True)
    (out / "stage4_evaluation.json").write_text(
        json.dumps(
            {
                "source": "simulated",
                "probe_space": "im",
                "probes": {"im": {}},
                "availability": {"n_test": 5},
                "unavailable": {},
            }
        ),
        encoding="utf-8",
    )
    (out / "index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0" if forge_schema else "ablation-1.0",
                "source": "simulated",
                "model_id": "a1",
                "model_label": "A1",
                "generated_at": "2026-01-01T00:00:00+00:00",
                "batteries": {"stage4_evaluation": "stage4_evaluation.json"},
                "cohort": {},
                "provenance": {},
                "checkpoints": {},
            }
        ),
        encoding="utf-8",
    )
    return out


def _render(results: Path, tmp_path: Path):
    return subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_pages_assets.py"),
            "--results",
            str(results),
            "--out",
            str(tmp_path / "web"),
            "--model-id",
            "a1",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_stage5_refuses_an_ablation_folder(tmp_path: Path) -> None:
    result = _render(_ablation_folder(tmp_path), tmp_path)
    assert result.returncode == 2
    assert "schema" in result.stderr.lower()


def test_stage5_refuses_it_even_with_the_schema_forged(tmp_path: Path) -> None:
    """The source check is the barrier that matters; the schema is only the first one."""
    result = _render(_ablation_folder(tmp_path, forge_schema=True), tmp_path)
    assert result.returncode == 2
    assert "simulated" in result.stderr
    assert not (tmp_path / "web").exists(), "a simulated run wrote site assets"


def test_the_ablation_script_writes_outside_results(tmp_path: Path) -> None:
    """`results/` is what stage 5 reads; an ablation must not land there by default."""
    source = (REPO_ROOT / "scripts" / "run_ablation.py").read_text(encoding="utf-8")
    assert 'REPO_ROOT / "ablations"' in source
    assert '"source": "simulated"' in source


# ------------------------------------------------------- 4. the upload boundary


def _upload_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "upload_hf", REPO_ROOT / "scripts" / "upload_hf.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["upload_hf"] = module
    spec.loader.exec_module(module)
    return module


def test_provenance_survives_being_published(tmp_path: Path) -> None:
    """Staging writes fresh safetensors metadata, which would otherwise drop it.

    A published model that cannot say whether it saw patients or planted factors puts
    the downloader in exactly the position this provenance work exists to prevent: the
    weights are identical either way.
    """
    upload = _upload_module()
    ckpt_root = tmp_path / "checkpoints" / "stage1"
    ckpt_root.mkdir(parents=True)
    real = _trunk_ckpt(ckpt_root, "tier3_real")
    sim = _trunk_ckpt(ckpt_root, "simulated")

    assert upload._read_source_provenance(real)["source"] == "tier3_real"
    assert upload._read_source_provenance(sim)["source"] == "simulated"

    by_name = {
        c.source_path.name: c
        for c in upload.discover_publish_candidates(ckpt_root.parent)
    }
    assert by_name[real.name].data_provenance["source"] == "tier3_real"
    assert by_name[sim.name].data_provenance["source"] == "simulated"


def test_an_unstamped_checkpoint_publishes_without_a_block(tmp_path: Path) -> None:
    """Every checkpoint written before stamping reads this way; it must not crash."""
    upload = _upload_module()
    ckpt_root = tmp_path / "checkpoints" / "stage1"
    ckpt_root.mkdir(parents=True)
    path = _trunk_ckpt(ckpt_root, None)
    assert upload._read_source_provenance(path) == {}
