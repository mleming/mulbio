"""
Multi-model publishing for the Pages site.

The risk worth testing is not that a model fails to publish - it is that
publishing one QUIETLY DROPS another. Each model is built by a separate
invocation, often on a separate machine, and `models.json` is the only record
that the others exist, so the index has to be read-modify-write rather than
overwritten.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "build_pages_assets.py"


def _module():
    spec = importlib.util.spec_from_file_location("bpa_mm", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bpa_mm"] = mod
    spec.loader.exec_module(mod)
    return mod


def _fake_model(
    root: Path, model_id: str, benchmarks: list[dict]
) -> tuple[dict, list[dict]]:
    """A model directory complete enough for the index helpers to read."""
    model_root = root / "models" / model_id
    stage_dir = model_root / "stages" / "stage5_benchmarks"
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "metrics.json").write_text(
        json.dumps({"benchmarks": benchmarks}), encoding="utf-8"
    )
    stages = [
        {
            "id": "stage5_benchmarks",
            "metrics_path": "stages/stage5_benchmarks/metrics.json",
            "figures": [],
            "headline": [{"label": "sex auroc", "value": 0.9}],
        }
    ]
    manifest = {
        "schema_version": 1,
        "generated_at": f"2026-01-01T00:00:0{len(model_id) % 10}Z",
        "provenance": {"git_commit": "abc1234", "source": "synthetic"},
        "stages": stages,
    }
    (model_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest, stages


BENCH = [
    {
        "name": "sex_auroc",
        "value": 0.95,
        "unit": "AUROC",
        "baseline": 0.5,
        "higher_is_better": True,
        "skill": 0.45,
    },
    {
        "name": "site_accuracy",
        "value": 0.4,
        "unit": "accuracy",
        "baseline": 0.3,
        "higher_is_better": False,
        "skill": -0.1,
    },
]


# --- the merge --------------------------------------------------------------


def test_publishing_a_second_model_keeps_the_first(tmp_path: Path) -> None:
    m = _module()
    for mid in ("baseline", "variant"):
        manifest, stages = _fake_model(tmp_path, mid, BENCH)
        m.update_models_index(
            tmp_path, mid, mid.title(), manifest, stages, tmp_path / "models" / mid
        )
    index = m.read_models_index(tmp_path)
    assert {e["id"] for e in index["models"]} == {"baseline", "variant"}


def test_rebuilding_a_model_replaces_its_entry_rather_than_duplicating(
    tmp_path: Path,
) -> None:
    m = _module()
    manifest, stages = _fake_model(tmp_path, "baseline", BENCH)
    for _ in range(3):
        m.update_models_index(
            tmp_path,
            "baseline",
            "Baseline",
            manifest,
            stages,
            tmp_path / "models" / "baseline",
        )
    index = m.read_models_index(tmp_path)
    assert [e["id"] for e in index["models"]] == ["baseline"]


def _results(tmp_path: Path, model_id: str = "m") -> Path:
    """A minimal stage-4 results folder, which is all stage 5 consumes now."""
    out = tmp_path / "results" / model_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "stage4_evaluation.json").write_text(
        json.dumps(
            {
                "source": "tier3_real",
                "probe_space": "fused",
                "probes": {"fused": {}},
                "availability": {
                    "n_test": 5,
                    "n_subjects_total": 20,
                    "splits": {"train": {"n_subjects": 15}, "test": {"n_subjects": 5}},
                },
                "unavailable": {},
            }
        ),
        encoding="utf-8",
    )
    (out / "index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "model_id": model_id,
                "model_label": model_id,
                "source": "tier3_real",
                "generated_at": "2026-01-01T00:00:00+00:00",
                "batteries": {"stage4_evaluation": "stage4_evaluation.json"},
                "cohort": {"n_subjects": 20},
                "provenance": {"cohorts": {"adni": 20}},
                "checkpoints": {},
            }
        ),
        encoding="utf-8",
    )
    return out


def test_a_corrupt_index_does_not_abort_the_build(tmp_path: Path, capsys) -> None:
    """Better to warn and rewrite than to fail a build over an unreadable index."""
    m = _module()
    (tmp_path / "models.json").write_text("{not json", encoding="utf-8")
    manifest, stages = _fake_model(tmp_path, "baseline", BENCH)
    m.update_models_index(
        tmp_path,
        "baseline",
        "Baseline",
        manifest,
        stages,
        tmp_path / "models" / "baseline",
    )
    assert m.read_models_index(tmp_path)["models"][0]["id"] == "baseline"
    assert "not valid JSON" in capsys.readouterr().err


# --- the index contents -----------------------------------------------------


def test_benchmarks_are_denormalised_for_the_compare_view(tmp_path: Path) -> None:
    """Comparing N models should not need N manifest fetches before drawing."""
    m = _module()
    manifest, stages = _fake_model(tmp_path, "baseline", BENCH)
    m.update_models_index(
        tmp_path,
        "baseline",
        "Baseline",
        manifest,
        stages,
        tmp_path / "models" / "baseline",
    )
    entry = m.read_models_index(tmp_path)["models"][0]
    assert [b["name"] for b in entry["benchmarks"]] == ["sex_auroc", "site_accuracy"]
    # Direction must survive: the compare view marks "best" per row using it, and
    # for the adversarial site probe LOWER is better.
    assert entry["benchmarks"][1]["higher_is_better"] is False


def test_default_tracks_make_default_and_never_dangles(tmp_path: Path) -> None:
    m = _module()
    for mid in ("baseline", "variant"):
        manifest, stages = _fake_model(tmp_path, mid, BENCH)
        m.update_models_index(
            tmp_path,
            mid,
            mid,
            manifest,
            stages,
            tmp_path / "models" / mid,
            make_default=(mid == "variant"),
        )
    assert m.read_models_index(tmp_path)["default"] == "variant"

    # An index whose default points at a model that is gone must self-correct.
    index = m.read_models_index(tmp_path)
    index["default"] = "deleted-model"
    (tmp_path / "models.json").write_text(json.dumps(index), encoding="utf-8")
    manifest, stages = _fake_model(tmp_path, "third", BENCH)
    m.update_models_index(
        tmp_path, "third", "Third", manifest, stages, tmp_path / "models" / "third"
    )
    assert m.read_models_index(tmp_path)["default"] == "third"


# --- ids --------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad", ["", "Has Spaces", "../escape", "a" * 65, "-leading", "a/b"]
)
def test_unusable_model_ids_are_rejected(bad: str) -> None:
    """The id becomes a directory name and a URL segment."""
    with pytest.raises(ValueError):
        _module().validate_model_id(bad)


@pytest.mark.parametrize("good", ["baseline", "clinicalbert-trunk", "v2.1", "run_07"])
def test_usable_model_ids_are_accepted(good: str) -> None:
    assert _module().validate_model_id(good) == good


def test_uppercase_is_normalised_and_the_change_is_announced(tmp_path: Path) -> None:
    """The id becomes a directory, a URL segment and the remembered tab key, so a
    silent rewrite would leave the typed name and the published one different."""
    assert _module().validate_model_id("Baseline") == "baseline"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--out",
            str(tmp_path),
            "--model-id",
            "MixedCase",
            "--validate-only",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert "normalised to 'mixedcase'" in result.stdout


def test_path_traversal_cannot_escape_the_data_root() -> None:
    with pytest.raises(ValueError):
        _module().validate_model_id("../../etc")


# --- validation across models ----------------------------------------------


def _validate(data_root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(data_root), "--validate-only"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


def test_validation_covers_every_model_and_names_the_broken_one(tmp_path: Path) -> None:
    m = _module()
    for mid in ("good", "broken"):
        manifest, stages = _fake_model(tmp_path, mid, BENCH)
        m.update_models_index(
            tmp_path, mid, mid, manifest, stages, tmp_path / "models" / mid
        )
    (
        tmp_path / "models" / "broken" / "stages" / "stage5_benchmarks" / "metrics.json"
    ).unlink()

    result = _validate(tmp_path)
    assert result.returncode == 1
    assert "[broken]" in result.stdout + result.stderr
    assert "[good]" not in result.stdout + result.stderr


def test_validation_passes_when_every_model_is_intact(tmp_path: Path) -> None:
    m = _module()
    for mid in ("a", "b"):
        manifest, stages = _fake_model(tmp_path, mid, BENCH)
        m.update_models_index(
            tmp_path, mid, mid, manifest, stages, tmp_path / "models" / mid
        )
    assert _validate(tmp_path).returncode == 0


def test_single_model_layout_is_untouched(tmp_path: Path) -> None:
    """No models.json means the original layout, validated exactly as before."""
    (tmp_path / "stages" / "s1").mkdir(parents=True)
    (tmp_path / "stages" / "s1" / "metrics.json").write_text("{}", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at": "2026-01-01T00:00:00Z",
                "provenance": {},
                "stages": [
                    {
                        "id": "s1",
                        "metrics_path": "stages/s1/metrics.json",
                        "figures": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert _validate(tmp_path).returncode == 0
    assert not (
        tmp_path / "models.json"
    ).exists(), "single-model mode must not create an index"


def test_rejected_model_id_exits_before_building(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--out",
            str(tmp_path),
            "--model-id",
            "Bad Id",
            "--results",
            str(_results(tmp_path)),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "--model-id" in result.stderr
    assert not (tmp_path / "models").exists(), "nothing should be written for a bad id"


# --- the silent no-op guard -------------------------------------------------


def _index_with(tmp_path: Path, ids: list[str], commit: str = "abc1234") -> None:
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "default": ids[0],
                "models": [
                    {
                        "id": i,
                        "label": i,
                        "path": f"models/{i}",
                        "provenance": {"git_commit": commit},
                    }
                    for i in ids
                ],
            }
        ),
        encoding="utf-8",
    )


def test_building_without_model_id_is_refused_once_an_index_exists(
    tmp_path: Path,
) -> None:
    """
    The failure this exists for: with models.json present the page reads
    models/<id>/manifest.json and ignores the root manifest, so a plain build
    writes a file nothing displays. The build succeeds, the gate passes, the site
    does not change - and the root manifest looks freshly updated the whole time.
    """
    _index_with(tmp_path, ["baseline", "narrow-d64"])
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--out",
            str(tmp_path),
            "--results",
            str(_results(tmp_path)),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 2
    # The message has to name both remedies and the models that need rebuilding.
    assert "--model-id baseline" in result.stderr
    assert "--model-id narrow-d64" in result.stderr
    assert "single-model mode" in result.stderr
    assert not (tmp_path / "manifest.json").exists(), "nothing should be written"


def test_the_guard_does_not_block_a_model_build(tmp_path: Path) -> None:
    """--model-id is the remedy, so it must still work with the index present."""
    _index_with(tmp_path, ["baseline"])
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--out",
            str(tmp_path),
            "--model-id",
            "baseline",
            "--results",
            str(_results(tmp_path, "baseline")),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if result.returncode == 2 and "plotting stack" in result.stderr:
        import pytest

        pytest.skip("render stack not installed")
    assert result.returncode == 0, result.stderr[-600:]
    assert (tmp_path / "models" / "baseline" / "manifest.json").is_file()


def test_the_guard_does_not_block_validation(tmp_path: Path) -> None:
    _index_with(tmp_path, ["baseline"])
    m = _module()
    manifest, stages = _fake_model(tmp_path, "baseline", BENCH)
    m.update_models_index(
        tmp_path,
        "baseline",
        "Baseline",
        manifest,
        stages,
        tmp_path / "models" / "baseline",
    )
    assert _validate(tmp_path).returncode == 0


def test_single_model_mode_is_unaffected(tmp_path: Path) -> None:
    """With no index there is nothing to shadow, so a plain build is correct."""
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--out",
            str(tmp_path),
            "--results",
            str(_results(tmp_path)),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if result.returncode == 2 and "plotting stack" in result.stderr:
        import pytest

        pytest.skip("render stack not installed")
    assert result.returncode == 0, result.stderr[-600:]
    assert (tmp_path / "manifest.json").is_file()


def test_models_from_different_commits_are_reported(tmp_path: Path) -> None:
    """
    A model left behind after the others were rebuilt looks identical to one that
    is current. Not a failure - comparing across commits is a real use case - but
    it must be visible.
    """
    m = _module()
    for mid, commit in (("baseline", "aaaa111"), ("variant", "bbbb222")):
        manifest, stages = _fake_model(tmp_path, mid, BENCH)
        manifest["provenance"] = {"git_commit": commit}
        m.update_models_index(
            tmp_path, mid, mid, manifest, stages, tmp_path / "models" / mid
        )

    result = _validate(tmp_path)
    assert result.returncode == 0, "commit drift is a note, not a failure"
    assert "different commits" in result.stderr
    assert "aaaa111" in result.stderr and "bbbb222" in result.stderr


def test_matching_commits_produce_no_note(tmp_path: Path) -> None:
    m = _module()
    for mid in ("baseline", "variant"):
        manifest, stages = _fake_model(tmp_path, mid, BENCH)
        manifest["provenance"] = {"git_commit": "same123"}
        m.update_models_index(
            tmp_path, mid, mid, manifest, stages, tmp_path / "models" / mid
        )
    assert "different commits" not in _validate(tmp_path).stderr
