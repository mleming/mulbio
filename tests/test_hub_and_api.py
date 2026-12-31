"""Unit tests for Hugging Face Hub weight loading (mocked) and Cloud Run FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from safetensors.torch import save_file

from cloud_api.main import app
from mulbio.cli import main as cli_main
from mulbio.hub import instantiate_architecture, list_models, load_pretrained


def test_hf_hub_mocked_safetensors_roundtrip(tmp_path: Path) -> None:
    assert len(list_models()) >= 5
    ref_model = instantiate_architecture("mulbio-genomic-jepa-base")
    ckpt_file = tmp_path / "model.safetensors"
    save_file(ref_model.state_dict(), str(ckpt_file))

    with patch("mulbio.hub.hf_hub_download", return_value=str(ckpt_file)) as mocked_dl:
        loaded = load_pretrained("mulbio-genomic-jepa-base", device="cpu")
        mocked_dl.assert_called_once()
        assert not loaded.training

    assert cli_main(["list"]) == 0


def test_cloud_run_fastapi_endpoints() -> None:
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    payload = {
        "rollout_horizon_months": 12.0,
        "genomics": {
            "positions": [1000 + i * 50 for i in range(128)],
            "dosages": [0.0 if i % 3 else 1.0 for i in range(128)],
        },
        "ehr": [
            {"code_id": 25, "value": 0.5, "hours_from_admission": 1.0},
            {"code_id": 77, "value": -1.1, "hours_from_admission": 8.0},
        ],
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["active_modalities"] == ["genomics", "ehr"]
    assert len(body["survival_curve"]) == 12
    assert 0.0 <= body["risk_score"] <= 1.0
