"""FastAPI inference server deployed on Google Cloud Run and queried by github.io."""

from __future__ import annotations

import os
from typing import Any

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from cloud_api.schemas import PredictRequest, PredictResponse
from mulbio import (
    EHRJEPA,
    GenomicJEPA,
    ImagingJEPA,
    SharedLatentSpace,
    __version__,
)
from mulbio.models.heads import CensoredSurvivalHead

app = FastAPI(
    title="MulBio Trimodal JEPA Cloud API",
    description="Google Cloud Run inference endpoint backing the interactive MulBio github.io demo.",
    version=__version__,
)

# Allow CORS from github.io and localhost development
ALLOWED_ORIGINS = os.environ.get(
    "MULBIO_CORS_ORIGINS",
    "https://mleming.github.io,http://localhost:8000,http://127.0.0.1:8000,*",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in ALLOWED_ORIGINS if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class _InferenceBundle:
    """Holds warm MulBio JEPA models in eval mode for low-latency Cloud Run requests."""

    def __init__(self) -> None:
        torch.manual_seed(42)
        self.dim = 128
        self.genomic = GenomicJEPA(embed_dim=self.dim, block_size=64, depth=2).eval()
        self.imaging = ImagingJEPA(
            in_channels=1, patch_size=8, embed_dim=self.dim, depth=2
        ).eval()
        self.ehr = EHRJEPA(vocab_size=4096, embed_dim=self.dim, depth=2).eval()
        self.shared = SharedLatentSpace(
            genomic_dim=self.dim,
            imaging_dim=self.dim,
            ehr_dim=self.dim,
            shared_dim=self.dim,
        ).eval()
        self.survival = CensoredSurvivalHead(latent_dim=self.dim, num_bins=12).eval()


BUNDLE = _InferenceBundle()


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Liveness & readiness check for Google Cloud Run."""
    return {
        "status": "ok",
        "package": "mulbio",
        "version": __version__,
        "modalities": ["genomics", "imaging", "ehr"],
    }


@app.post("/predict", response_model=PredictResponse)
def predict_outcomes(req: PredictRequest) -> PredictResponse:
    """Encode available patient modalities into shared space `Z`, check OOD distance, and predict survival."""
    with torch.no_grad():
        z_g = None
        z_i = None
        z_e = None
        active: list[str] = []

        if req.genomics is not None:
            pos = torch.tensor([req.genomics.positions], dtype=torch.long)
            dos = torch.tensor([req.genomics.dosages], dtype=torch.float32)
            z_g = BUNDLE.genomic.encode(pos, dos)
            active.append("genomics")

        if req.imaging is not None:
            patches = torch.tensor([req.imaging.patches], dtype=torch.float32)
            expected_p = BUNDLE.imaging.patch_dim
            if patches.shape[-1] < expected_p:
                pad = torch.zeros(1, patches.shape[1], expected_p - patches.shape[-1])
                patches = torch.cat([patches, pad], dim=-1)
            else:
                patches = patches[:, :, :expected_p]
            z_i = BUNDLE.imaging.encode(patches)
            active.append("imaging")

        if req.ehr is not None and len(req.ehr) > 0:
            codes = torch.tensor([[e.code_id for e in req.ehr]], dtype=torch.long)
            vals = torch.tensor([[e.value for e in req.ehr]], dtype=torch.float32)
            times = torch.tensor(
                [[e.hours_from_admission for e in req.ehr]], dtype=torch.float32
            )
            z_e = BUNDLE.ehr.encode(codes, vals, times)
            active.append("ehr")

        z_shared = BUNDLE.shared.fuse(z_genomic=z_g, z_imaging=z_i, z_ehr=z_e)
        if req.rollout_horizon_months > 0:
            z_eval = BUNDLE.shared.rollout_trajectory(
                z_shared, horizon_months=req.rollout_horizon_months
            )
        else:
            z_eval = z_shared

        m_check = BUNDLE.shared.mahalanobis_check(z_eval, threshold=18.0)
        surv_out = BUNDLE.survival(z_eval)

        z_list = z_eval.squeeze(0).tolist()
        # Deterministic 2D linear projection for interactive browser scatter visualization
        x_2d = float(sum(z_list[:32]) / 8.0)
        y_2d = float(sum(z_list[32:64]) / 8.0)

        return PredictResponse(
            active_modalities=active,
            latent_preview=[round(v, 4) for v in z_list[:16]],
            latent_2d_projection=[round(x_2d, 4), round(y_2d, 4)],
            mahalanobis_distance=round(float(m_check.distance.item()), 4),
            in_distribution=bool(m_check.is_in_distribution.item()),
            risk_score=round(float(surv_out["risk_score"].item()), 4),
            survival_curve=[
                round(float(s), 4) for s in surv_out["survival"].squeeze(0).tolist()
            ],
            horizon_bins_months=[m * 3 for m in range(1, 13)],
            model_version=__version__,
        )
