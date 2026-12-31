"""Pydantic request/response validation schemas for the Google Cloud Run MulBio API."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class GenomicPayload(BaseModel):
    """Genomic variant window input (e.g., 1000 Genomes coordinates and diploid dosages)."""

    positions: list[int] = Field(
        ..., min_length=64, max_length=4096, description="Base-pair coordinates."
    )
    dosages: list[float] = Field(
        ...,
        min_length=64,
        max_length=4096,
        description="Diploid alt dosages (0, 1, 2).",
    )

    @model_validator(mode="after")
    def check_equal_lengths(self) -> GenomicPayload:
        if len(self.positions) != len(self.dosages):
            raise ValueError("positions and dosages must have identical length.")
        return self


class ImagingPayload(BaseModel):
    """Flattened 3D neuroimaging patch summary or downsampled MRI grid."""

    patches: list[list[float]] = Field(
        ...,
        min_length=4,
        max_length=256,
        description="List of 3D image patch vectors (each length 512 for 1x8x8x8 patches).",
    )


class EHREventItem(BaseModel):
    """Single timestamped clinical concept & measurement."""

    code_id: int = Field(..., ge=1, lt=4096)
    value: float = Field(0.0, ge=-25.0, le=25.0)
    hours_from_admission: float = Field(..., ge=0.0, le=87600.0)


class PredictRequest(BaseModel):
    """Multimodal patient input sent from the github.io sandbox to Google Cloud Run."""

    genomics: GenomicPayload | None = None
    imaging: ImagingPayload | None = None
    ehr: list[EHREventItem] | None = Field(default=None, max_length=512)
    rollout_horizon_months: float = Field(default=12.0, ge=0.0, le=120.0)

    @model_validator(mode="after")
    def ensure_at_least_one_modality(self) -> PredictRequest:
        if self.genomics is None and self.imaging is None and self.ehr is None:
            raise ValueError(
                "Provide at least one modality (`genomics`, `imaging`, or `ehr`)."
            )
        return self


class PredictResponse(BaseModel):
    """Inference output returned to the interactive github.io web application."""

    active_modalities: list[str]
    latent_preview: list[float]
    latent_2d_projection: list[float]
    mahalanobis_distance: float
    in_distribution: bool
    risk_score: float
    survival_curve: list[float]
    horizon_bins_months: list[int]
    model_version: str
