"""Hugging Face Hub registry and pretrained checkpoint loader for MulBio JEPA models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from mulbio.models.ehr_jepa import EHRJEPA
from mulbio.models.genomic_jepa import GenomicJEPA
from mulbio.models.heads import CensoredSurvivalHead
from mulbio.models.imaging_jepa import ImagingJEPA
from mulbio.models.latent_space import SharedLatentSpace

ModelID = Literal[
    "mulbio-genomic-jepa-base",
    "mulbio-imaging-jepa-base",
    "mulbio-ehr-jepa-base",
    "mulbio-shared-latent-v1",
    "mulbio-survival-head-v1",
    "mulbio-imaging-decoder-v1",
    "mulbio-ehr-tab-decoder-v1",
    "mulbio-ehr-txt-decoder-v1",
    "mulbio-genomic-decoder-v1",
]


@dataclass(frozen=True)
class PretrainedSpec:
    """Specification mapping a MulBio identifier to a Hugging Face Hub repository.

    Attributes:
        repo_id: Hugging Face Hub repository slug (`<namespace>/<repo>`).
        modality: Modality branch or shared latent/readout head category.
        embed_dim: Internal encoder representation dimension.
        shared_dim: Common patient latent space dimension (`Z`).
        filename: Checkpoint filename stored inside the Hugging Face repo.
        training_datasets: Summary of open/credentialed cohorts used in pretraining.
    """

    repo_id: str
    modality: Literal[
        "genomics",
        "imaging",
        "ehr",
        "latent_space",
        "survival_head",
        "imaging_decoder",
        "tabular_decoder",
        "text_decoder",
        "genomic_decoder",
    ]
    embed_dim: int = 256
    shared_dim: int = 256
    filename: str = "model.safetensors"
    training_datasets: tuple[str, ...] = ()


MODEL_REGISTRY: dict[ModelID, PretrainedSpec] = {
    "mulbio-genomic-jepa-base": PretrainedSpec(
        repo_id="mulbio/genomic-jepa-base",
        modality="genomics",
        embed_dim=256,
        shared_dim=256,
        training_datasets=("1000 Genomes 30x High-Coverage GRCh38",),
    ),
    "mulbio-imaging-jepa-base": PretrainedSpec(
        repo_id="mulbio/imaging-jepa-base",
        modality="imaging",
        embed_dim=256,
        shared_dim=256,
        training_datasets=("OASIS-3", "ABIDE I & II"),
    ),
    "mulbio-ehr-jepa-base": PretrainedSpec(
        repo_id="mulbio/ehr-jepa-base",
        modality="ehr",
        embed_dim=256,
        shared_dim=256,
        training_datasets=("MIMIC-IV", "eICU-CRD"),
    ),
    "mulbio-shared-latent-v1": PretrainedSpec(
        repo_id="mulbio/shared-latent-v1",
        modality="latent_space",
        embed_dim=256,
        shared_dim=256,
        training_datasets=("Cross-modal paired bridge alignment",),
    ),
    "mulbio-survival-head-v1": PretrainedSpec(
        repo_id="mulbio/survival-head-v1",
        modality="survival_head",
        embed_dim=256,
        shared_dim=256,
        training_datasets=("MIMIC-IV", "OASIS-3"),
    ),
    # Conditioned decoders: without these, nothing can be synthesised from Z.
    "mulbio-imaging-decoder-v1": PretrainedSpec(
        repo_id="mulbio/imaging-decoder-v1",
        modality="imaging_decoder",
        training_datasets=("OASIS-3", "ADNI", "ABIDE I & II"),
    ),
    "mulbio-ehr-tab-decoder-v1": PretrainedSpec(
        repo_id="mulbio/ehr-tab-decoder-v1",
        modality="tabular_decoder",
        training_datasets=("MIMIC-IV", "eICU-CRD"),
    ),
    "mulbio-ehr-txt-decoder-v1": PretrainedSpec(
        repo_id="mulbio/ehr-txt-decoder-v1",
        modality="text_decoder",
        training_datasets=("MIMIC-IV-Note",),
    ),
    "mulbio-genomic-decoder-v1": PretrainedSpec(
        repo_id="mulbio/genomic-decoder-v1",
        modality="genomic_decoder",
        training_datasets=("1000 Genomes 30x High-Coverage GRCh38",),
    ),
}


def list_models() -> list[PretrainedSpec]:
    """Return metadata specifications for all registered MulBio models.

    Returns:
        List of `PretrainedSpec` entries registered in `MODEL_REGISTRY`.
    """
    return list(MODEL_REGISTRY.values())


def instantiate_architecture(model_id: ModelID) -> nn.Module:
    """Instantiate an uninitialized MulBio PyTorch module matching `model_id`.

    Args:
        model_id: Registered MulBio model identifier.

    Returns:
        Uninitialized `torch.nn.Module` corresponding to `model_id`.

    Raises:
        ValueError: If `model_id` is not present in `MODEL_REGISTRY`.
    """
    if model_id not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_id '{model_id}'. Valid options: {list(MODEL_REGISTRY)}"
        )

    spec = MODEL_REGISTRY[model_id]
    if spec.modality == "genomics":
        return GenomicJEPA(embed_dim=spec.embed_dim)
    if spec.modality == "imaging":
        return ImagingJEPA(embed_dim=spec.embed_dim)
    if spec.modality == "ehr":
        return EHRJEPA(embed_dim=spec.embed_dim)
    if spec.modality.endswith("_decoder"):
        raise ValueError(
            f"'{model_id}' is a conditioned decoder; build it through "
            "`mulbio.pipeline.load_models(decoders=...)`, which knows its output shape."
        )
    if spec.modality == "latent_space":
        return SharedLatentSpace(
            genomic_dim=spec.embed_dim,
            imaging_dim=spec.embed_dim,
            ehr_dim=spec.embed_dim,
            shared_dim=spec.shared_dim,
        )
    return CensoredSurvivalHead(latent_dim=spec.shared_dim)


def download_weights(
    model_id: ModelID,
    revision: str = "main",
    cache_dir: Path | str | None = None,
    token: str | None = None,
) -> Path:
    """Download pretrained `.safetensors` weights for `model_id` from Hugging Face Hub.

    Args:
        model_id: Registered MulBio model identifier.
        revision: Git branch, tag, or commit hash on Hugging Face Hub.
        cache_dir: Optional directory path where weights should be cached locally.
        token: Optional Hugging Face token for private/gated model repositories.

    Returns:
        Local `Path` pointing to the downloaded `.safetensors` checkpoint.

    Raises:
        ValueError: If `model_id` is not registered in `MODEL_REGISTRY`.
    """
    if model_id not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_id '{model_id}'. Valid options: {list(MODEL_REGISTRY)}"
        )

    spec = MODEL_REGISTRY[model_id]
    downloaded = hf_hub_download(
        repo_id=spec.repo_id,
        filename=spec.filename,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        token=token,
    )
    return Path(downloaded)


def load_pretrained(
    model_id: ModelID,
    device: str | torch.device = "cpu",
    revision: str = "main",
    cache_dir: Path | str | None = None,
    strict: bool = True,
) -> nn.Module:
    """Download weights from Hugging Face Hub and return an initialized MulBio model.

    Args:
        model_id: Registered MulBio model identifier.
        device: Target PyTorch device (`"cpu"`, `"cuda"`, or `"mps"`).
        revision: Hugging Face Hub branch, tag, or commit SHA.
        cache_dir: Optional local cache directory override.
        strict: Enforce exact state-dict parameter key matching.

    Returns:
        Initialized PyTorch module moved to `device` and set to `.eval()` mode.
    """
    model = instantiate_architecture(model_id)
    ckpt_path = download_weights(
        model_id=model_id, revision=revision, cache_dir=cache_dir
    )
    state_dict = load_file(str(ckpt_path), device=str(device))
    model.load_state_dict(state_dict, strict=strict)
    return model.to(device).eval()
