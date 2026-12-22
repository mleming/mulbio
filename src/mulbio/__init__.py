"""MulBio: Modality-specific JEPA models mapped onto a shared patient latent space."""
from __future__ import annotations

from mulbio.data.preprocessed import PairedMultimodalDataset, PreprocessedDirectoryDataset
from mulbio.hub import (
    MODEL_REGISTRY,
    ModelID,
    PretrainedSpec,
    download_weights,
    list_models,
    load_pretrained,
)
from mulbio.models.ehr_jepa import EHRJEPA
from mulbio.models.genomic_jepa import GenomicJEPA
from mulbio.models.heads import CensoredSurvivalHead, PhenotypeProbeHead
from mulbio.models.imaging_jepa import ImagingJEPA
from mulbio.models.latent_space import SharedLatentSpace

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "MODEL_REGISTRY",
    "ModelID",
    "PretrainedSpec",
    "list_models",
    "download_weights",
    "load_pretrained",
    "GenomicJEPA",
    "ImagingJEPA",
    "EHRJEPA",
    "SharedLatentSpace",
    "CensoredSurvivalHead",
    "PhenotypeProbeHead",
    "PreprocessedDirectoryDataset",
    "PairedMultimodalDataset",
]
