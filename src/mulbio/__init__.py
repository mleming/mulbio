"""Top-level `mulbio` package exports."""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from mulbio.api import ConditioningBundle, MulbioConfig, MulbioPipeline, TimedInput, build_pipeline
from mulbio.hub import MODEL_REGISTRY, ModelID, download_weights, load_pretrained
from mulbio.models.ehr_jepa import EHRJEPA
from mulbio.models.genomic_jepa import GenomicJEPA
from mulbio.models.imaging_jepa import ImagingJEPA
from mulbio.models.latent_space import SharedLatentSpace
from mulbio.models.predictor import ContinuousTimePredictor, FiLMConditioner

try:
    __version__ = _pkg_version("mulbio")
except PackageNotFoundError:  # pragma: no cover - source checkout without an install
    __version__ = "0.1.0"

__all__ = [
    "MODEL_REGISTRY",
    "ConditioningBundle",
    "ContinuousTimePredictor",
    "EHRJEPA",
    "FiLMConditioner",
    "GenomicJEPA",
    "ImagingJEPA",
    "ModelID",
    "MulbioConfig",
    "MulbioPipeline",
    "SharedLatentSpace",
    "TimedInput",
    "__version__",
    "build_pipeline",
    "download_weights",
    "load_pretrained",
]
