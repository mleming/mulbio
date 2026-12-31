"""
Top-level `mulbio` package exports, resolved lazily.

These names all live in torch-dependent modules, so importing them eagerly made
`import mulbio` cost a full torch import. That is wrong for two reasons beyond
startup time: `scripts/build_pages_assets.py --validate-only` is meant to run on
nothing but the standard library (the Pages deploy job gates on it without
installing the render stack), and `mulbio --help` paid for torch before it could
print anything.

PEP 562 module `__getattr__` keeps every name working exactly as before -
`from mulbio import EHRJEPA` and `mulbio.EHRJEPA` both resolve on first use - while
`import mulbio` itself touches only the standard library.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import TYPE_CHECKING, Any

try:
    __version__ = _pkg_version("mulbio")
except PackageNotFoundError:  # pragma: no cover - source checkout without an install
    __version__ = "0.1.0"

# Exported name -> the module that defines it.
_EXPORTS: dict[str, str] = {
    "ConditioningBundle": "mulbio.api",
    "MulbioConfig": "mulbio.api",
    "MulbioPipeline": "mulbio.api",
    "TimedInput": "mulbio.api",
    "build_pipeline": "mulbio.api",
    "MODEL_REGISTRY": "mulbio.hub",
    "ModelID": "mulbio.hub",
    "download_weights": "mulbio.hub",
    "load_pretrained": "mulbio.hub",
    "EHRJEPA": "mulbio.models.ehr_jepa",
    "GenomicJEPA": "mulbio.models.genomic_jepa",
    "ImagingJEPA": "mulbio.models.imaging_jepa",
    "SharedLatentSpace": "mulbio.models.latent_space",
    "ContinuousTimePredictor": "mulbio.models.predictor",
    "FiLMConditioner": "mulbio.models.predictor",
}

if TYPE_CHECKING:  # so type checkers and IDEs still see the real symbols
    from mulbio.api import (
        ConditioningBundle,
        MulbioConfig,
        MulbioPipeline,
        TimedInput,
        build_pipeline,
    )
    from mulbio.hub import MODEL_REGISTRY, ModelID, download_weights, load_pretrained
    from mulbio.models.ehr_jepa import EHRJEPA
    from mulbio.models.genomic_jepa import GenomicJEPA
    from mulbio.models.imaging_jepa import ImagingJEPA
    from mulbio.models.latent_space import SharedLatentSpace
    from mulbio.models.predictor import ContinuousTimePredictor, FiLMConditioner


def __getattr__(name: str) -> Any:
    """Import the defining module on first access (PEP 562)."""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'mulbio' has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value  # cache, so later lookups skip this path
    return value


def __dir__() -> list[str]:
    return sorted(__all__)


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
