"""Modality-specific dataset loaders and auto-discovering preprocessed directory datasets."""

from mulbio.data.ehr import EHRSequenceDataset, EHRVisitEvent
from mulbio.data.genomics import GenomicWindowDataset, compress_variant_sets
from mulbio.data.imaging import VolumePatchDataset, extract_3d_patches
from mulbio.data.preprocessed import (
    ModalityCode,
    PairedMultimodalDataset,
    PreprocessedDirectoryDataset,
    SubjectArtifact,
    discover_subjects,
)

__all__ = [
    "GenomicWindowDataset",
    "compress_variant_sets",
    "VolumePatchDataset",
    "extract_3d_patches",
    "EHRVisitEvent",
    "EHRSequenceDataset",
    "ModalityCode",
    "SubjectArtifact",
    "discover_subjects",
    "PreprocessedDirectoryDataset",
    "PairedMultimodalDataset",
]
