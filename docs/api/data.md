# Data

Dataset classes, the tiered ETL, and the vocabularies that keep ids comparable across cohorts.

## Datasets & Loaders

### `preprocessed`

Auto-discovering datasets over the Tier-2 tree.

::: mulbio.data.preprocessed

### `dataset`

::: mulbio.data.dataset

### `genomics`

::: mulbio.data.genomics

### `imaging`

::: mulbio.data.imaging

### `ehr`

::: mulbio.data.ehr

### `collate`

::: mulbio.data.collate

## Tensorization & Layout

### `tensorize`

The shared Tier-3 tensorizer every cohort's `3_tensorize.py` calls.

::: mulbio.data.tensorize

### `utils`

Tier paths, the temporal filename contract, and the provenance checks run before training.

::: mulbio.data.utils

### `discovery`

Resolution of `dataset: "auto"` into populated cohorts.

::: mulbio.data.discovery

## Vocabularies & Views

### `ehr_tab_vocab`

The cross-cohort tabular feature vocabulary, and the size stamped into Tier-3.

::: mulbio.data.ehr_tab_vocab

### `ehr_tab_utils`

::: mulbio.data.ehr_tab_utils

### `genomic_views`

::: mulbio.data.genomic_views

### `genomics_utils`

::: mulbio.data.genomics_utils

### `variant_annotation`

The per-variant functional slot, including CADD acquisition.

::: mulbio.data.variant_annotation

### `cadd_hf`

Pre-cached CADD lookups fetched from the Hugging Face Hub, sharded by chromosome to avoid the ~81.5 GB whole-genome download.

::: mulbio.data.cadd_hf

### `image_augment`

::: mulbio.data.image_augment

## Splits, Survival & Demographics

### `splits`

::: mulbio.data.splits

### `official_splits`

::: mulbio.data.official_splits

### `survival`

::: mulbio.data.survival

### `demographics`

::: mulbio.data.demographics
