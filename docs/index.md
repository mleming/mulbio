<p align="center">
  <img src="assets/logo.png" alt="MulBio beaver mascot" class="mulbio-hero-logo" width="180" />
</p>

# MulBio Python Documentation

**MulBio** (`pip install mulbio`) provides three modality-specific Joint-Embedding Predictive Architectures (JEPAs) for **Whole-Genome Sequencing**, **3D/2D Medical Imaging**, and **Longitudinal Electronic Health Records (EHR)** that project onto a unified patient latent space $Z$ for world-model trajectory rollouts and right-censored survival prediction.

Each trunk learns by predicting representations rather than reconstructing inputs: a stop-gradient EMA copy of the encoder supplies the targets, so there is no pixel-space decoder and no contrastive negatives.

- [Interactive Sandbox Demo](https://mleming.github.io/mulbio/)
- [Open-Source Datasets & Provenance](datasets.md)
- [Benchmarks & External Comparisons](benchmarks.md)
- [Model Hub & Weight Downloader (`mulbio.hub`)](api/hub.md)

Requires Python 3.10 or newer.

## Quickstart

```python
import torch
from mulbio import EHRJEPA, ImagingJEPA, SharedLatentSpace
from mulbio.models.heads import CensoredSurvivalHead

# 1. Encode each available patient modality independently
imaging = ImagingJEPA(embed_dim=256, patch_size=8)
z_i = imaging.encode(torch.randn(1, 1, 64, 64, 64))

ehr = EHRJEPA(embed_dim=256)
z_e = ehr.encode(
    code_ids=torch.randint(1, 500, (1, 32)),
    values=torch.randn(1, 32),
    timestamps=torch.arange(32, dtype=torch.float32).unsqueeze(0),
)

# 2. Project onto the shared patient latent manifold Z (supports missing modalities)
shared_space = SharedLatentSpace(shared_dim=256)
z_patient = shared_space.fuse(z_imaging=z_i, z_ehr=z_e)

# 3. Roll trajectory forward & verify Mahalanobis manifold coherence
z_future = shared_space.rollout_trajectory(z_patient, horizon_months=12.0)
check = shared_space.mahalanobis_check(z_future)

# 4. Predict right-censored survival curve S(t | z)
survival_head = CensoredSurvivalHead(latent_dim=256, num_bins=12)
pred = survival_head(z_future)
print("36-month cumulative risk:", pred["risk_score"].item())
```

`fuse` takes whatever is present, so a subject with imaging but no EHR needs no placeholder tensor — which is the common case in real cohorts.

### Encoding genomes

The genomic trunk takes compiled window sets rather than a flat variant list, because a 50 kb window is a *set* of co-located variants and the trunk pools it permutation-invariantly:

```python
from mulbio import GenomicJEPA

genomic = GenomicJEPA(embed_dim=256, block_size=64)
z_g = genomic.encode_windows(
    window_coords=window_coords,      # (B, W)
    window_valid_mask=window_valid,   # (B, W)
    token_ids=token_ids,              # (B, W, block_size)
    dosages=dosages,                  # (B, W, block_size)
    ntv3_deltas=ntv3_deltas,          # (B, W, block_size, ntv3_dim)
    is_ntv3_only=is_ntv3_only,        # (B, W, block_size)
    token_mask=token_mask,            # (B, W, block_size)
)
```

Those tensors are what `3_tensorize.py` writes. `GenomicJEPA.encode(positions, dosages)` exists for callers holding only a flat variant list, but it fabricates the fields it lacks — hashing positions into token ids and zeroing the functional vectors — so it is **not** interchangeable with the above for a trained model. See [the API reference](api/models.md) for the full warning.

## Training a model

Training is config-driven and ships as a console script:

```bash
mulbio-train configs/stage1_im_brain_auto.json
```

Equivalently `python -m mulbio.training.trainer <config>` without installing, or under `torchrun` for multi-GPU:

```bash
torchrun --nproc_per_node=4 -m mulbio.training.trainer configs/stage1_im_brain_auto.json
```

The config names the modality, the cohorts and the split policy; `dataset: "auto"` discovers every populated cohort under `datasets/`. Before training starts, the trainer verifies that the tensors it is about to read were built consistently — one text tokenizer, one age-prefix mode, one tabular vocabulary size — and refuses rather than training on a silent mixture of two id spaces.

## Data layout

Cohorts are built in three tiers under `datasets/<cohort>/`:

| Tier | Holds | Produced by |
| :--- | :--- | :--- |
| `1_raw/` | Exactly what the source distributed, unmodified | `1_download.py` |
| `2_preprocessed/` | Harmonized, de-identified intermediate files | `2_preprocess.py` |
| `3_tensor/` | Per-subject `.pt` tensors the loaders read | `3_tensorize.py` |

Tier-2 and Tier-3 filenames carry their own timing, as `YYYY-MM-DD[THHMM]_d±NNNNN_<descriptor>`, so a file's position in a subject's timeline survives being moved or copied. See [Datasets & Governance](datasets.md).

## Where things live

| Module | Contents |
| :--- | :--- |
| [`mulbio.models`](api/models.md) | The three JEPA trunks, the shared latent space, and the outcome heads |
| [`mulbio.data`](api/data.md) | Dataset classes, the tensorizer, and the genomic/EHR vocabularies |
| [`mulbio.training`](api/training.md) | The trainer and its loop utilities |
| [`mulbio.hub`](api/hub.md) | Checkpoint download and publication |
