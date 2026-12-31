<p align="center">
  <img src="assets/logo.png" alt="MulBio beaver mascot" class="mulbio-hero-logo" width="180" />
</p>

# MulBio Python Documentation

**MulBio** (`pip install mulbio`) provides three modality-specific Joint-Embedding Predictive Architectures (JEPAs) for **Whole-Genome Sequencing**, **3D/2D Medical Imaging**, and **Longitudinal Electronic Health Records (EHR)** that project onto a unified patient latent space $Z$ for world-model trajectory rollouts and right-censored survival prediction.

- [Interactive Sandbox Demo](https://mleming.github.io/mulbio/)
- [Open-Source Datasets & Provenance](datasets.md)
- [Model Hub & Weight Downloader (`mulbio.hub`)](api/hub.md)

## Quickstart

```python
import torch
from mulbio import GenomicJEPA, ImagingJEPA, EHRJEPA, SharedLatentSpace, CensoredSurvivalHead

# 1. Encode each available patient modality independently
genomic_jepa = GenomicJEPA(embed_dim=256)
z_g = genomic_jepa.encode(
    positions=torch.arange(0, 1024).unsqueeze(0) * 150,
    dosages=torch.zeros(1, 1024),
)

# 2. Project onto the shared patient latent manifold Z (supports missing modalities)
shared_space = SharedLatentSpace(shared_dim=256)
z_patient = shared_space.fuse(z_genomic=z_g)

# 3. Roll trajectory forward & verify Mahalanobis manifold coherence
z_future = shared_space.rollout_trajectory(z_patient, horizon_months=12.0)
check = shared_space.mahalanobis_check(z_future)

# 4. Predict right-censored survival curve S(t | z)
survival_head = CensoredSurvivalHead(latent_dim=256, num_bins=12)
pred = survival_head(z_future)
print("36-month cumulative risk:", pred["risk_score"].item())
```
