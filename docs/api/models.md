# Models

The three modality trunks, the shared latent space they project onto, the outcome heads, and the decoder stack used for generative work.

## JEPA Trunks

### `genomic_jepa`

Hierarchical set-token trunk over 50 kb genomic windows.

::: mulbio.models.genomic_jepa

### `imaging_jepa`

ViT trunk over 3D volume patches.

::: mulbio.models.imaging_jepa

### `ehr_jepa`

Continuous-time event trunk for tabular and note streams.

::: mulbio.models.ehr_jepa

### `base`

Shared JEPA machinery: the forward-output container, the latent predictor, EMA target cloning, and the variance floor.

::: mulbio.models.base

### `predictor`

The latent predictor mapping context tokens onto target positions.

::: mulbio.models.predictor

### `good_views`

The multi-view agreement head used by every trunk's `forward_views`.

::: mulbio.models.good_views

## Shared Latent Space & Fusion

### `latent_space`

Projection onto the common patient latent, trajectory rollout, and the Mahalanobis coherence check.

::: mulbio.models.latent_space

### `fusion`

::: mulbio.models.fusion

### `fusion_objective`

::: mulbio.models.fusion_objective

## Outcome Heads

### `heads`

Right-censored survival and phenotype probes.

::: mulbio.models.heads

## Decoders & Generative Stack

### `cvae_decoders`

::: mulbio.models.cvae_decoders

### `procrustes_align`

::: mulbio.models.procrustes_align

### `spatial_autoencoder`

::: mulbio.models.spatial_autoencoder

### `spatial_flow_decoder`

::: mulbio.models.spatial_flow_decoder

### `text_decoder`

::: mulbio.models.text_decoder

### `text_encoder`

::: mulbio.models.text_encoder
