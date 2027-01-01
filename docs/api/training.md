# Training

## The Trainer (`mulbio-train`)

The config-driven entry point. `mulbio-train <config.json>` calls
`train_from_config`, which resolves cohorts, verifies that the Tier-3 tensors
were built consistently, trains, evaluates, and writes a provenance-stamped
checkpoint.

::: mulbio.training.trainer

## Self-Supervised Training Utilities

::: mulbio.training.loops
