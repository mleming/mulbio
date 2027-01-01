# Training

The config-driven entry point and the loop utilities it uses. `mulbio-train <config.json>` calls `train_from_config`, which resolves cohorts, verifies that the Tier-3 tensors were built consistently, trains, evaluates, and writes a provenance-stamped checkpoint.

## `trainer`

::: mulbio.training.trainer

## `loops`

::: mulbio.training.loops
