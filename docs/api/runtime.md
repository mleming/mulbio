# Runtime & Orchestration

Entry points, configuration handling, device and distributed setup, and the provenance stamped onto every checkpoint.

## Entry Points

### `cli`

::: mulbio.cli

### `api`

::: mulbio.api

### `submit`

::: mulbio.submit

### `runner`

::: mulbio.runner

## Pipelines & Configuration

### `pipeline`

::: mulbio.pipeline

### `stage_config`

::: mulbio.stage_config

### `config_schema`

Validation of trainer configs, including the keys a run would otherwise ignore silently.

::: mulbio.config_schema

### `inputs`

::: mulbio.inputs

## Execution & Provenance

### `device`

Device resolution shared by every entry point.

::: mulbio.device

### `distributed`

torchrun setup and the dispatch wrapper around each trunk.

::: mulbio.distributed

### `provenance`

What a checkpoint records about the data it was trained on.

::: mulbio.provenance
