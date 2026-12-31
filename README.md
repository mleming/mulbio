# MulBio

**A multimodal biomedical world model: four JEPA encoders, one patient latent space.**

[![CI](https://github.com/mleming/mulbio/actions/workflows/ci.yml/badge.svg)](https://github.com/mleming/mulbio/actions/workflows/ci.yml)
[![Pages](https://github.com/mleming/mulbio/actions/workflows/publish-pages.yaml/badge.svg)](https://github.com/mleming/mulbio/actions/workflows/publish-pages.yaml)
[![PyPI](https://img.shields.io/pypi/v/mulbio.svg)](https://pypi.org/project/mulbio/)
[![Python](https://img.shields.io/pypi/pyversions/mulbio.svg)](https://pypi.org/project/mulbio/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

[**Live results**](https://mleming.github.io/mulbio/experiments/) ·
[**API reference**](https://mleming.github.io/mulbio/api/) ·
[**Data pipeline**](datasets/README.md) ·
[**Scripts**](scripts/README.md)

> [!NOTE]
> Early development. Interfaces, checkpoints and schemas are still moving.

MulBio trains four modality-specific **Joint-Embedding Predictive Architectures (JEPAs)** — over
whole-genome sequencing (`gen`), medical imaging (`im`), clinical notes (`ehr_txt`) and structured
longitudinal EHR (`ehr_tab`) — and projects all four onto a shared, time-anchored patient latent
space $Z$. Two things follow from putting heterogeneous records on one manifold:

1. **Cross-modal synthesis.** Decode a point in $Z$ into a modality the patient never had measured —
   synthetic imaging conditioned on genomics and clinical history, or missing-modality imputation
   grounded in real patient geometry.
2. **Longitudinal and counterfactual modelling.** Roll the latent forward in continuous time
   ($\Delta z$ over elapsed $\Delta t$), perturb it, and read out right-censored survival — with a
   Mahalanobis check flagging trajectories that have drifted off the training manifold.

MulBio ships code and weights only. Every cohort it trains on is access-controlled by its own
custodian; this repository contains the ETL to process them once you have access.

---

## Quick start

No data or GPU required — this trains every stage end to end on a simulated cohort in about a minute:

```bash
git clone https://github.com/mleming/mulbio && cd mulbio

python3 -m venv .venv && source .venv/bin/activate   # see the note below
pip install -e ".[dev,api,pages]"

pytest                                           # ~2 min on CPU
python3 scripts/build_pages_assets.py            # all 5 stages + held-out metrics -> web/data/
python3 trainer.py configs/smoke_gen_1000g.json  # a single JEPA trunk on synthetic input
```

> **Use a virtual environment.** Python installed by Homebrew, or by a Linux package
> manager, is marked externally managed under [PEP 668](https://peps.python.org/pep-0668/):
> `pip install` into it fails with `externally-managed-environment`. The `venv` line
> above avoids that. If you hit it anyway, that is what it means — prefer a venv over
> `--break-system-packages`, which can damage the system Python.


Then open [`web/index.html`](web/index.html) locally, or browse the published build at
[mleming.github.io/mulbio/experiments](https://mleming.github.io/mulbio/experiments/).

## Repository layout

| Path | What lives there |
| ----- | ----- |
| [`src/mulbio/models/`](src/mulbio/models) | The four JEPA trunks, `SharedLatentSpace`, fusion block, CVAE decoders, survival head |
| [`src/mulbio/data/`](src/mulbio/data) | Tier-3 loaders, subject-level splits, collation, genomic/EHR feature utilities |
| [`src/mulbio/eval/`](src/mulbio/eval) | Leaderboard and [clinical readout metrics](src/mulbio/eval/clinical.py) (probes, C-index, Brier, PSNR/SSIM) |
| [`datasets/<cohort>/`](datasets) | Per-cohort ETL: `1_download.py` → `2_preprocess.py` → `3_tensorize.py` |
| [`configs/`](configs) | Training configs consumed by [`trainer.py`](trainer.py) |
| [`scripts/`](scripts) | [Job launcher](scripts/submit_job.py), [HF Hub publisher](scripts/upload_hf.py), [TUI viewers](scripts/README.md), Pages asset builder |
| [`web/`](web) | GitHub Pages site; [`web/data/`](web/data) holds committed per-stage metrics and figures |
| [`cloud_api/`](cloud_api) | FastAPI inference service for Cloud Run |

## Architecture

```mermaid
flowchart LR
    subgraph Modality_JEPAs ["1. Four Modality-Specific Self-Supervised JEPAs"]
        direction TB
        G_IN["Genomics (gen)<br/>WGS / Variant Windows & Sets"] --> G_ENC["Genomic JEPA<br/>(Variant Set Trunk + EMA Target)"]
        I_IN["Medical Imaging (im)<br/>3D Brain MRI / Radiology Patches"] --> I_ENC["Imaging JEPA<br/>(3D/2D-ViT Trunk + EMA Target)"]
        T_IN["EHR Clinical Text (ehr_txt)<br/>Discharge, Radiology & Clinical Notes"] --> T_ENC["EHR Text JEPA<br/>(Narrative Trunk + EMA Target)"]
        E_IN["EHR Tabular (ehr_tab)<br/>Labs, Vitals, Medications & ICD"] --> E_ENC["EHR Tabular JEPA<br/>(Temporal Event Trunk + EMA Target)"]
    end

    subgraph Shared_Manifold ["2. Time-Anchored Patient Latent Space (Z)"]
        direction TB
        G_ENC -- "Proj_G(z_g)" --> Z(("Shared Latent<br/>Manifold Z(t)<br/>(R^d)"))
        I_ENC -- "Proj_I(z_i, Δt)" --> Z
        T_ENC -- "Proj_T(z_txt, Δt)" --> Z
        E_ENC -- "Proj_E(z_tab, Δt)" --> Z
    end

    subgraph Outcomes ["3. Primary Downstream Outcomes"]
        direction TB
        Z -- "Cross-Modal Latent Translation" --> SYNTH["Synthetic Data Generation<br/>(Decode Z -> Target Modality)"]
        Z -- "Direct JEPA Latent Modification (z + Δz)" --> LONG["Longitudinal Outcome Modeling<br/>(Trajectory Rollout, Survival & Reality Check)"]
    end
```

### Design principles

1. **Four modality-specific trunks.** Separating structured event streams (`ehr_tab`) from
   unstructured narratives (`ehr_txt`), alongside `im` and `gen`, lets each encoder pretrain on its
   largest native corpus. All four use masked latent prediction against a stop-gradient EMA target
   encoder, plus a VICReg variance floor to prevent collapse. `ehr_tab` and `ehr_txt` share the
   [`EHRJEPA`](src/mulbio/models/ehr_jepa.py) implementation with separate weights and vocabularies.

   Tokenisation, value handling, positional encoding and the self-supervised objective differ
   per modality — see [Modality encoders](#modality-encoders) for the comparison.

2. **Graceful missing modalities.** Projection adapters in
   [`SharedLatentSpace`](src/mulbio/models/latent_space.py) align every trunk onto $Z$, so a patient
   with any subset of 1 to 4 modalities maps into the same manifold. The published
   [Stage 2 figure](https://mleming.github.io/mulbio/experiments/) quantifies what each missing
   modality costs.

3. **Synthesis by cross-modal translation.** Frozen-JEPA-conditioned decoders
   ([`cvae_decoders.py`](src/mulbio/models/cvae_decoders.py)) map $Z$ back into a target modality,
   enabling privacy-aware synthetic cohorts and missing-modality imputation.

4. **Latent-space world modelling.** Rather than autoregressively simulating raw pixels or tokens,
   MulBio applies continuous-time dynamics directly to $z \in Z$
   ($z_{t+\Delta t} = f_{\text{JEPA}}(z_t, \Delta t, a_t)$), pairing rollouts with Mahalanobis
   drift checks and discrete-time right-censored survival heads $h(t_k \mid z)$.

## Data pipeline and storage schema

Every cohort follows the same three-tier layout under `datasets/<cohort>/`, documented in full in
[`datasets/README.md`](datasets/README.md):

| Tier | Contents |
| ----- | ----- |
| `1_raw/` | Untouched upstream downloads — `.zip` archives, multi-sample `.vcf.gz`, bulk `.csv.gz`, BIDS trees |
| `2_preprocessed/` | Canonical-orientation NIfTI, extracted event tables, sparse variant calls |
| `3_tensor/` | Batchable `.pt` tensors, one directory per subject |

Tiers 2 and 3 both partition a patient into
`<subject_id>/{im/<body_part>,ehr_txt,ehr_tab,gen}/`, with chronologically sortable filenames
anchored to that subject's baseline $t_0$ (recorded in `subject_timeline.json`):

- **Episodic encounters** (`im/brain/`, `im/chest/`, `ehr_txt/`) —
  `YYYY-MM-DD[THHMM]_d+NNNNN_<desc>.pt`, e.g. `2008-05-08_d+00737_ses-m24_t1-mprage.pt`.
  Trajectories stay obvious in `ls`, while exact fractional `days_from_t0` lives inside every `.pt`,
  so HIPAA date-shifted cohorts (MIMIC-IV) align with real-date cohorts (ADNI).
- **Dense tabular streams** (`ehr_tab/`) — `YYYY-MM-DD_to_YYYY-MM-DD_trajectory.pt`, packing
  irregular event sequences with per-event `days_from_t0` vectors.
- **Time-invariant germline priors** (`gen/`) — `static_gen.pt`, conditioning both baseline
  synthesis and longitudinal transitions at every $t$.

Splits are **subject-level and stratified**, so no patient's visits can straddle train and test.
Subjects used to fit vocabularies, Set-BPE grammars and feature scalers during ETL are recorded in
`preprocessing_fit_manifest.json` and pinned to the training split, keeping those artifacts out of
the evaluation set.

### Published splits

A locally derived split is reproducible but private: no published baseline ever used it, so a
number computed on it is not directly comparable to a paper. Where a cohort publishes its own
split, MulBio honours it **by default**.

| | |
| --- | --- |
| Cohorts with a published split | `mimic_iv` — MIMIC-CXR-JPG `mimic-cxr-2.0.0-split.csv.gz`, already fetched by [`1_download.py`](datasets/mimic_iv/1_download.py) |
| Cohorts without one | `adni`, `oasis`, `abide`, `openneuro`, `ixi`, `eicu`, `hirid`, `1000_genomes`, `hgdp` — unchanged stratified hash split |
| Turn it off | `"data": {"use_official_split": false}` |

The published fold (`validate` is renamed `val`) is applied verbatim to every subject it names;
`data.ratios` then applies **only to the remainder**. This matters because coverage is partial —
MIMIC-IV holds far more EHR subjects than there are radiographs — so the subjects the published
split does not mention stay balanced among themselves:

```text
200 MIMIC subjects, 60 of them with radiographs, ratios 0.8/0.1/0.1
  published : 48 train / 6 val / 6 test   (placed verbatim)
  remaining : 112 train / 14 val / 14 test  (0.8/0.1/0.1 of the other 140)
```

Which split produced a file is recorded in it as `split_source`, and **verified on load**. A split
file written under one source is refused under another rather than silently reused, so switching
this setting cannot leave a stale partition in place:

```text
ValueError: Split file datasets/mimic_iv/3_tensor/splits_seed42.json does not match the
requested configuration (split_source: file='hash' requested='mimic_cxr_2.0.0').
```

Two further cases fail loudly rather than degrading to a local split, because a run that merely
*looks* comparable is worse than one that admits it is not: a cohort that publishes a split whose
file is absent, and a published file whose subject identifiers do not join the cohort's.

Multi-cohort pooling works across all loaders and [`trainer.py`](trainer.py) via a list:

```jsonc
// configs/pooled_brain_im.json
"dataset": ["adni", "oasis", "abide", "openneuro"]
```

## Modality encoders

Each modality has its own trunk, its own tokenisation and its own self-supervised objective.
They meet only in the shared latent space `Z` — nothing is concatenated upstream of it.

| | `im` | `gen` | `ehr_tab` | `ehr_txt` |
| :--- | :--- | :--- | :--- | :--- |
| **Tier-3 input** | `volume [1, D, H, W]`, 128³ grid | `static_gen.pt` — common variants tokenised against the fitted Set-BPE grammar, rare variants kept positionally | `values [T_bins, F]` + `obs_mask` | `input_ids` + `attention_mask`, pre-tokenised at Tier 3 |
| **Tokenisation** | Cubic patches (`patch_size=8`), flattened to `C·p³` vectors | `nn.Embedding` over grammar tokens, plus set-type and zygosity embeddings; learned prototypes for rare and reference windows; optional NTv3 projection | Flattened to events: `nn.Embedding` on the feature index | Default: `nn.Embedding(32768)` learned from scratch. Opt-in: a frozen pretrained trunk |
| **Value channel** | — (intensity is in the patch) | Dosage and zygosity carried as typed set elements | `nn.Linear(1, D)` on the **raw scalar** — no binning or one-hot | `attention_mask` (padding indicator only) |
| **Position / time** | Learned `pos_embed`, `max_patches=1024` | Fourier features over genomic coordinates, log-spaced from ~50 kb to ~250 Mb | `time_mlp(log1p(days_from_t0))` | `time_mlp(log1p(sequence position))`; clinical time enters as an `[age N y]` prefix in the text |
| **Trunk** | 4-layer transformer | Hierarchical set encoder: intra-window sets → window tokens → genome-wide summary registers | 3-layer transformer (`EHRJEPA`) | 3-layer transformer (`EHRJEPA`, separate weights) |
| **Objective** | Spatial masked-patch, 30% masked; or two co-occurring views with 3D crops (40–90%) and 15% masking | Masked window sets, 25% masked | Temporal forecasting: predict the final 25% of the horizon from earlier history | Same forecasting objective |

Four things in that table are worth reading twice, because they are easy to assume otherwise:

- **`ehr_tab` values are not binned.** A continuous lab value goes through a single
  `nn.Linear(1, D)` and is *added* to its feature embedding. Histogram or one-hot encoding of
  continuous values is a common alternative and was measured against this on a task built to
  favour it (feature-specific reference ranges, which is where binning should win): the scalar
  projection scored 0.771 AUROC against 0.741 at 16 bins and 0.693 at 64, with more bins
  monotonically worse. At these cohort sizes each bin embedding simply sees too little data.
- **`ehr_tab` and `ehr_txt` share the `EHRJEPA` class but not its weights**, and they are
  trained with separate vocabularies.
- **`ehr_txt` has no value channel.** The `attention_mask` occupies that slot, so the value
  pathway carries only a padding indicator for text.
- **A note's age is carried in its text, not its time channel.** `3_tensorize.py` prepends
  `[age N y] ` before tokenization, so the age reaches the encoder through the one channel it
  actually reads — and in the idiom clinical notes already use, which a pretrained clinical
  trunk has seen. Top-coded ages become `[age 90+ y]` rather than a literal 91, an unknown age
  yields no prefix rather than a fabricated one, and the mode is recorded per payload so a
  cohort cannot silently mix prefixed and unprefixed notes. Disable with `--no-age-prefix`.
- **The objectives differ in kind.** `im` and `gen` mask and reconstruct in latent space;
  `ehr_tab` and `ehr_txt` forecast forward in time. A number from one is not comparable to a
  number from another.

### Pretrained trunk for `ehr_txt`

By default `ehr_txt` is modelled by a randomly initialised embedding table feeding a 3-layer
transformer. At `embed_dim=256` and `vocab_size=32768` roughly 77% of that encoder's parameters
are the embedding table, leaving about 2.4M parameters of actual transformer to learn clinical
language from the cohort's own notes.

Tier-3 notes are already tokenised by a named HF tokenizer (MIMIC-IV defaults to
`emilyalsentzer/Bio_ClinicalBERT`) and every payload records which one under `tokenizer`. The ids
on disk are therefore exactly what the matching pretrained model expects, so its weights can be
adopted without re-running `3_tensorize.py`:

```jsonc
"model": {
  "modality": "ehr_txt",
  "embed_dim": 256,
  "text_encoder": "emilyalsentzer/Bio_ClinicalBERT",  // omit to keep the from-scratch trunk
  "text_encoder_trainable": false                     // true to fine-tune the backbone
}
```

A ready-made config is at [`configs/mimic_ehr_txt_pretrained.json`](configs/mimic_ehr_txt_pretrained.json).
Requires the `text` extra: `pip install "mulbio[text]"`.

- **Opt-in.** Omitting `model.text_encoder` leaves the from-scratch path exactly as it was, so
  existing `ehr_txt` checkpoints keep loading and `transformers` stays out of the training path.
- **One frozen copy.** The backbone is owned by `EHRJEPA`, not by the context encoder, because
  the EMA target is built with `copy.deepcopy` — a trunk held inside the encoder would be
  duplicated. Both encoders share the single frozen instance; only the trainable temporal stack
  is cloned.
- **Tokenizer agreement is enforced.** Training refuses to start if `model.text_encoder`
  disagrees with the `tokenizer` recorded in the cohort's tensors, since embeddings from one
  model over another's id space are meaningless.
- **Only the embedding source changes.** The value projection, time MLP, temporal transformer,
  JEPA masking and EMA target are untouched.

## Hardware

`--device auto` (the default everywhere) picks CUDA, then Apple MPS, then CPU.
Mixed precision, pinned host memory and TF32 matmuls switch on by themselves on
CUDA and stay off elsewhere. Pass `--device cpu` to force it.

Multi-GPU training runs under `torchrun`, which shards each epoch with a
`DistributedSampler` and all-reduces gradients; rank 0 alone writes checkpoints,
split snapshots and MLflow records:

```bash
torchrun --nproc_per_node=4 trainer.py configs/stage1_im_brain_auto.json
```

Optional `training` config keys: `matmul_precision` (`"high"` by default,
`"highest"` to keep strict fp32), `compile` (`torch.compile`, off by default --
it costs a warmup of minutes and recompiles on every new input shape), and
`ddp_find_unused_parameters`.

Stage-4 evaluation encodes `--encode-batch-size` subjects per forward pass (8 by
default); the result does not depend on it.

## Training stages

[`scripts/submit_job.py`](scripts/submit_job.py) is an arrow-key `curses` launcher and live `PGID`
tracker for detached `nohup` jobs, showing rough disk and runtime estimates per menu entry:

```bash
chmod +x scripts/submit_job.py && ./scripts/submit_job.py
```

| Stage | What it does | Typical cost | Direct command |
| ----- | ----- | ----- | ----- |
| **ETL** | Download, preprocess and tensorize a cohort | Varies by cohort | `python3 datasets/<cohort>/{1_download,2_preprocess,3_tensorize}.py` |
| **1 — JEPA trunks** | Pretrain one or more modality encoders | Cohort-dependent | `python3 trainer.py configs/oasis_im.json` |
| **2 — Fusion & predictor** | Train `SharedLatentSpace`, `ModalityFusionBlock` and the continuous-time predictor, under [`FusionObjective`](src/mulbio/models/fusion_objective.py) | 200 MB–1 GB, 5–30 min GPU | `python3 scripts/submit_job.py --stage2-only --head-ckpts im=checkpoints/toy_smoke_im/jepa_im.safetensors` |
| **3 — Decoders** | Train frozen-JEPA-conditioned CVAE decoders per modality | 500 MB–2 GB, 15–60 min GPU | `python3 scripts/submit_job.py --stage3-only --fusion-ckpt checkpoints/fusion_stage2/fusion_predictor.pt --modalities im` |
| **4 — Evaluation** | Load the real held-out test sets and the trained checkpoints, run the batteries, write `results/<model-id>/` | ~1 min CPU | `python3 scripts/run_stage4_eval.py --head-ckpts im=<ckpt> --fusion-ckpt <ckpt> --out results` |
| **5 — Pages** | Render `results/<model-id>/` into the site. Loads no model and needs no torch | seconds | `python3 scripts/build_pages_assets.py --results results/<model-id> --model-id <id>` |

Stage 1 writes `jepa_<head>.safetensors` into its configured `training.output_dir`, which is the
name stages 2 and 3 discover.

Stages 4 and 5 are separate programs that communicate only through a results folder.
Stage 4 is the only step that touches a model or a tensor; stage 5 reads the JSON it
wrote and renders it. A figure on the site can therefore only ever depict a number that
stage 4 measured on real held-out data. There is no synthetic cohort and no simulated
fallback anywhere in either: when the data is missing, both fail with a message naming
the directory they looked in.

### What Stage 1 does internally

The four trunks are trained **independently** — there is no ordering between them, and no trunk
consumes another's output. Each is a separate run of `trainer.py` with its own config.

Within a trunk there are two encoders, and only one of them is trained:

| | role | trained? | how it changes |
| :--- | :--- | :--- | :--- |
| `context_encoder` | **student** — sees the masked or earlier view | yes, by backprop | the optimizer step |
| `target_encoder` | **teacher** — sees the full or later view, stop-gradient | **no** | an EMA of the student |

[`clone_as_ema_target`](src/mulbio/models/base.py) deep-copies the context encoder and sets
`requires_grad = False` on every parameter, so no gradient ever reaches the teacher. It is updated
immediately after each optimizer step:

```python
scaler.step(optimizer)
scheduler.step()
ema_m = cosine_ema_momentum(global_step, total_steps, base_momentum=base_ema)
model.step_ema(momentum=ema_m)
```

Momentum is cosine-annealed from `training.ema_momentum` (default `0.996`) toward `1.0`, so the
teacher tracks the student closely at first and freezes as training converges — at `1.0` it stops
moving entirely.

**There is no separate teacher-training phase.** Student and teacher co-evolve in a single pass,
the teacher being a temporally smoothed copy of the student. This is the standard JEPA / BYOL /
DINO arrangement, and it is what distinguishes the method from **knowledge distillation**, where a
teacher genuinely is trained first, frozen, and then distilled from. The distinction matters for
reading the loss: the prediction target here is non-stationary by design, so Stage 1 loss curves
are not comparable across runs with different EMA schedules.

## Evaluation

### Controls

Two comparisons run on every build, in [`src/mulbio/eval/benchmarks.py`](src/mulbio/eval/benchmarks.py),
because each can invalidate every other number on the page and neither costs anything extra:

| Control | Compares | Fails when |
| --- | --- | --- |
| `random_encoder_control` | the trained stack against **architecturally identical, freshly initialised** weights, same probe and same split | training buys less than `margin` over an untrained encoder |
| `unimodal_ablation` | the fused latent against **its own best single modality** | fusion does not beat the best modality it was built from |

The random encoder is a demanding baseline rather than a formality: a random projection of a
structured input preserves a great deal, and in the synthetic smoke build it reaches R² ≈ 0.34–0.88
on its own. Self-supervised results have repeatedly collapsed when someone finally ran this.

The ablation is stronger evidence than any external baseline for the multimodal claim, because both
sides share the cohort, the split, the probe and the compute — there is no confound left to argue
about. It is scored on `severity`, which is driven by `genetic` (carried by `gen`) *and* written into
the imaging basis, so beating every single modality on it genuinely requires combining two. Scoring
it on age or sex would be meaningless: both are planted in the imaging signal alone, so no fusion
could win and the control would read red for a structural reason rather than a real one.

### What stage 2 optimises

The temporal terms in stage 2 constrain the *operator*: `rollout(z, 0)` is pinned to
`z`, and the rollout is required to drift smoothly thereafter. With `z` on both sides,
**none of them references the modality inputs**, so they are satisfied by any
representation at all — a constant included — and gave the fusion block no reason to
carry information. Measured on a planted probe, stage-2 training used to *degrade* the
fused latent from R² 0.741 to 0.627 while imaging alone held 0.980.

[`FusionObjective`](src/mulbio/models/fusion_objective.py) supplies the missing half:

| Term | What it does |
| --- | --- |
| **Cross-modal reconstruction** | decodes `z_fused` back to each modality's latent **through that modality's own head**, so the shared latent carries the content (the anatomy) while modality-specific appearance — scanner, acquisition, coding idiom — is regenerated by the head instead of being memorised into the shared space. Targets are detached and standardised per modality, so a large-scale latent cannot dominate by magnitude alone. |
| **VICReg floor** | a variance hinge and covariance penalty on `z_fused`, the same anti-collapse pair the JEPA trunks use. Reconstruction alone can still be gamed by a low-rank solution; the floor makes dimensional collapse costly. |

`sample_input_masks` optionally drops modalities from the fusion *input* while still
reconstructing all of them, so the fused latent has to infer a missing modality from
the others. It is off by default.

Measured effect on the synthetic build (220 subjects, 14 epochs), against the same
untrained-encoder control:

```text
                          objective off      objective on
random_encoder_age       0.561 vs 0.827    0.859 vs 0.827   <- loses to random, then beats it
unimodal_ablation        0.584 vs 0.067    0.843 vs 0.067
```

### Imaging resolution

`ImagingLatentCVAE` resamples every volume onto `base_grid`, and that single number
decides what the model can represent at all. Structure finer than twice the new voxel
size is not attenuated but **unrepresentable** — no decoder, however good, recovers
it. Over a 192 mm field of view:

| `base_grid` | mm/voxel | finest resolvable | voxels kept | resolves |
| ---: | ---: | ---: | ---: | --- |
| **128** (default, = ETL) | 1.50 | 3 mm | 100% | cortical thickness |
| 64 | 3.00 | 6 mm | 12.5% | sulcal folding, not cortex |
| 32 | 6.00 | 12 mm | 1.6% | neither |

Measured detail retention through a 128³ → *N* → 128³ round trip: at 64 it keeps 52%
of 12 mm features, 7% of 6 mm, and 2% of 3 mm.

The stage-3 training default was 32, discarding 98.4% of every stored volume with no
message, so a run could report a clean reconstruction loss while being physically
unable to resolve the atrophy it was built to measure. It now defaults to 128 — the
resolution the ETL already writes — and any downsample emits a one-off warning naming
what it cost. Lower it only when VRAM forces it.

Cost at `base_ch=32`, batch 2, measured: 128³ is 39.2 M parameters and ~537 MB of
activations against 4.1 M and ~8 MB at 32³.

**This raises the sampling ceiling, not the objective ceiling.** The loss is
`val_mse + 0.25·mask_bce + β·KL` — a pixel-wise likelihood, which returns the
conditional mean and therefore blurs, at any grid. For sharp high-resolution 3D
medical generation the field uses latent diffusion (both BrLP and MAISI do); a VAE
with a pixel loss is what latent diffusion was introduced to replace. Raising the
grid is necessary but not sufficient.

### Which latent to probe

The fused latent and the modality trunks are good at different things, and the
difference is large enough to pick between them deliberately. Measured on the
synthetic build (220 subjects, mean of 3 seeds), R² of a ridge probe:

| planted factor | where it lives | best single modality | fused latent |
| --- | --- | ---: | ---: |
| `inflammation` | split across `ehr_tab` + `ehr_txt`, in no imaging channel | 0.092 | **0.780** |
| `chrono_age` | imaging basis | **0.960** | 0.814 |
| `severity` | imaging basis + ventricle geometry | **0.983** | 0.898 |
| `genetic` | genomics | **0.533** | 0.165 |

The pattern is consistent: **the fused latent wins where no single modality carries
the factor, and loses where one does.** That is what a shared representation is for —
it encodes the common and complementary structure rather than modality-specific
detail — but it means a modality-specific readout (a polygenic score, say) should be
probed off that modality's trunk, not off `z_fused`.

The `genetic` gap in particular is not a bug to be tuned away. Four plausible fixes
were implemented and measured, and **none of them worked**:

| attempted fix | `genetic` | cost elsewhere |
| --- | ---: | --- |
| none (current code) | 0.165 | — |
| per-modality batch standardisation | 0.307 | `inflammation` 0.801 → 0.586 |
| standardisation + learnable per-modality gain | 0.172 | `inflammation` 0.780 → 0.412; the gains never left ~0.99 |
| reconstruct **only** `gen` (all capacity to it) | 0.013 | — |
| linear reconstruction head instead of the MLP | 0.069 | — |

Scale is not the cause: giving `gen` the whole reconstruction budget made it *worse*,
not better, which also rules out capacity competition. Nor is it the head's
non-linearity. A reconstruction objective preserves *information*, and that is not
the same as preserving the *linear* structure a downstream probe reads.

So the current configuration is the best of the five measured, and these are recorded
here so the dead ends are not re-explored.

### Baseline provenance

Every `BenchmarkResult` baseline carries a tier, because a reviewer's first question about a
comparison table is which cells were measured and which were copied:

| Tier | Meaning | Rendering |
| --- | --- | --- |
| `TIER_ANALYTIC` | chance, majority class, predict-the-mean | solid marker |
| `TIER_SAME_SPLIT` | computed here, on this same split | solid marker |
| `TIER_EXTERNAL` | computed here, on a cohort the baseline never trained on | solid marker |
| `TIER_LITERATURE` | reported in a paper, **not** computed here | dashed marker, labelled *published* |

A `TIER_LITERATURE` baseline without a `baseline_source` raises at construction: an uncited
published number cannot be checked, so it cannot be built. On the experiments page a published
baseline is drawn with a dashed marker and a *published* label, so it can never be mistaken for a
number this repository measured.

Beyond the self-supervised objective, [`src/mulbio/eval/clinical.py`](src/mulbio/eval/clinical.py)
scores the frozen representations the way a clinical reviewer would ask, always on held-out
subjects:

- **Cross-modal readout** — ridge probes from each modality latent onto each clinical variable, so
  you can read off which variables genomics actually carries versus imaging or EHR. Each cell is
  compared against a probe on that modality's *raw* inputs, which bounds what any representation of
  it could contain.
- **Generated image fidelity** — PSNR and SSIM against held-out volumes, with the worst case shown
  rather than averaged away.
- **Survival** — Harrell's C-index, censoring-aware Brier score by horizon, and a reliability curve
  with its expected calibration error.
- **Per-cohort breakdown** — the same probes scored within each cohort, which is where site effects
  and acquisition differences surface.

Results publish to [the experiments page](https://mleming.github.io/mulbio/experiments/) with
provenance (source, commit, seed) stamped into every figure.

## Datasets

> [!IMPORTANT]
> **Data governance.** MulBio distributes source code and model weights only. No raw patient
> records or credentialed DUA datasets are hosted in this repository, bundled into the pip package,
> or served by the web demo. Request access from each custodian directly. Portal-gated cohorts such
> as ADNI require credentials before `1_download.py` can fetch anything.

Large unimodal corpora sharpen individual trunks; **multi-modality bridge cohorts** are what train
the `SharedLatentSpace` adapters and cross-modal translators. Counts and sizes are approximate and
vary with release version and selected derivatives.

**Legend** — ✅ available · — not present. Italics mark a partial or derived subset rather than the full modality.
Tick the first column as you acquire and process each cohort.

### Synthetic Data Disclosure

All example inputs and evaluation artifacts committed to this repository (`web/data/`, `web/samples/demo_patient.json`, and test fixtures under `tests/`) are purely synthetic.

1. **Generation method:** Synthetic cohorts are generated purely from mathematical simulation (random Gaussian factors, synthetic geometric 3D phantoms, and planted linear relationships) using alphanumeric identifiers (`SYN00000` to `SYN00479`).
2. **Purpose:** These synthetic artifacts exist solely to power automated CI testing, quick-start demos, and the static GitHub Pages documentation site without requiring access to controlled cohorts.
3. **Code:** The exact generation methodology is open-source and reproducible via [`scripts/build_pages_assets.py`](scripts/build_pages_assets.py) and [`tests/conftest.py`](tests/conftest.py).
4. **No participant data:** No individual-level UK Biobank data (or any other controlled-access participant-level clinical or genomic data) was used to generate, calibrate, or derive any synthetic data committed to this repository.

### Integrated cohorts

These have working ETL in this repository.

| ☑ | Cohort | `gen` | `im` | `ehr_tab` | `ehr_txt` | Access tier | Subjects | Raw size | ETL |
| :---: | ----- | :---: | :---: | :---: | :---: | ----- | ----- | ----- | ----- |
| ⬜ | [1000 Genomes (30x GRCh38)](https://www.internationalgenome.org/data-portal/data-collection/30x-grch38) | ✅ | — | — | — | Open ([EBI FTP](http://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/) / IGSR) | 3,202 (2,504 unrelated + 698 trio) | 70–90 GB phased chr1–22 `.vcf.gz` | [`1000_genomes/`](datasets/1000_genomes) |
| ⬜ | [ADNI](https://adni.loni.usc.edu/data-samples/access-data/) | ✅ | ✅ | ✅ | ✅ | Open w/ DUA ([LONI IDA](https://ida.loni.usc.edu/)) | 2,500–3,000+ longitudinal (ADNI-1/GO/2/3/4) | 250–500+ GB (~295 GB structural MRI) | [`adni/`](datasets/adni) |
| ⬜ | [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/) + [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/) + [Note](https://physionet.org/content/mimic-iv-note/) + [ECG](https://physionet.org/content/mimic-iv-ecg/) | — | ✅ | ✅ | ✅ | Credentialed ([PhysioNet](https://physionet.org/) CITI + DUA) | ~365k patients; 65,379 w/ CXR (377,110 images) | 8–12 GB tables + 550–600 GB CXR-JPG | [`mimic_iv/`](datasets/mimic_iv) |
| ⬜ | [OASIS-3 & OASIS-4](https://sites.wustl.edu/oasisbrains/) | — | ✅ | ✅ *CDR only* | — | Open w/ DUA ([NITRC / XNAT](https://www.nitrc.org/projects/oasis)) | ~2,000+ (1,378 OASIS-3; 663 OASIS-4) | 150–400+ GB structural MRI | [`oasis/`](datasets/oasis) |
| ⬜ | [ABIDE-I & ABIDE-II](https://fcon_1000.projects.nitrc.org/indi/abide/) | — | ✅ | ✅ *phenotypic* | — | Open w/ login ([NITRC](https://www.nitrc.org/projects/abide/) / INDI S3) | 2,226 across 20+ sites | 35–60 GB structural T1w | [`abide/`](datasets/abide) |
| ⬜ | [eICU Collaborative Research Database](https://physionet.org/content/eicu-crd/) | — | — | ✅ | — | Credentialed (PhysioNet CITI + DUA) | ~139k patients, 200k+ ICU stays, 208 hospitals | 2.5–3.5 GB `.csv.gz` | [`eicu/`](datasets/eicu) |
| ⬜ | [OpenNeuro (BIDS)](https://openneuro.org/) | — | ✅ | — | — | Open CC0 (AWS S3 / DataLad) | 55,000+ across 1,000+ datasets | 5–100+ GB per collection | [`openneuro/`](datasets/openneuro) |
| ⬜ | [IXI Dataset](https://brain-development.org/ixi-dataset/) | — | ✅ | — | — | Open CC BY-SA 3.0 ([Imperial](http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/)) | 581 healthy adults across 3 sites | 12–27 GB multi-contrast `.tar` | [`ixi/`](datasets/ixi) |
| ⬜ | [HGDP (30x GRCh38)](https://www.internationalgenome.org/data-portal/data-collection/hgdp) | ✅ | — | — | — | Open ([Sanger FTP](ftp://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/) / gnomAD) | 929 across 54 populations (7 regions) | ~390 GB full chr1–22,X,Y `.vcf.gz` | [`hgdp/`](datasets/hgdp) |
| ⬜ | [HiRID v1.1.1](https://physionet.org/content/hirid/) | — | — | ✅ | — | Credentialed (PhysioNet CITI + DUA) | 33,905 ICU admissions (Bern / Inselspital) | 7–14 GB Parquet / CSV `.tar.gz` | [`hirid/`](datasets/hirid) |

[`datasets/mimic_iv/1_download.py`](datasets/mimic_iv/1_download.py) fetches MIMIC-IV, MIMIC-CXR-JPG,
MIMIC-CXR reports, MIMIC-IV-Note and MIMIC-IV-ECG, and bounds the 550 GB image pull with
`--cxr-max-images`, `--cxr-max-subjects`, `--cxr-partitions` or `--cxr-metadata-only`.
[MIMIC-IV-Echo](https://physionet.org/content/mimic-iv-echo/) is not yet wired in. Other per-cohort
notes live alongside their scripts, e.g. the default 7-study pack in
[`datasets/openneuro/README.md`](datasets/openneuro/README.md).

### Candidate cohorts

Targeted for future ETL. Roles are what each would contribute, not what is implemented.

| ☑ | Cohort | `gen` | `im` | `ehr_tab` | `ehr_txt` | Access tier | Subjects | Raw size | Role in MulBio |
| :---: | ----- | :---: | :---: | :---: | :---: | ----- | ----- | ----- | ----- |
| ⬜ | [MIMIC-IV Clinical Database Demo](https://physionet.org/content/mimic-iv-demo/) | — | — | ✅ | — | **Open ODC-By, no login** | 100 patients, 275 admissions | 15–25 MB | The one cohort with no access barrier — CI fixtures and shareable tutorials |
| ⬜ | [UK Biobank](https://www.ukbiobank.ac.uk/) / [All of Us](https://www.researchallofus.org/) | ✅ | ✅ | ✅ | ✅ | Institutional / cloud workbench | 500k UKB (100k imaging) / 400k+ AoU (245k+ WGS) | Petabyte-scale; 5–50+ GB per extract | Population-scale paired WGS + MRI + EHR trajectory modelling |
| ⬜ | [TCGA](https://portal.gdc.cancer.gov/) & [CPTAC](https://proteomics.cancer.gov/programs/cptac) ([TCIA](https://www.cancerimagingarchive.net/)) | ✅ | ✅ | ✅ | ✅ *path reports* | Open / controlled germline (NCI GDC) | 11,000+ TCGA, 1,500+ CPTAC (4,000+ w/ scans) | 50–200 GB clinical to multi-TB imaging | Genomics ↔ imaging ↔ survival bridge |
| ⬜ | [ROSMAP / AMP-AD](https://adknowledgeportal.synapse.org/) | ✅ | ✅ *subset MRI* | ✅ | — | Controlled DUA (Synapse) | 3,500+ enrolled, 1,200+ w/ WGS | 50–150 GB WGS + clinical | Paired WGS, cognitive trajectories, neuropathology outcomes |
| ⬜ | [CheXpert Plus](https://aimi.stanford.edu/datasets/chexpert-plus) / [PadChest](https://bimcv.cipf.es/bimcv-projects/padchest/) / [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) | — | ✅ | — | ✅ *reports* | Open / academic DUA | 64,540 / 67,000 / 30,805 patients (500k+ CXRs) | 11 GB to ~1 TB full-res | Large-scale radiograph ↔ report synthesis probing |
| ⬜ | [MIMIC-IV-ED](https://physionet.org/content/mimic-iv-ed/) | — | — | ✅ *triage* | — | Credentialed (PhysioNet) | ~205k patients, 425k ED stays | 500–700 MB `.csv.gz` | ED triage vitals linked to inpatient trajectories |
| ⬜ | [AmsterdamUMCdb](https://amsterdammedicaldatascience.nl/amsterdamumcdb/) | — | — | ✅ | — | Credentialed (EASY/DANS + DUA) | 20,109 patients, 23,106 ICU admissions | 7–12 GB `.csv.gz` | European ICU series complementing MIMIC-IV, eICU & HiRID |
| ⬜ | [Human Connectome Project](https://www.humanconnectome.org/study/hcp-young-adult) | — *(twin/SNP restricted)* | ✅ | — | — | Open w/ data use terms ([ConnectomeDB](https://balsa.wustl.edu/)) | 1,206 young adults (1,113 w/ 3T/7T) | 40–80 GB structural subset | High-resolution 3T/7T spatial representation learning |
| ⬜ | [BraTS](https://www.synapse.org/brats) & [RSNA Intracranial Hemorrhage](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection) | — | ✅ | — | — | Open competition / academic | 1,250–2,000+ BraTS; 25,000+ RSNA exams | 15–35 GB + ~180 GB | Neuro-oncology MRI and acute head CT linear-probe benchmarks |
| ⬜ | [SGDP](https://www.internationalgenome.org/data-portal/data-collection/sgdp) | ✅ | — | — | — | Open (IGSR / EBI / Harvard) | 300 SGDP across 142 populations | 10–25 GB phased WGS | High-diversity global panel complementing 1000 Genomes & HGDP |
| ⬜ | [HGSVC](https://www.internationalgenome.org/data-portal/data-collection/hgsvc3) | ✅ | — | — | — | Open (IGSR / [hgsvc.org](https://www.hgsvc.org/resources)) | 65–70 haplotype-resolved samples | 5–20 GB phased SV/indel VCFs | Haplotype-resolved structural variants overlapping 1000 Genomes |
| ⬜ | [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) & [gnomAD v4](https://gnomad.broadinstitute.org/downloads) | ✅ *(annotation)* | — | — | — | Open (NCBI FTP / Broad) | 807,162 gnomAD individuals; 2.5M+ ClinVar records | 200 MB to 450–600 GB | Pathogenicity labels and allele frequencies for rare-variant perturbations |

## Inspecting data and outputs

- **3D neuroimaging (`.nii.gz`)** — open canonical RAS+ volumes from
  `datasets/<cohort>/2_preprocessed/<sid>/im/brain/`, or rollout outputs from
  `mulbio --input ... --age ... --out-age ...`, in
  [FSLeyes](https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FSLeyes),
  [ITK-SNAP](http://www.itksnap.org/), [3D Slicer](https://www.slicer.org/), or any browser NIfTI
  viewer.
- **In-terminal viewers** — [`scripts/view_medical.py`](scripts/view_medical.py) renders NIfTI,
  DICOM, Tier-3 `.pt` tensors and 2D radiographs directly in an SSH session via `curses`, with no
  X11 forwarding. [`scripts/view_genomics.py`](scripts/view_genomics.py) does the same for VCFs,
  LD windows and live Set-BPE view re-rolling. Controls are documented in
  [`scripts/README.md`](scripts/README.md).
- **Chest radiographs** — Tier-2 scans and CheXpert sidecar JSONs under
  `datasets/mimic_iv/2_preprocessed/<sid>/im/chest/`.
- **Timelines and metrics** — each subject folder carries a readable `subject_timeline.json`;
  training logs to MLflow, and [`scripts/build_pages_assets.py`](scripts/build_pages_assets.py)
  renders per-stage metrics and figures into [`web/data/`](web/data).

## Installation and pretrained weights

```bash
pip install mulbio

# Optional extras: VCF/Zarr ETL, NIfTI/DICOM imaging, the Cloud Run API, figure rendering
pip install "mulbio[genomics,imaging,api,pages]"
```

List and download `.safetensors` checkpoints from the Hugging Face Hub:

```bash
mulbio list
mulbio download --model mulbio-genomic-jepa-base
```

`mulbio download` caches into the standard Hugging Face cache (override with `--cache-dir`),
and `mulbio` resolves weights at run time — local `--weights DIR` first, then the Hub.

### Running inference

```bash
# generate: sample a latent, roll it to a target age, decode a volume
mulbio --seed 42 --out-age 5 --image -o brain.nii.gz

# cross-modal: encode a genome, project into Z, decode another modality
mulbio --genomics sample.vcf.gz --image --out-age 60 -o brain.nii.gz
mulbio --genomics sample.vcf.gz --ehr-tab -o labs.json

# age an existing scan, or export the shared latent itself
mulbio --input scan.nii.gz --age 40 --out-age 55 -o aged.nii.gz
mulbio --genomics sample.vcf.gz --latent -o z.pt
```

Inputs are read directly: VCF (plain or bgzipped), Tier-3 `.pt`, sparse `.npz`, or a
positions/dosages table for genomics; NIfTI, `.npy` or `.pt` for imaging.

> [!IMPORTANT]
> Components without pretrained weights are **refused by default**. A volume decoded from
> randomly initialised weights is a file shaped exactly like a real result that carries no
> information. `--allow-untrained` proceeds anyway, and then every output is labelled: the
> NIfTI header carries `UNTRAINED-WEIGHTS`, and the sidecar `.meta.json` records
> `is_real_prediction: false` alongside which components were real.

Or load models directly in Python:

```python
from mulbio import load_pretrained

genomic_jepa = load_pretrained("mulbio-genomic-jepa-base", device="cpu")
imaging_jepa = load_pretrained("mulbio-imaging-jepa-base", device="cpu")
ehr_jepa     = load_pretrained("mulbio-ehr-jepa-base",     device="cpu")  # ehr_tab and ehr_txt
shared_space = load_pretrained("mulbio-shared-latent-v1",  device="cpu")
survival     = load_pretrained("mulbio-survival-head-v1",  device="cpu")
```

## Deployment

### GitHub Pages

In the repository, set **Settings → Pages → Source** to **GitHub Actions**, then add
`MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` under
**Settings → Secrets and variables → Actions**.

Pushes to `main` touching `web/`, `src/`, `docs/`, `mkdocs.yml` or the build scripts trigger
[`publish-pages.yaml`](.github/workflows/publish-pages.yaml), deploying the
[portal](https://mleming.github.io/mulbio/),
[experiments page](https://mleming.github.io/mulbio/experiments/) and
[API reference](https://mleming.github.io/mulbio/api/).

The site renders from artifacts committed under [`web/data/`](web/data), so it always shows real
content. Live MLflow runs are layered on at deploy time by
[`export_mlflow_public.py`](scripts/export_mlflow_public.py); when the tracking server is
unreachable the dashboard reports that rather than substituting placeholder numbers.

```bash
pip install -e ".[pages]"                        # once: adds matplotlib for rendering (inside a venv)
python3 scripts/build_pages_assets.py            # regenerate web/data/ metrics and figures
git add web/data && git commit -m "Refresh Pages stage artifacts"
git push origin main                             # the push triggers the deploy

gh workflow run publish-pages.yaml --ref main    # or redeploy without a commit (re-pulls MLflow)
gh api repos/mleming/mulbio/dispatches \
  -f event_type=mlflow-run-completed             # or trigger from a training box after a run
```

#### Figures

Every figure is written three times from a single draw, so the version a reader downloads
is the version they were looking at:

| | what it is for |
| :--- | :--- |
| `.svg` | what the page displays — vector, sharp at any zoom, and being text it gzips to roughly a third of the PNG transfer |
| `.png` | the download most tooling accepts |
| `.pdf` | vector for LaTeX — **this is the one to cite in a paper** |

`--validate-only` checks that every declared format exists, so a missing sibling is caught
rather than shipping as a broken image or a dead download link.

#### Publishing several models

Pass `--model-id` to publish into `web/data/models/<id>/` and register the run in
`web/data/models.json`. The experiments page then shows a tab per model at the top of
**Pipeline Stages**, plus a **Compare** tab once there is more than one.

```bash
python3 scripts/build_pages_assets.py \
    --model-id baseline --model-label "Baseline (d=128)" --make-default

python3 scripts/build_pages_assets.py --latent-dim 64 \
    --model-id narrow-d64 --model-label "Narrow (d=64)"

python3 scripts/build_pages_assets.py --validate-only   # checks every registered model
```

The index is read-modify-write, so publishing one model never drops another — models are
usually built by separate invocations, sometimes on separate machines, and `models.json` is
the only record that the others exist. Rebuilding an id replaces just that entry.

The Compare tab reads the benchmark numbers denormalised into `models.json`, so it draws
without fetching every manifest. "Best" is marked per row using that benchmark's own
direction: for the adversarial site probe, the **lower** value wins. Mixed units are shown
as a table rather than plotted on one axis, deliberately.

Omitting `--model-id` keeps the original single-model layout (`web/data/manifest.json`), and
the page falls back to it whenever `models.json` is absent — so nothing changes until you
opt in.

> **Once `models.json` exists, always build with `--model-id`.** The page then reads
> `models/<id>/manifest.json` and ignores the root manifest, so a plain
> `build_pages_assets.py` would write a file nothing displays — the build succeeds, the
> Pages gate passes, and the site does not change. The builder refuses that case and names
> the models to rebuild. `--validate-only` also reports when models were built from
> different commits, since a model left behind after the others were rebuilt otherwise
> looks identical to one that is current.


### Inference backend on Cloud Run

```bash
gcloud run deploy mulbio-api \
  --source . \
  --dockerfile cloud_api/Dockerfile \
  --region us-east1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --max-instances 2 \
  --set-env-vars MULBIO_CORS_ORIGINS="https://mleming.github.io"
```

Copy the resulting `https://mulbio-api-xxxxx.a.run.app` URL into [`web/index.html`](web/index.html),
or paste it into the endpoint box on the page.

## Development

```bash
pip install -e ".[dev,api,pages]"

pytest                                       # data loaders, 4 JEPAs, latent space, metrics, configs, splits
ruff check src/ tests/ cloud_api/            # linting
mypy src/mulbio                              # static type checking
mkdocs serve                                 # live-preview the API documentation
python3 scripts/build_pages_assets.py --validate-only   # check web/data/ matches its manifest
```

CI runs the same checks across Python 3.10, 3.11 and 3.12 on every push and pull request.

## License

[Apache-2.0](LICENSE). Model weights and source only — see the data governance note above for
cohort access.
