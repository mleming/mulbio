# `src/mulbio/models/` — MulBio Model Architecture

This directory implements MulBio's three-stage multimodal patient world model: modality-specific self-supervised Joint-Embedding Predictive Architectures (JEPAs), cross-modal fusion and continuous-time latent dynamics, frozen-latent generative decoders, and clinical outcome heads.

## Architecture & Module Graph

![MulBio Models Architecture](https://raw.githubusercontent.com/mleming/mulbio/main/docs/assets/models_architecture.png)

<!-- Source diagram: docs/assets/models_architecture.mmd (auto-rendered to 3x PNG with ELK layout via .github/workflows/render-diagrams.yml) -->

## Module Map

| Stage | File | Primary Classes / Functions | Role |
| :--- | :--- | :--- | :--- |
| **Package** | `__init__.py` | Public re-exports | Package-level exports for all trunks, fusion, decoders, and heads |
| **Shared** | `base.py` | `LatentPredictor`, `JEPAForwardOutput`, `vicreg_variance_floor`, `clone_as_ema_target`, `update_ema_encoder` | EMA teacher cloning/updates, narrow Transformer latent predictor, anti-collapse variance hinge |
| **Shared** | `good_views.py` | `GoodViewHead` | 2-layer MLP projector + symmetric MSE invariance + 64-entry FIFO queue-stabilized VICReg regularizer |
| **Stage 1** | `imaging_jepa.py` | `ImagingJEPA`, `_ViTPatchEncoder` | 3D/2D Vision Transformer trunk for brain MRI & radiology volumes (`im`) |
| **Stage 1** | `genomic_jepa.py` | `GenomicJEPA`, `TypedSetTokenEmbedder`, `WindowSetPooler`, `_LocusCoordEmbedder` | Hierarchical 50 kb set-token trunk for Set-BPE common variants + rare/NTv3/CADD deltas (`gen`) |
| **Stage 1** | `ehr_jepa.py` | `EHRJEPA`, `_TemporalEHREncoder` | Continuous-time clinical event Transformer instantiated as two separate trunks (`ehr_tab` and `ehr_txt`) |
| **Stage 1** | `text_encoder.py` | `PretrainedTextEmbedder`, `load_hf_backbone` | Opt-in frozen/trainable Hugging Face clinical language backbone for `ehr_txt` |
| **Stage 1.5** | `procrustes_align.py` | `ProcrustesPreAlign`, `fit_generalized_procrustes`, `solve_orthogonal_procrustes` | Optional frozen Generalized Orthogonal Procrustes pre-alignment (`Q_m ∈ O(d)`) across Stage-1 trunks |
| **Stage 2** | `latent_space.py` | `SharedLatentSpace`, `_ModalityAdapter`, `MahalanobisCheckResult` | L2-normalized per-modality projection adapters, gated fusion, residual rollout, Mahalanobis OOD check |
| **Stage 2** | `fusion.py` | `ModalityFusionBlock` | Mask-aware PMA cross-modal attention pooling into `z_fused` with optional precision weighting |
| **Stage 2** | `fusion_objective.py` | `FusionObjective`, `FusionObjectiveOutput` | Per-modality latent reconstruction heads + VICReg floor + input modality dropout |
| **Stage 2** | `predictor.py` | `ContinuousTimePredictor`, `FiLMConditioner` | RK2 midpoint ODE integrator for longitudinal rollouts with exact `age + 0` identity |
| **Stage 3** | `cvae_decoders.py` | `TabularLatentCVAE`, `ImagingLatentCVAE`, `GenomicWindowLatentCVAE` | Post-hoc CVAEs conditioned on detached `z_jepa` + variational nuisance `u ~ N(0, I)` |
| **Stage 3** | `spatial_autoencoder.py` | `ImagingSpatialAutoencoder`, `SpatialSharpnessLoss`, `SpatialPatchDiscriminator` | Stage-3A 16:1 spatial compressor (`4×32³` latent) with 2.5D perceptual, edge, and PatchGAN sharpening |
| **Stage 3** | `spatial_flow_decoder.py` | `SpatialLatentRectifiedFlow`, `RectifiedFlowUNet` | Stage-3B conditional Rectified Flow velocity U-Net over frozen Stage-3A spatial latents |
| **Stage 3** | `text_decoder.py` | `LatentTextDecoder`, `detokenize` | Autoregressive causal Transformer decoding `(z_fused, age)` into clinical note text |
| **Heads** | `heads.py` | `CensoredSurvivalHead`, `PhenotypeProbeHead` | Discrete-time right-censored survival hazard model and linear clinical probe readout |

---

## Shared JEPA Mechanics (`base.py`, `good_views.py`)

All Stage-1 trunks follow the Joint-Embedding Predictive Architecture paradigm ([Assran et al., 2023](https://doi.org/10.48550/arXiv.2301.08243)) without pixel/token reconstruction or negative-pair contrastive batches:

1. **Online Student & EMA Teacher:** Each trunk maintains a trainable `context_encoder` and a stop-gradient `target_encoder` initialized via `clone_as_ema_target()`. After every optimizer step, `step_ema(momentum)` updates the teacher via exponential moving average (cosine-annealed from `0.996` to `1.0`).
2. **Narrow `LatentPredictor`:** A 2-layer pre-norm Transformer operating at bottleneck width `predictor_dim = embed_dim // 2`. It projects visible context tokens, concatenates learnable `mask_token` vectors tagged with target positional embeddings, and predicts the teacher's latent representations at the masked positions.
3. **Anti-Collapse Regularization:**
   * Masked prediction optimizes $`\mathcal{L}_{\text{SmoothL1}}(\hat{y}, y_{\text{EMA}}) + 0.05 \cdot \mathcal{L}_{\text{var}}(z_{\text{pooled}})`$, where `vicreg_variance_floor` applies the VICReg per-dimension standard-deviation hinge $`\text{mean}(\text{ReLU}(\gamma - \sigma_d))`$ ([Bardes et al., 2022](https://doi.org/10.48550/arXiv.2105.04906)).
   * Multi-view invariance uses `GoodViewHead`, which projects two views through a 2-layer MLP in `fp32` and combines symmetric MSE invariance with a **64-entry FIFO queue-augmented VICReg variance + off-diagonal covariance penalty** (with backward gradients rescaled by `n_total / batch_size` so small mini-batches still estimate full-rank covariance accurately).

---

## Stage 1: Modality-Specific JEPA Trunks

### 1. Medical Imaging — `ImagingJEPA` (`imaging_jepa.py`)

* **Input & Patching:** Accepts either raw 5D volumes `(B, C, D, H, W)` or pre-patched 3D tensors `(B, N, P)`. Volumes are partitioned into non-overlapping cubic patches (`patch_size=8`, `patch_dim = in_channels * 8³ = 512`), linearly projected to `embed_dim`, and summed with learned positional embeddings (`max_patches=1024`).
* **Backbone (`_ViTPatchEncoder`):** 4-layer pre-norm Vision Transformer encoder ([Dosovitskiy et al., 2021](https://doi.org/10.48550/arXiv.2010.11929); `norm_first=True`, GELU, `LayerNorm` output).
* **Pretext Objectives:**
  * **Masked Patch Prediction (`forward_jepa`):** Randomly holds out `mask_ratio` (default 30%) of patches, encodes visible patches with `context_encoder`, and predicts EMA target embeddings of the masked patches via `LatentPredictor`.
  * **Dual 3D Crop Invariance:** `_trim_and_mask_patches` samples contiguous 3D sub-volumes on the patch grid (`crop_scale=(0.40, 0.90)`) with 15% patch dropout and aligns their pooled embeddings through `GoodViewHead`.

### 2. Whole-Genome Variants — `GenomicJEPA` (`genomic_jepa.py`)

Genomes are represented as unordered sets of variants partitioned into 50 kb linkage-disequilibrium (LD) windows rather than fixed dense SNP arrays.

* **Typed Set Elements (`TypedSetTokenEmbedder`):** Embeds heterogeneous intra-window elements into `embed_dim` using five components:
  1. Discrete Variant-BPE / LD macro-haplotype token embeddings (`token_embed`)
  2. Gated hybrid fusion between learned haplotype IDs and NTv3 / CADD v1.7 ([Schubach et al., 2024](https://doi.org/10.1093/nar/gkad989)) functional delta vectors
  3. An ID-free `rare_set_token` prototype combined with continuous functional deltas for rare/shattered variants
  4. A `ref_set_token` prototype representing valid wildtype (reference-only) windows
  5. Learned `set_type_embed` and `zygosity_embed` tables
* **Physical Coordinate Encoding (`_LocusCoordEmbedder`):** Encodes genomic coordinates via multi-scale log-spaced Fourier features (spanning ~50 kb to ~250 Mb) plus chromosome embeddings.
* **Hierarchical Trunk:**
  1. `WindowSetPooler`: Permutation-invariant intra-window Set Attention followed by multi-query Pooling by Multihead Attention (PMA; [Lee et al., 2019](https://doi.org/10.48550/arXiv.1810.00825)) to summarize each 50 kb window.
  2. `_GenomicSetEncoder`: Inter-window Transformer conditioned on locus coordinates, aggregating window latents into learned global set-summary register tokens.
* **Pretext Objectives:** Combines three signals: (1) cross-locus masked 50 kb window prediction via `_GenomicSetPredictor` against the EMA teacher, (2) same-locus cross-granularity set-decomposition alignment (matching shattered/NTv3 student windows to intact Variant-BPE macro-haplotype teacher windows), and (3) chromosomal span-trimmed good-view invariance via `GoodViewHead`.

### 3. Structured Tabular EHR (`ehr_tab`) — `EHRJEPA` (`ehr_jepa.py`)

`ehr_tab` is trained as its own standalone `EHRJEPA` trunk (`vocab_size=16384`, 3-layer pre-norm `_TemporalEHREncoder`, `dropout=0.1`) over longitudinal labs, vitals, demographics, and diagnosis codes.

![EHR Tabular Encoding](https://raw.githubusercontent.com/mleming/mulbio/main/docs/assets/ehr_tab_encoding.png)

<!-- Source diagram: docs/assets/ehr_tab_encoding.mmd (auto-rendered to 3x PNG with ELK layout via .github/workflows/render-diagrams.yml) -->

* **Event Representation:** Following STraTS ([Tipirneni & Reddy, 2022](https://doi.org/10.1145/3516367)), every observed measurement is a triple `(code_id, value, timestamp)` embedded additively:

  ```math
  h_i = \text{Embed}(\text{code}_i) + \text{FFN}_{\text{val}}(\text{value}_i) + \text{MLP}_{\text{time}}(\log(1 + \max(t_i, 0)))
  ```

  Token ID `0` is strictly reserved for padding (`padding_idx=0`). `_ensure_at_least_one_valid()` guards against all-padded rows producing NaNs in multi-head attention, and `encode()` computes a mask-aware mean over valid tokens so short stays are never diluted by padding.
* **Continuous Scalar FFN (STraTS-Style, No Binning):** `value_proj` is a 2-layer `Linear(1, embed_dim) -> Tanh -> Linear(embed_dim, embed_dim)` FFN ([Tipirneni & Reddy, 2022](https://doi.org/10.1145/3516367)) on the z-scored continuous value (or raw `0.0`/`1.0` binary indicator) rather than quantile/histogram bins. On reference-range benchmarks, raw scalar projection outperformed 16-bin and 64-bin quantile histograms (`0.771` vs. `0.741` and `0.693` AUROC) because fine-grained binning fragments sample counts at clinical cohort sizes.
* **Temporal Forecasting Objective (`forward_jepa`):** Unlike spatial masking in imaging, `EHRJEPA` splits each patient's valid timeline chronologically into an earlier context prefix and a later target suffix (final 25% of events) and predicts the EMA teacher's latents for the future events from the past context.

### 4. Clinical Text (`ehr_txt`) — `EHRJEPA` + `PretrainedTextEmbedder` (`ehr_jepa.py`, `text_encoder.py`)

`ehr_txt` is a **separate, independently trained trunk** with its own weights, tokenizer space, and checkpoint—it shares the `EHRJEPA` temporal Transformer class with `ehr_tab`, but does **not** share parameters or vocabulary with it.

* **From-Scratch Token Embedding (Default):** By default, `ehr_txt` trains `nn.Embedding(32768, embed_dim)` from scratch over Tier-3 clinical note token IDs (with patient age prepended during tensorization as `[age N y] `) and optimizes the same chronological suffix-forecasting JEPA objective over note trajectories.
* **Opt-In Pretrained Language Backbone (`PretrainedTextEmbedder`):** Because Tier-3 note payloads record their exact Hugging Face `tokenizer` (default `emilyalsentzer/Bio_ClinicalBERT`; [Alsentzer et al., 2019](https://doi.org/10.18653/v1/W19-1909)), setting `model.text_encoder` swaps the lookup table for `PretrainedTextEmbedder`, which runs the frozen (or optionally fine-tuned) HF backbone and projects `hidden_size -> embed_dim`.
* **Memory & Compute Optimization:** `text_embedder` is owned by `EHRJEPA` rather than `context_encoder`, so `clone_as_ema_target()` deep-copies only the lightweight temporal stack instead of duplicating a ~110M-parameter language model. During `forward_jepa`, `_embed_text()` runs once on the full span and slices `full_embeds[:, :max_ctx]` for the context view.

---

## `ehr_tab` Key Translation & Cross-Cohort Harmonization

When pooling heterogeneous clinical cohorts (**MIMIC-IV**, **eICU**, **HiRID**, **CPTAC**, and **ADNI**) into a single `EHRJEPA` trunk, raw column indices cannot be used directly: column `0` in MIMIC-IV is unrelated to column `0` in ADNI, and identical physiological concepts (e.g., serum creatinine or heart rate) carry completely different schemas across hospitals.

MulBio solves this with a deterministic, provenance-checked harmonization pipeline spanning `src/mulbio/data/ehr_tab_vocab.py`, `src/mulbio/data/ehr_tab_utils.py`, `src/mulbio/data/tensorize.py`, and `src/mulbio/training/trainer.py`.

### 1. Partitioned Global Token ID Space (`DEFAULT_EHR_TAB_VOCAB_SIZE = 16384`)

Every tabular feature across all cohorts is mapped into a single global `EHRJEPA` vocabulary partitioned into three non-overlapping ranges:

| Token ID Range | Constant / Purpose | Behavior |
| :--- | :--- | :--- |
| `0` | Padding (`padding_idx=0`) | Never emitted for any real feature; automatically masked out during attention and pooling. |
| `1 .. 511` | Canonical Cross-Cohort Concepts (`CANONICAL_ID_LIMIT = 512`) | Fixed global IDs for shared clinical concepts (`CANONICAL_EHR_CONCEPTS`, currently **77** concepts) so identical labs, vitals, demographics, and oncology indicators share exact embedding rows across MIMIC-IV, eICU, HiRID, CPTAC, and ADNI. |
| `512 .. 16383` | Cohort-Specific Deterministic Hashes | Features without a canonical mapping are hashed via 8-byte little-endian **BLAKE2b** (`lo + int.from_bytes(blake2b(namespaced_key), "little") % span`). Keys without an explicit `:` namespace are prefixed with `<dataset>:` so unrelated columns from different cohorts never collide with canonical IDs or each other. |

*(Edge-case safeguard: if a custom config sets `vocab_size <= 512`, the canonical/hashed split cannot be preserved, so hashing automatically falls back across `[1, vocab_size - 1]` instead of clamping all cohort-specific features onto a single boundary ID.)*

### 2. Canonical Concept Coverage (`CANONICAL_EHR_CONCEPTS`)

The 77 shared concepts in `1..511` cover five clinical groups:
* **Demographics & Anthropometrics (8):** `age_years`, `sex_male`, `sex_female`, `sex_other_unknown`, `admission_height_cm`, `admission_weight_kg`, `bmi_kg_m2`, `pack_years_smoked` (`gender_*` keys alias onto `sex_*`)
* **Vitals (12):** `vital_heartrate`, `vital_respiration`, `vital_sao2`, `vital_temperature_c`, invasive & non-invasive `sbp`/`dbp`/`map`, `vital_cvp`, `vital_etco2`
* **Core Labs & Blood Gases (40):** Chemistry (`lab_glucose`, `lab_sodium`, `lab_potassium`, `lab_chloride`, `lab_bicarbonate`, `lab_bun`, `lab_creatinine`, `lab_egfr`, `lab_calcium`, `lab_ionized_calcium`, `lab_magnesium`, `lab_phosphate`), blood gases (`lab_lactate`, `lab_ph`, `lab_pao2`, `lab_paco2`, `lab_fio2`, `lab_base_excess`), CBC (`lab_wbc`, `lab_rbc`, `lab_hemoglobin`, `lab_hematocrit`, `lab_platelets`, `lab_mch`, `lab_mchc`, `lab_mcv`, `lab_rdw`), hepatic/coag/cardiac (`lab_bilirubin_total`, `lab_ast`, `lab_alt`, `lab_alk_phos`, `lab_albumin`, `lab_inr`, `lab_pt`, `lab_ptt`, `lab_fibrinogen`, `lab_lipase`, `lab_crp`, `lab_troponin_i`, `lab_troponin_ng_l`)
* **Broad Diagnosis Domains (8):** `dx_cardiovascular`, `dx_pulmonary`, `dx_renal`, `dx_neurologic`, `dx_gastrointestinal`, `dx_infectious`, `dx_endocrine`, `dx_hematology_oncology`
* **Oncology / CPTAC Indicators (9):** `ajcc_stage_num`, `tumor_grade_num`, `residual_tumor_num`, `treatment_radiation`, `treatment_pharmaceutical`, `ecog_performance_status`, `karnofsky_performance_status`, `progression_or_recurrence`, `disease_response_complete`

### 3. Five-Step Key Resolution Cascade (`resolve_ehr_concept_name`)

When `resolve_ehr_feature_token_id(feature_key, dataset=..., label=...)` resolves a column name at Tier-3 tensorization, it walks this exact priority order:

1. **Exact canonical match:** `feature_key` is already in `CONCEPT_TO_TOKEN_ID` (e.g., `lab_creatinine`, `vital_heartrate`).
2. **Case-insensitive canonical match:** `feature_key.lower()` matches `CONCEPT_TO_TOKEN_ID`.
3. **MIMIC-IV ItemID lookup (`MIMIC_KEY_TO_CONCEPT`, 59 mappings):** Translates MIMIC-IV `lab:<itemid>` and `icu:<itemid>` keys directly to canonical names—collapsing redundant blood-gas and chemistry itemids onto one concept (e.g., both `lab:50931` and `lab:50809` → `lab_glucose`; both `lab:50983` and `lab:50824` → `lab_sodium`; `icu:220045` → `vital_heartrate`; `icu:223835` → `lab_fio2`).
4. **Normalized human-readable label alias (`_LABEL_ALIASES`, 51 aliases):** Strips punctuation/whitespace and lowercases an optional `label` (or `feature_key` itself) to match common clinical synonyms (e.g., `"Urea Nitrogen"` → `lab_bun`, `"O2 saturation pulseoxymetry"` → `vital_sao2`, `"Calculated Bicarbonate, Whole Blood"` → `lab_bicarbonate`).
5. **Cohort-namespaced BLAKE2b hash:** Anything unmatched is hashed deterministically into `[512, vocab_size - 1]`.

### 4. ICD-9-CM → ICD-10-CM Diagnosis Harmonization (`normalize_icd_to_icd10_cat3`)

Both `datasets/mimic_iv/2_preprocess.py` and `datasets/eicu/2_preprocess.py` harmonize mixed ICD-9 and ICD-10 billing/diagnosis codes into shared 3-character ICD-10 category keys (`icd10:<CAT3>`) before hashing:

* **ICD-10-CM inputs:** Stripped of punctuation and truncated directly to the 3-character category (e.g., `I50.9` → `["icd10:I50"]`).
* **ICD-9-CM inputs:**
  1. Looked up first in the zero-dependency bundled `mulbio/data/icd9_to_icd10_cat3.tsv.gz` crosswalk.
  2. If absent from the bundled table, lazily falls back to `pyhealth.medcode.CrossMap("ICD9CM", "ICD10CM")`, trying dotted (`428.0`, `E849.0`) and undotted candidates and collecting all unique 3-character ICD-10 targets.
  3. Only if both are unavailable/unmapped does it fall back to `icd9:<cat3>` (or 4 characters for `E`-codes).

### 5. Cohort-Specific Schema Ingestion (e.g., ADNI `ehr_tab_utils.py`)

Cohort preprocessors normalize local quirks before Tier-3 z-scoring and token resolution. For example, `src/mulbio/data/ehr_tab_utils.py` ingests `ADNIMERGE2_*.csv` tables by:
* Supporting both long-format (`PARAMCD`/`AVAL`) and wide-format tables, namespacing every column as `<table_tag>:<col>` (while skipping QC and dictionary tables)
* Mapping categorical diagnoses (`CN`/`NL` → `0.0`, `SMC` → `0.5`, `MCI`/`EMCI` → `1.0`, `LMCI` → `1.5`, `AD`/`DEMENTIA` → `2.0`) and booleans (`YES`/`POS` → `1.0`, `NO`/`NEG` → `0.0`), and stripping inequality prefixes (`<42`, `>1200`)
* Filtering ADNI's `-4.0` missing-value sentinel in numeric columns while deliberately **keeping `-1`** (valid for change scores/asymmetry indices), whereas both `-4` and `-1` are treated as missing in date columns
* Anchoring and rebasing each subject's timeline `t0` across all available modalities

### 6. Vocabulary Provenance & Anti-Collision Guardrails

Because hashed token IDs are computed modulo `(vocab_size - 512)`, the same cohort-specific feature hashes to different IDs under `vocab_size=4096` vs. `16384`. To prevent silent ID-space mixing:
* `tensorize.py` stamps both `feature_token_ids` and `ehr_tab_vocab_size: 16384` (`EHR_TAB_VOCAB_SIZE_KEY`) into every Tier-3 `ehr_tab` payload.
* `src/mulbio/data/utils.py` audits pooled cohorts at load time and raises an error if legacy unstamped payloads or mismatched `ehr_tab_vocab_size` values are mixed.
* `EHRJEPA` must be constructed with `vocab_size >= DEFAULT_EHR_TAB_VOCAB_SIZE` (`16384`); otherwise `trainer.py`'s `.clamp(min=1, max=vocab_size - 1)` would fold distinct hashed features onto the boundary index.

### 7. Dense-to-Event Unpacking at Training Time (`_binned_tab_to_event_sequences`)

Tier-3 `ehr_tab` files store dense binned matrices (`values [N, T, F]`, `obs_mask [N, T, F]`, `step_days [N, T]`, `feature_token_ids [F]`). Before entering `EHRJEPA`, `trainer.py` unpacks each subject into a flat sequence `(code_ids, flat_vals, timestamps)` of length `max_events`:
* Extracts all observed `(t_idx, f_idx)` pairs via `torch.nonzero(obs_mask[b])` in ascending chronological order (inserting a single dummy event if empty so pooling never divides by zero).
* **Uniform trajectory subsampling:** When a stay has more than `max_events` observations, it subsamples deterministically with `torch.linspace(0, num_obs - 1, max_events)` across the entire stay rather than keeping only the tail—preserving multi-day trajectory coverage instead of truncating to the last few ICU hours.
* Resolves `code_ids[b, :k] = feature_token_ids[f_idx]`, copies z-scored `values[b, t_idx, f_idx]`, and converts `step_days` to hours elapsed since the first observed event: `(t_days - t_days[0]) * 24.0`.

---

## Stage 1.5: Generalized Orthogonal Procrustes Pre-Alignment (`procrustes_align.py`)

Because Stage-1 JEPA trunks (`im`, `gen`, `ehr_tab`, `ehr_txt`) are trained independently without cross-modal contrastive losses, their learned representations agree up to an arbitrary per-modality orthogonal rotation $`Q_m \in O(d)`$ ([Balestriero & LeCun, 2026](https://doi.org/10.48550/arXiv.2610.39302)). Stage 1.5 optionally removes this rotational gauge via closed-form Orthogonal Procrustes ([Schönemann, 1966](https://doi.org/10.1007/BF02289451)) before Stage-2 fusion:

* **Multi-Modal Subject Scan (`scan_tier3_multimodal_subjects` / `scripts/fit_procrustes_rotations.py`):** Scans Tier-3 cohorts to collect subjects sharing $\ge 2$ modalities (paired anchors) plus an unpaired pool per modality for unbiased centering ($`\mu_m`$) and RMS scaling ($`s_m`$).
* **Generalized Orthogonal Procrustes (`fit_generalized_procrustes`):** Handles partial modality overlap across cohorts (no single cohort needs all four modalities) by fixing one anchor modality at $`I_d`$ and iteratively solving the closed-form SVD Procrustes problem against the leave-one-out consensus of the other modalities present for each paired subject.
* **Frozen Pre-Alignment Buffers (`ProcrustesPreAlign`):** Applies $`z'_m = Q_m (z_m - \mu_m) / s_m`$ via non-trainable `register_buffer` tensors right before Stage-2 adapters. Enabled via `--fit-procrustes` or `--procrustes-rotations <path>` in `mulbio-submit --stage2-only`, saved inside `fusion_predictor.pt` (`procrustes_align`, `procrustes_anchor`), and restored automatically in Stage 3, Stage 4 evaluation, and CLI inference (`--procrustes` or auto-discovery).

---

## Stage 2: Shared Latent Space, Fusion & Longitudinal Dynamics

### `SharedLatentSpace` (`latent_space.py`)
* Maps unimodal JEPA outputs onto a unit-hypersphere manifold $Z \subset \mathbb{R}^{D}$ via per-modality 2-layer L2-normalized `_ModalityAdapter` MLPs.
* Supports arbitrary 1-to-$M$` missing-modality subsets via learned softmax `modality_gates`, provides a lightweight residual `world_dynamics` step, and stores running `manifold_mean` and `manifold_precision` buffers for Mahalanobis out-of-distribution checks (`$D_M(z) \le \tau$).

### `ModalityFusionBlock` (`fusion.py`)
* Pools any available subset of `("im", "ehr_tab", "note", "gen")` latents into `z_fused` via **PMA-style multi-head cross-attention** ([Lee et al., 2019](https://doi.org/10.48550/arXiv.1810.00825)) with a learned query token, per-modality learned embeddings (`mod_emb`), and optional inverse-variance precision scaling from `log_vars`.
* **Attention-Carried Residual:** Uses `pooled + proj_out(pooled)` with `proj_out`'s final linear layer zero-initialized. Carrying the residual on the attention output `pooled` (rather than the unweighted mean of inputs) ensures attention is load-bearing from step 1 and avoids diluting a high-SNR modality with low-SNR ones. Mean pooling over available modalities is retained strictly as a NaN-repair fallback for degenerate all-masked rows.

### `FusionObjective` (`fusion_objective.py`)
* Trains `ModalityFusionBlock` against frozen, detached, batch-standardized Stage-1 targets using two terms:
  1. **Cross-modal latent reconstruction:** Per-modality 2-layer MLP heads decode `z_fused` back to each modality's standardized latent. Routing through modality-specific heads lets `z_fused` encode shared biological content while heads regenerate modality-specific nuisance (scanner/coding style).
  2. **VICReg variance/covariance floor:** Default 25:1 variance-to-covariance ratio (`var_weight=1.0`, `cov_weight=0.04`, `var_gamma=1.0`) preventing dimensional collapse.
* `sample_input_masks(dropout)` randomly drops input modalities while still requiring reconstruction of *all* modalities (always rescuing at least one modality per sample), forcing `z_fused` to infer missing modalities from present ones.

### `ContinuousTimePredictor` (`predictor.py`)
* Integrates a learned latent velocity field $`\frac{dz}{dt} = v_\theta(z, t, \Delta t, c)`$ from `t_in` to `t_out` (in years) using multi-step **midpoint (RK2) ODE integration** (`ode_steps=8`).
* Optional `FiLMConditioner` ([Perez et al., 2018](https://doi.org/10.1609/aaai.v32i1.11671)) modulates the normalized latent using masked static covariates `(static_values, static_mask)` initialized to identity (`gamma=0, beta=0`).
* **Exact `age + 0` Identity:** Both the final velocity layer (zero-initialized) and an explicit `|t_out - t_in| < 1e-8` short-circuit guarantee `z_out == z_in` when $\Delta t = 0$.

---

## Stage 3: Frozen-Latent Decoders & Downstream Heads

All Stage-3 decoders strictly enforce `z_jepa = z_jepa.detach()` so generative reconstruction gradients never alter the pretrained JEPA or fusion representations.

### Lightweight CVAEs (`cvae_decoders.py`)
Each decoder inherits `BaseLatentCVAE` and separates predictable patient state (`z_jepa`) from stochastic modality nuisance (`u ~ N(0, I)`). Fixing `u` while rolling `z` forward isolates predicted longitudinal change (`|D(z_{t+\Delta t}, u) - D(z_t, u)|`):
* **`TabularLatentCVAE`:** Jointly synthesizes z-scored feature values `[B, F]` and binary observation probabilities `[B, F]` to preserve realistic clinical missingness.
* **`ImagingLatentCVAE`:** 2D/3D convolutional CVAE for fast anatomical previews and subtraction maps.
* **`GenomicWindowLatentCVAE`:** Decodes dominant Set-BPE macro-token logits, continuous allele dosage burden, and net NTv3 functional perturbation vectors across 50 kb windows.

### Two-Stage High-Resolution 3D Imaging (`spatial_autoencoder.py`, `spatial_flow_decoder.py`)
Because a vector-bottleneck CVAE compresses a $128^3$ MRI by ~7,282:1 (blurring fine anatomy as cohort size grows), sharp 3D synthesis is split into two stages:
1. **Stage 3A — `ImagingSpatialAutoencoder`:** Unconditioned 3D/2D spatial VAE compressing $128^3$` volumes by `downsample_factor=4` into a `$4 \times 32^3$ spatial latent (16:1 compression), trained with `SpatialSharpnessLoss` (L1/MSE + 2.5D multi-scale slice perceptual loss + 3D edge gradients + frequency-band amplitude loss) and a spectral-normalized `SpatialPatchDiscriminator` (PatchGAN; [Isola et al., 2017](https://doi.org/10.1109/CVPR.2017.632)).
2. **Stage 3B — `SpatialLatentRectifiedFlow`:** Freezes Stage 3A (pinned to `.eval()`) and trains a `RectifiedFlowUNet` (AdaGN FiLM blocks + spatial self-attention + cross-attention onto projected `z_jepa` tokens, with classifier-free guidance dropout; [Ho & Salimans, 2022](https://doi.org/10.48550/arXiv.2207.12598)) to match the straight-line Rectified Flow velocity $`x_1 - x_0`$ ([Liu et al., 2022](https://doi.org/10.48550/arXiv.2209.03003)) transporting Gaussian noise $`x_0`$ to spatial latents $`x_1 = \text{Enc}_{\text{AE}}(V)`$.

### Autoregressive Clinical Note Decoder (`text_decoder.py`)
* **`LatentTextDecoder`:** Causal Transformer that injects `z_fused` and explicit target age features as prefix tokens (so every generated token attends directly to patient state and age without washout).
* **`detokenize`:** Requires the explicit `tokenizer` identifier recorded in Tier-3 `ehr_txt` payloads (refusing unknown tokenizers rather than guessing), supporting dependency-free `utf8-byte-v1` round-trips as well as matching Hugging Face tokenizers.

### Outcome Heads (`heads.py`)
* **`CensoredSurvivalHead`:** Predicts discrete-time conditional interval hazards $`h(t_k \mid z) = \sigma(f_k(z))`$ across `num_bins` follow-up intervals, computes cumulative survival $`S(t_k \mid z) = \prod_{j \le k}(1 - h_j)`$ in log-space for stability, and optimizes right-censored discrete-time negative log-likelihood without proportional-hazards assumptions ([Gensheimer & Narasimhan, 2019](https://doi.org/10.7717/peerj.6257)).
* **`PhenotypeProbeHead`:** `LayerNorm` + linear projection returning unnormalized logits for binary, multi-label, or continuous clinical readouts.

---

## References

* Alsentzer, E., Murphy, J. R., Boag, W., Weng, W.-H., Jin, D., Naumann, T., & McDermott, M. B. A. (2019). Publicly Available Clinical BERT Embeddings. *Proceedings of the 2nd Clinical Natural Language Processing Workshop*, 72–78. https://doi.org/10.18653/v1/W19-1909
* Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. *arXiv*. https://doi.org/10.48550/arXiv.2301.08243
* Balestriero, R., & LeCun, Y. (2026). Proving and Improving the Platonic Representation Hypothesis with JEPAs. *arXiv*. https://doi.org/10.48550/arXiv.2610.39302
* Bardes, A., Ponce, J., & LeCun, Y. (2022). VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning. *arXiv*. https://doi.org/10.48550/arXiv.2105.04906
* Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. *arXiv*. https://doi.org/10.48550/arXiv.2010.11929
* Gensheimer, M. F., & Narasimhan, B. (2019). A scalable discrete-time survival model for neural networks. *PeerJ*, *7*, e6257. https://doi.org/10.7717/peerj.6257
* Ho, J., & Salimans, T. (2022). Classifier-Free Diffusion Guidance. *arXiv*. https://doi.org/10.48550/arXiv.2207.12598
* Isola, P., Zhu, J.-Y., Zhou, T., & Efros, A. A. (2017). Image-to-Image Translation with Conditional Adversarial Networks. *2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 5967–5976. https://doi.org/10.1109/CVPR.2017.632
* Lee, J., Lee, Y., Kim, J., Kosiorek, A. R., Choi, S., & Teh, Y. W. (2019). Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks. *arXiv*. https://doi.org/10.48550/arXiv.1810.00825
* Liu, X., Gong, C., & Liu, Q. (2022). Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. *arXiv*. https://doi.org/10.48550/arXiv.2209.03003
* Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018). FiLM: Visual Reasoning with a General Conditioning Layer. *Proceedings of the AAAI Conference on Artificial Intelligence*, *32*(1). https://doi.org/10.1609/aaai.v32i1.11671
* Schönemann, P. H. (1966). A Generalized Solution of the Orthogonal Procrustes Problem. *Psychometrika*, *31*(1), 1–10. https://doi.org/10.1007/BF02289451
* Schubach, M., Maass, T., Nazaretyan, L., Röner, S., & Kircher, M. (2024). CADD v1.7: using protein language models, regulatory CNNs and other nucleotide-level scores to improve genome-wide variant predictions. *Nucleic Acids Research*, *52*(D1), D1143–D1154. https://doi.org/10.1093/nar/gkad989
* Tipirneni, S., & Reddy, C. K. (2022). Self-Supervised Transformer for Sparse and Irregularly Sampled Multivariate Clinical Time-Series. *ACM Transactions on Knowledge Discovery from Data*, *16*, 1–17. https://doi.org/10.1145/3516367
