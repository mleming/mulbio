# MulBio Datasets (`datasets/`)

Cohort-specific acquisition, harmonization, and tensorization pipelines live under
`datasets/<cohort>/`, deliberately decoupled from the core `src/mulbio/` modeling package.

The contract between the two is narrow and worth stating up front: **ETL writes Tier-3
`.pt` files and `subject_timeline.json`; the model package reads nothing else.** Any cohort
that honours the layout and payload keys below can be trained on without touching
`src/mulbio/`.

---

## 1. The Three-Tier Contract

Each cohort separates raw acquisition, inspectable scientific preprocessing, and tensor
compilation into three independently resumable stages:

```text
1_download.py  ──>  1_raw/            untouched upstream bytes
2_preprocess.py ─>  2_preprocessed/   open, inspectable scientific formats
3_tensorize.py ──>  3_tensor/         weights_only-safe PyTorch payloads
```

| Stage | Script | Writes | Format philosophy |
| :--- | :--- | :--- | :--- |
| **1** | `1_download.py` | `1_raw/` | Mirror upstream archives byte-for-byte. Validate framing and checksums; never reshape. Credentials stay outside the repo (`~/.netrc`, or `~/.config/mulbio/secrets.env` at mode `0600`). |
| **2** | `2_preprocess.py` | `2_preprocessed/<subject_id>/` | Harmonize into formats a scientist can open and audit without PyTorch: `.nii.gz`, `.jpg`, `.npz`, `.csv`, `.parquet`, `.json`. Establishes `t0` and writes `subject_timeline.json`. |
| **3** | `3_tensorize.py` | `3_tensor/<subject_id>/` | Compile into `.pt` dictionaries loadable under `torch.load(..., weights_only=True)`. Fixed shapes, model-ready dtypes. |

Each stage is idempotent and restartable: re-running skips subjects whose outputs already
exist unless `--overwrite` is passed.

Why Tier 2 exists at all: it is the only tier where a clinician or imaging scientist can
inspect the data in native tools. Collapsing stages 2 and 3 would make every preprocessing
decision invisible inside a tensor blob.

---

## 2. Directory Layout

```text
datasets/<cohort>/
├── 1_download.py                    # Present (possibly a stub) for every cohort — see §7
├── 2_preprocess.py
├── 3_tensorize.py
│
├── 1_raw/                           # Upstream mirror, untouched
│
├── 2_preprocessed/
│   ├── <subject_id>/
│   │   ├── subject_timeline.json    # Temporal anchor + covariates — see §3
│   │   ├── im/
│   │   │   └── <body_part>/         # brain, head_neck, chest, cardiac, abdomen, pelvis,
│   │   │       └── *.nii.gz         # spine, msk, breast, retina, whole_body
│   │   ├── ehr_tab/                 # static.npz, visits.npz, or *.csv
│   │   ├── ehr_txt/                 # *.json (cleaned notes + metadata)
│   │   └── gen/
│   │       └── static_variants.npz
│   │
│   ├── ehr_tab_schema.json          # Cohort-level: column/unit schema
│   ├── ehr_tab_feature_spec.json    # Cohort-level: resolved feature set
│   ├── gen_haplotype_grammar.json   # Cohort-level: fitted Set-BPE grammar
│   ├── unique_variants.tsv.gz       # Cohort-level: variant dictionary
│   └── ntv3_deltas.pt               # Cohort-level: optional NTv3 embedding deltas
│
└── 3_tensor/
    ├── <subject_id>/
    │   ├── subject_timeline.json    # Propagated from Tier 2
    │   ├── im/<body_part>/<stamp>.pt
    │   ├── ehr_tab/static_ehr_tab.pt, <stamp>.pt
    │   ├── ehr_txt/<stamp>.pt
    │   └── gen/static_gen.pt
    │
    ├── manifest.parquet                  # Cohort-level: fast subject/event index
    ├── ehr_tab_scaler.pt                 # Cohort-level: train-only normalization
    ├── ehr_tab_train_stats.pt            # Cohort-level: train-only statistics
    ├── gen_grammar_compiled.pt           # Cohort-level: runtime merge table
    ├── preprocessing_fit_manifest.json   # Cohort-level: leak guard — see §5
    └── splits_seed<N>.json               # Cohort-level: frozen subject splits — see §5
```

Anything at the root of a tier (rather than under `<subject_id>/`) is **cohort-level
state**, usually something fitted across subjects. Those files are the reason §5 exists.

### Anatomical subfolders under `im/<body_part>/`

Imaging is partitioned by anatomy at Tiers 2 and 3 so that multi-organ cohorts keep
distinct spatial grids apart, and so JEPA never pairs a chest radiograph with a brain MRI
as two views of the same visit. The canonical regions are:

`brain` · `head_neck` · `chest` · `cardiac` · `abdomen` · `pelvis` · `spine` · `msk` ·
`breast` · `retina` · `whole_body`

Training configs select all imaging (`"modalities": ["im"]`) or one anatomy
(`"modalities": ["im/brain"]`).

---

## 3. The Temporal Contract

The world model is trained on `(context, target, Δt)` triples, so every event must carry a
signed offset from a per-subject origin. That origin is `t0`.

### `subject_timeline.json`

Written at Tier 2, propagated to Tier 3, one per subject:

```json
{
  "subject_id": "sub-0042",
  "dataset": "oasis",
  "t0_iso": "2008-03-14",
  "t0_source": "earliest_observed_encounter",
  "date_shift_note": "",
  "modalities_present": ["gen", "im"],
  "static_covariates": {},
  "censoring": {}
}
```

| Field | Role |
| :--- | :--- |
| `t0_iso` | The subject's temporal origin. All filename offsets are measured from here. |
| `t0_source` | Provenance of the anchor, so a synthetic placeholder is never mistaken for a real encounter date. |
| `date_shift_note` | Records cohort-level date shifting (MIMIC and eICU both shift dates for de-identification). |
| `modalities_present` | Merged across stages; what the subject actually contributes. |
| `static_covariates` | Time-invariant attributes consumed by the conditioned decoders. |
| `censoring` | Right-censoring fields consumed by `CensoredSurvivalHead`. |

`t0` is resolved by *merge*, not by overwrite. When a later stage discovers an earlier
dated event, `upsert_subject_timeline` rebases `t0` and renames existing temporally
prefixed files to match. Germline-only subjects get a static placeholder anchor which the
first real dated event replaces.

### Filename convention

```text
<YYYY-MM-DD[THHMM]>_d+<NNNNN>_<descriptor>.pt
         │              │          └─ series / stay / note identifier
         │              └─ zero-padded days from t0, so lexical sort == chronological sort
         └─ acquisition date; optional THHMM when the cohort has intra-day resolution
```

The `d+NNNNN` field is what makes a plain `sorted()` over a directory chronological. The
offset is also stored *inside* each payload as `days_from_t0`, so a renamed or relocated
file never silently loses its position in the timeline.

### Static vs episodic events

Genomics and baseline tabular records are time-invariant. They are written as
`static_<modality>.pt` and carry `"is_static": True` rather than a date prefix. The loader
treats them as available at every timepoint instead of assigning them a spurious date.

---

## 4. Tier-3 Payload Schema

Every Tier-3 `.pt` is a dict loadable with `weights_only=True`. Keys by modality:

### `im/<body_part>/<stamp>.pt`

| Key | Type | Notes |
| :--- | :--- | :--- |
| `volume` | `float16/32 [1, D, H, W]` | Foreground-normalized, resampled to the cohort's target shape. 2D radiographs are stored as `D=1`. |
| `days_from_t0` | scalar | Offset from `t0`. |
| `acq_date_iso` | `str` | Acquisition date. |
| `body_part` | `str` | Canonical region; falls back to the directory name when absent. |

### `ehr_tab/*.pt`

| Key | Type | Notes |
| :--- | :--- | :--- |
| `values` | `float [T_bins, F]` | Binned trajectory. |
| `obs_mask` | `bool [T_bins, F]` | **Observed vs imputed.** Missingness in clinical data is informative; the mask is not optional. |
| `feature_names` | `list[str]` | Column order, so a checkpoint can be audited against its schema. |
| `days_from_t0`, `acq_date_iso` | | As above. |

### `ehr_txt/*.pt`

| Key | Type | Notes |
| :--- | :--- | :--- |
| `input_ids` | `long [L]` | Pre-tokenized at Tier 3; raw note text never reaches Tier 3. |
| `attention_mask` | `long [L]` | |
| `days_from_t0`, `acq_date_iso` | | As above. |

### `gen/static_gen.pt`

Genomics uses a chromosome-partitioned Set-BPE representation that separates common
variants (tokenized against the fitted grammar) from rare ones (kept positionally):

| Key | Type | Notes |
| :--- | :--- | :--- |
| `is_static` | `bool` | Always `True`. |
| `window_bp` | `int` | Genomic window width (50 kb default). |
| `common_window_ids`, `common_positions`, `common_base_token_ids`, `common_dosages` | | Grammar-tokenized common variants. |
| `rare_window_ids`, `rare_positions`, `rare_dosages` | | Rare variants, untokenized. |
| `positions`, `dosages` | `[seq_len]` | Dense fallback view for models that do not consume the sparse form. |

Decoding `common_base_token_ids` requires the cohort-level `gen_grammar_compiled.pt`. A
genomic tensor is **not** self-describing — it is meaningful only alongside the grammar it
was built against.

---

## 5. Fitted Artifacts and Split Integrity

Several Tier-2 and Tier-3 artifacts are *fitted across subjects*: the tabular scaler, the
tabular train statistics, and the Set-BPE genomic grammar. Each one is a channel through
which held-out information can reach the training set.

The guard is `preprocessing_fit_manifest.json`, written at the root of `3_tensor/`. It
records exactly which subjects contributed to each fitted artifact. `build_stratified_subject_splits`
reads it and **pins every listed subject to the train split**, raising if any of them would
otherwise land in validation or test. If pinning forces a departure from the requested
ratios, it warns rather than silently changing them.

```text
preprocessing_fit_manifest.json   ──>  subjects that touched a fitted artifact
                                        │
                                        ▼
splits_seed<N>.json               ──>  those subjects forced into `train`
```

Splits themselves are deterministic and content-addressed: subjects are ordered by
`sha256(f"{seed}:{dataset}:{sid}")` and allocated per stratum by largest remainder, so the
same seed yields the same split regardless of filesystem ordering or subject count.
`splits_seed<N>.json` records the dataset, seed, and ratios it was generated under, and
loading refuses a file whose parameters disagree with the caller's — or one whose
assignments are empty.

**If you add a stage that fits anything across subjects, register its subjects in the fit
manifest.** That is the whole mechanism; nothing else detects the leak.

---

## 6. Cohort Matrix

| Cohort | Modalities | `1_download.py` | Upstream access |
| :--- | :--- | :--- | :--- |
| **`adni`** | `im/brain/`, `gen/`, `ehr_tab/` | **Stub** *(empty — see §7)* | [ADNI Overview](https://adni.loni.usc.edu/data-samples/adni-data/) via [USC LONI IDA](https://ida.loni.usc.edu/). Approved DUA plus interactive web-cart export into `1_raw/`. |
| **`abide`** | `im/brain/` | Functional | Anonymous S3 from `s3://fcp-indi` ([ABIDE Preprocessed](http://preprocessed-connectomes-project.org/abide/download.html)). ABIDE II and raw BIDS via [INDI / NITRC](https://fcon_1000.projects.nitrc.org/indi/abide/databases.html) or [LONI IDA](https://ida.loni.usc.edu/), placed manually. |
| **`oasis`** | `im/brain/` | Functional | Open OASIS-1 / OASIS-2 tarballs from [OASIS Brains](https://sites.wustl.edu/oasisbrains/); credentialed OASIS-3 XNAT REST pulls from [NITRC-IR](https://www.nitrc.org/ir/). |
| **`openneuro`** | `im/<body_part>/` | Functional | Anonymous S3 from `s3://openneuro.org` — public BIDS datasets by accession (`dsXXXXXX`). |
| **`1000_genomes`** | `gen/` | Functional | Anonymous S3 from `s3://1000genomes` ([AWS Open Data](https://registry.opendata.aws/1000-genomes/), [IGSR](https://www.internationalgenome.org/)). Phased WGS VCFs plus population panels. |
| **`mimic_iv`** | `ehr_tab/`, `ehr_txt/`, `im/chest/` | Functional | Credentialed PhysioNet mirror via `~/.netrc`: [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/), [MIMIC-IV-Note](https://physionet.org/content/mimic-iv-note/), [MIMIC-CXR-JPG v2.1.0](https://physionet.org/content/mimic-cxr-jpg/). Requires CITI training and DUA. |
| **`eicu`** | `ehr_tab/` | Functional | Credentialed [eICU-CRD v2.0](https://physionet.org/content/eicu-crd/), or `--demo` for the open [Demo v2.0.1](https://physionet.org/content/eicu-crd-demo/). |
| **`ixi`** | `im/brain/` | Functional | Open CC BY-SA 3.0 HTTP tarballs (`T1`, `T2`, `PD`, `MRA`, `DTI`) + `IXI.xls` from [IXI Dataset](https://brain-development.org/ixi-dataset/) ([Imperial mirror](http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/)). |
| **`hgdp`** | `gen/` | Functional | Open GRCh38 WGS VCFs + 54-population metadata from [Sanger FTP](ftp://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/) ([IGSR HGDP](https://www.internationalgenome.org/data-portal/data-collection/hgdp)), with gnomAD v3.1.2 GCS/S3 fallback. |
| **`hirid`** | `ehr_tab/` | Functional | Credentialed [HiRID v1.1.1](https://physionet.org/content/hirid/) (`reference_data.tar.gz` + `raw_stage/` Parquet or CSV archives) via PhysioNet `~/.netrc` or `secrets.env`. |

`mimic_iv` is the only cohort spanning three modalities, which makes it the one that
exercises cross-modal alignment end-to-end. Chest radiographs stay as `.jpg` at Tier 2
(with `.json` sidecars carrying view position and CheXpert labels) and become `[1, 1, H, W]`
volumes at Tier 3.

---

## 7. Cohorts Requiring Manual Acquisition

A cohort cannot ship a working `1_download.py` when its upstream gates downloads behind
interactive browser workflows — web-cart query builders, DUA session portals, or single-use
signed bundle URLs — with no stable REST, S3, or HTTP mirror tree for unattended pulls.

**ADNI is currently the only such cohort.** `datasets/adni/1_download.py` exists but is an
empty stub: running it succeeds and does nothing. Acquire ADNI manually —

1. Sign in to [LONI IDA](https://ida.loni.usc.edu/) with an approved ADNI DUA.
2. Build your MRI / WGS / tabular collection in the web search builder and export the ZIPs.
3. Extract them into `datasets/adni/1_raw/`.
4. Continue from stage 2 as normal.

ABIDE is a partial case: ABIDE I is mirrored openly on S3 and is fetched automatically,
while ABIDE II and raw BIDS variants require an interactive NITRC or LONI login and must be
placed into `datasets/abide/1_raw/` by hand. `2_preprocess.py` accepts both routes.

---

## 8. Running a Cohort

Both invocation forms work from the repository root:

```bash
python3 datasets/oasis/1_download.py
python3 datasets/oasis/2_preprocess.py
python3 datasets/oasis/3_tensorize.py

# equivalently
python3 -m datasets.oasis.3_tensorize --help
```

Common flags. Not every stage accepts every one — check `--help` per script:

| Flag | Scope | Effect |
| :--- | :--- | :--- |
| `--min-free-gb` | Nearly universal | Abort before filling the disk. |
| `--overwrite` | Nearly universal | Recompute subjects whose outputs already exist. |
| `--max-subjects` | Nearly universal | Cap the subject count for a smoke run. |
| `--dry-run` | Most stages | Report what would be written without writing. |
| `--subjects` | Most stages | Restrict to named subject IDs. |
| `--dtype` | Tensorize stages | Storage dtype (`float16`, `bfloat16`, `float32`). |
| `--seed` | Where sampling occurs | Seeds subject sampling; keep consistent with your training config. |
| `--target-shape` | ADNI / IXI tensorize | Imaging resample grid (`D H W`). |
| `--grammar-from` | HGDP tensorize | Reuse another cohort's fitted `gen_haplotype_grammar.json` (e.g. `1000_genomes`) for aligned token IDs. |
| `--demo` | eICU download | Pull the open-access demo instead of the credentialed full release. |

Start with `--max-subjects 20 --dry-run` on a new cohort. Tier 1 is almost always the
expensive stage; Tier 3 is the one that will exhaust your disk.

---

## 9. Adding a Cohort

1. Create `datasets/<cohort>/` with the three stage scripts and an empty `__init__.py`.
2. Write Tier-2 artifacts in the open formats of §2, and call `upsert_subject_timeline`
   for each subject and modality so `t0` resolution works.
3. Write Tier-3 payloads with the exact keys of §4. The model package reads those keys and
   nothing else — a new cohort needs no changes under `src/mulbio/`.
4. If any stage fits state across subjects, call `write_fit_manifest` with the contributing
   subject IDs (§5).
5. Name files with the `<YYYY-MM-DD[THHMM]>_d+<NNNNN>_<descriptor>` convention, or
   chronological ordering silently breaks.

Shared helpers live in `src/mulbio/data/`: `utils.py` (tiers, timelines, fit manifests),
`genomics_utils.py` and `ehr_tab_utils.py` (tensorization engines), `splits.py` (split
construction), `preprocessed.py` (subject discovery).
