# MulBio Data Pipeline & Four-Modality Longitudinal Storage Architecture

This directory houses the self-contained ETL (Extract, Transform, Load), preprocessing, and tensorization pipelines for reproducing MulBio's **four unimodal JEPA encoders** and cross-modal `SharedLatentSpace` ($Z$) alignment from raw upstream biomedical corpora.

> **Package & Git Boundary:** Nothing inside `data/` is bundled into the `pip install mulbio` wheel, and **all dataset payloads (`1_raw/`, `2_preprocessed/`, `3_tensor/`) are excluded from Git via `.gitignore`**. Only reproducible pipeline scripts (`*.py`) and documentation live in version control.

---

## 1. Directory Hierarchy

Each dataset cohort resides under `data/<dataset>/` alongside three numbered execution scripts (`1_raw.py`, `2_preprocess.py`, `3_tensorize.py`) and three corresponding storage tiers (`1_raw/`, `2_preprocessed/`, `3_tensor/`):

- **Tier 1 (`1_raw/`)** holds unsplit, as-downloaded upstream archives, multi-sample chromosome VCF panels, clinical notes dumps, or bulk relational tables exactly as distributed by the data custodian.
- **Tier 2 (`2_preprocessed/`)** and **Tier 3 (`3_tensor/`)** split records by `{subj_id}` and partition each subject's data into **four flat canonical modality subdirectories**—each feeding a distinct modality-specific JEPA encoder:
  - `im/brain/` $\rightarrow$ **Imaging JEPA** (3D neuroimaging volumes, 2D radiographs, CT/PET/MRI)
  - `ehr_txt/` $\rightarrow$ **EHR Text JEPA** (unstructured clinical notes, discharge summaries, radiology/pathology reports)
  - `ehr_tab/` $\rightarrow$ **EHR Tabular JEPA** (structured longitudinal labs, vitals, medications, procedures, diagnoses, demographics, survival/censoring)
  - `gen/` $\rightarrow$ **Genomic JEPA** (phased/unphased WGS variants, SNP arrays, structural variants)

```text
data/
├── README.md
├── __init__.py
├── utils.py                              # Shared disk guardrails, timestamp formatters, atomic staging & path helpers
│
└── <dataset>/                            # e.g., adni, mimic_iv, 1000_genomes, oasis, abide, eicu, uk_biobank
    ├── __init__.py
    ├── 1_raw.py                          # Step 1: Upstream download / credentialed sync -> 1_raw/
    ├── 2_preprocess.py                   # Step 2: Subject extraction & t0 temporal anchoring -> 2_preprocessed/
    ├── 3_tensorize.py                    # Step 3: Normalization, resampling & tokenization -> 3_tensor/
    │
    ├── 1_raw/                            # TIER 1: Unsplit vendor / archive drops (ephemeral on training VMs)
    │   └── <as-downloaded files>         #   e.g., ADNI_MRI.zip, chr1..22.vcf.gz, hosp/*.csv.gz, note/*.csv.gz
    │
    ├── 2_preprocessed/                   # TIER 2: Canonical domain-standard formats, chronologically named
    │   ├── _metadata/                    #   Cohort-level codebooks, normalization stats & tokenizer manifests
    │   └── {subj_id}/
    │       ├── subject_timeline.json     #   Subject baseline anchor (t0_iso, age_at_t0, static & survival metadata)
    │       ├── im/<body_part>/                       #   YYYY-MM-DD[THHMM]_d+NNNNN_<desc>.nii.gz (+ .json sidecar)
    │       ├── ehr_txt/                  #   YYYY-MM-DD[THHMM]_d+NNNNN_<note-type>_<idx>.parquet (or .txt/.json)
    │       ├── ehr_tab/                  #   YYYY-MM-DD_to_YYYY-MM-DD_events.parquet (+ outcomes.json)
    │       └── gen/                      #   static_whole-genome.zarr (or dated prefix for somatic/RNA biopsies)
    │
    └── 3_tensor/                         # TIER 3: Deep-learning-ready PyTorch tensors (.pt)
        ├── manifest.parquet              #   Auto-compiled derived index of all .pt files & timestamps (fast lookup)
        └── {subj_id}/
            ├── subject_timeline.json     #   Mirrored baseline anchor & right-censored outcome summary
            ├── im/<body_part>/  # e.g., im/brain/, im/chest/
            │   ├── 2006-05-02_d+00000_ses-bl_t1-mprage_s03.pt
            │   ├── 2006-11-15_d+00197_ses-m06_t1-mprage_s04.pt
            │   └── 2008-05-08_d+00737_ses-m24_t1-mprage_s02.pt
            ├── ehr_txt/
            │   ├── 2006-05-02T0915_d+00000_clin-note_01.pt
            │   └── 2008-05-08T1430_d+00737_clin-note_01.pt
            ├── ehr_tab/
            │   └── 2006-05-02_to_2011-05-19_trajectory.pt
            └── gen/
                └── static_wgs-grch38.pt
```

> **Sparse Modality Presence:** Only modalities actually available for a given subject and cohort are materialized on disk. For example, a `1000_genomes` subject only has `{subj_id}/gen/`; a `mimic_iv` subject linked to `mimic-iv-note` and `mimic-cxr` populates `{subj_id}/ehr_tab/`, `{subj_id}/ehr_txt/`, and `{subj_id}/im/brain/`; and an `adni` or `uk_biobank` bridge subject can populate all four (`im/brain/`, `ehr_txt/`, `ehr_tab/`, `gen/`). Multimodal data loaders check modality presence dynamically to build masks for `SharedLatentSpace` ($Z$).

---

## 2. Longitudinal Timestamp & Naming Architecture

Because MulBio targets **longitudinal outcome modeling** via direct JEPA latent transitions ($z_{t + \Delta t} = f_{\text{JEPA}}(z_t, \Delta t, a_t)$) as well as **time-aligned cross-modal synthesis**, acquisition dates must be both **immediately transparent to humans inspecting the filesystem** and **mathematically consistent across de-identified cohorts** (such as MIMIC-IV, where each patient's calendar dates are shifted independently into random future years like `2134`–`2189` for HIPAA compliance).

MulBio solves this with a four-part hybrid temporal schema:

### 2.1 Flat Chronological Filenames (`YYYY-MM-DD[THHMM]_d+NNNNN_<stem>`)

Rather than nesting dozens of single-file date folders under `{subj_id}/{modality}/` (which causes inode bloat across multi-day ICU stays and breaks down for continuous tabular streams or static genomics) or maintaining fragile sidecar text lists that drift out of sync, **every episodic file carries its ISO acquisition date and baseline day offset directly in its filename prefix**:

| Modality / Asset Type | Filename Pattern | Example | Rationale |
| :--- | :--- | :--- | :--- |
| **Episodic Encounters** (`im/brain/`, `ehr_txt/`, longitudinal omics) | `YYYY-MM-DD_d±NNNNN_<desc>.<ext>`<br>*(or `YYYY-MM-DDTHHMM_...` when intraday time is known)* | `2008-05-08_d+00737_ses-m24_t1.pt`<br>`2154-03-11T1430_d+00002_radiology_01.pt` | Standard `ls` and `sorted(Path.glob("*.pt"))` sort encounters in exact chronological order while displaying both the calendar date and elapsed days since $t_0$. Negative lookback events prior to $t_0$ use `d-NNNNN`. |
| **Relative-Only Cohorts** *(no calendar date provided)* | `nodate_d±NNNNN_<desc>.<ext>` | `nodate_d+00180_followup-mri.pt` | Preserves lexical day-offset sorting when custodians strip calendar dates and release only `days_from_baseline`. |
| **Dense Event Streams** (`ehr_tab/`) | `YYYY-MM-DD_to_YYYY-MM-DD_trajectory.<ext>` | `2154-03-09_to_2158-11-22_trajectory.pt` | Packs thousands of irregular labs/vitals/ICD codes into a single memory-mappable tensor with per-event `days_from_t0` arrays while exposing the subject's full observation span in `ls`. |
| **Time-Invariant Priors** (germline `gen/`) | `static_<desc>.<ext>` | `static_wgs-grch38.pt` | Explicitly signals that germline variants act as a time-invariant conditioning prior across all $t$, rather than an event restricted to a blood-draw date. |

### 2.2 Per-Subject Baseline Anchor (`subject_timeline.json`)

During `2_preprocess.py`, each subject's reference time $t_0$ (defined as the earliest baseline visit, index hospital admission, or earliest observed clinical timestamp across all modalities) is written to `{subj_id}/subject_timeline.json` (and mirrored into `3_tensor/{subj_id}/subject_timeline.json`):

```json
{
  "subject_id": "002_S_0413",
  "dataset": "adni",
  "t0_iso": "2006-05-02T00:00:00",
  "dates_are_deid_shifted": false,
  "age_at_t0_years": 76.3,
  "sex": "F",
  "last_followup_days": 1843.0,
  "outcomes": {
    "event_observed": false,
    "time_to_event_days": 1843.0,
    "endpoint_label": "dementia_conversion"
  }
}
```

### 2.3 Self-Contained In-Tensor Temporal Metadata (`days_from_t0`)

PyTorch training loops **never rely on regex-parsing filenames** at runtime. Every `.pt` dictionary saved in `3_tensor/` embeds explicit temporal fields using pure tensors and Python primitives (compatible with PyTorch 2.6+ `torch.load(..., weights_only=True, mmap=True)`):

- **Episodic `.pt` payloads (`im/brain/`, `ehr_txt/`):**
  - `"acq_date_iso"`: `str` (e.g., `"2008-05-08T10:15:00"`, or `""` if unavailable)
  - `"days_from_t0"`: scalar `torch.float32` tensor (e.g., `tensor(737.4271)`—exact fractional days from $t_0$, preserving sub-day ICU precision for continuous rotary/Fourier time embeddings)
- **Stream `.pt` payloads (`ehr_tab/`):**
  - `"span_start_iso"` / `"span_end_iso"`: `str`
  - `"days_from_t0"`: 1D `torch.float32` tensor of shape `[T]` giving exact elapsed days for every tabular event
  - `"delta_t_days"`: 1D `torch.float32` tensor of shape `[T]` giving inter-event step sizes
- **Static `.pt` payloads (germline `gen/`):**
  - `"is_static"`: `True`
  - `"days_from_t0"`: scalar `torch.float32` tensor set to `float("nan")`

### 2.4 Auto-Compiled Cohort Manifest (`3_tensor/manifest.parquet`)

For fast `Dataset.__init__` filtering (e.g., selecting all subjects with $\ge 2$ MRI scans separated by $\ge 180$ days, or pairing chest X-rays within $\pm 24$ hours of an ICU note), `data.utils.build_tensor_manifest(dataset)` scans `3_tensor/{subj_id}/` and compiles `data/<dataset>/3_tensor/manifest.parquet`. Because every file and tensor carries its own timestamp, `manifest.parquet` is a **purely derived cache**—never a fragile single point of failure—and can be regenerated at any time in seconds.

---

## 3. Storage Tiers & Modality Schemas

| Tier | Folder | Subject Split? | Purpose & Design Rationale | Representative Formats |
| :--- | :--- | :---: | :--- | :--- |
| **Tier 1** | `1_raw/` | **No** | Preserves untouched upstream archives and bulk multi-patient tables so checksums and provenance remain intact. Safe to purge on disk-constrained GPU VMs once Tier 2 extraction completes. | `.zip`, `.tar.gz`, `.dcm`, multi-sample `.vcf.gz` + `.tbi`, bulk `.csv.gz` |
| **Tier 2** | `2_preprocessed/` | **Yes**<br>`{subj_id}/{im,ehr_txt,ehr_tab,gen}` | Converts monolithic raw drops into clean, chronologically named, domain-standard files per subject and modality. Decouples expensive I/O (`dcm2niix`, VCF slicing, multi-table SQL/CSV joins) from model hyperparameter sweeps. | **im:** `.nii.gz` + `.json`, `.png`<br>**ehr_txt:** `.parquet` / `.json`<br>**ehr_tab:** `.parquet` + `.json`<br>**gen:** `.zarr` |
| **Tier 3** | `3_tensor/` | **Yes**<br>`{subj_id}/{im,ehr_txt,ehr_tab,gen}` | Compact, pre-normalized PyTorch `.pt` dictionaries ready for `mmap=True` loading. Fast to regenerate whenever image resolution, text/variant tokenizers, or tabular binning schemes change. | `.pt` + derived `manifest.parquet` |

### 3.1 `im/brain/` — Medical & Neuroimaging (`ImagingJEPA`)

- **Tier 2 (`2_preprocessed/{subj_id}/im/brain/`):**
  - `YYYY-MM-DD[THHMM]_d±NNNNN_<series>.nii.gz` (3D MRI/CT/PET) or `.png` (2D CXR/DX) paired with matching `.json` sidecars recording `SeriesDescription`, acquisition ISO timestamp, `days_from_t0`, scanner parameters, and pixel/voxel spacing.
- **Tier 3 (`3_tensor/{subj_id}/im/brain/*.pt`):**
  - Reoriented to canonical **RAS+** orientation (3D), foreground-masked intensity clipping ($[0.5, 99.5]$ percentiles) + z-score normalization, resampled to target grid.
  - Keys: `volume` or `image` (`float16`/`bfloat16`), `affine` (`float32` $4 \times 4$), `orig_shape` (`int32`), `voxel_spacing_mm` (`float32`), `days_from_t0` (`float32` scalar), `acq_date_iso` (`str`), `series_description` (`str`).

### 3.2 `ehr_txt/` — Unstructured Clinical Text (`EHRTextJEPA`)

- **Tier 2 (`2_preprocessed/{subj_id}/ehr_txt/`):**
  - Chronologically named per-encounter clinical note files (`YYYY-MM-DD[THHMM]_d±NNNNN_<note-type>_<idx>.parquet` or `.json`) containing `note_id`, `acq_date_iso`, `days_from_t0`, `note_type` (`discharge`, `radiology`, `nursing`, `echo`, `clinical_summary`), and normalized UTF-8 `text`.
- **Tier 3 (`3_tensor/{subj_id}/ehr_txt/*.pt`):**
  - Tokenized document/chunk tensors for masked latent span prediction in `EHRTextJEPA`.
  - Keys: `input_ids` (`int32` `[N_chunks, L]`), `attention_mask` (`bool` `[N_chunks, L]`), `note_type_id` (`int16` scalar), `days_from_t0` (`float32` scalar), `acq_date_iso` (`str`).

### 3.3 `ehr_tab/` — Structured Longitudinal EHR (`EHRTabularJEPA`)

- **Tier 2 (`2_preprocessed/{subj_id}/ehr_tab/`):**
  - `YYYY-MM-DD_to_YYYY-MM-DD_events.parquet`: Unified longitudinal event stream sorted by `days_from_t0` (`days_from_t0`, `acq_date_iso`, `table_source`, `code`, `numeric_value`, `unit`, `categorical_value`, `is_abnormal`).
- **Tier 3 (`3_tensor/{subj_id}/ehr_tab/YYYY-MM-DD_to_YYYY-MM-DD_trajectory.pt`):**
  - Packed temporal sequences normalized against `_metadata/tabular_stats.json`.
  - Keys: `code_ids` (`int32` `[T]`), `numeric_values` (`float32` `[T]`), `has_numeric_mask` (`bool` `[T]`), `days_from_t0` (`float32` `[T]`), `delta_t_days` (`float32` `[T]`), `static_features` (`float32` `[S]`), `span_start_iso` (`str`), `span_end_iso` (`str`), `event_observed` (`bool`), `time_to_event_days` (`float32`).

### 3.4 `gen/` — Genomics & Variant Stores (`GenomicJEPA`)

- **Tier 2 (`2_preprocessed/{subj_id}/gen/`):**
  - `static_whole-genome.zarr` (germline WGS/SNP calls) or `YYYY-MM-DD_d±NNNNN_somatic.zarr` (longitudinal tumor biopsies), partitioned by contig (`chr1`–`chr22`, `chrX`, `chrY`) with `pos`, `ref`, `alt`, `zygosity`, and quality/annotation tracks.
- **Tier 3 (`3_tensor/{subj_id}/gen/static_wgs-grch38.pt`):**
  - Windowed or hierarchical variant-set tensors for `GenomicJEPA`.
  - Keys: `contig_ids` (`int8` `[N]`), `positions` (`int32` `[N]`), `ref_alt_tokens` (`int16` `[N, ...]`), `zygosity` (`int8` `[N]`), `window_ids` (`int32` `[N]`), `is_static` (`bool`), `days_from_t0` (`float32` `NaN` for germline).

---

## 4. Running Pipeline Steps

All dataset scripts resolve paths and temporal prefixes through `data.utils` (`VALID_MODALITIES = {"im", "ehr_txt", "ehr_tab", "gen"}`) and run as modules from the **repository root** (`mulbio/`):

```bash
# Install optional ETL & preprocessing dependencies
pip install -e ".[pipeline]"

# System binary required for neuroimaging DICOM -> NIfTI conversion (ADNI, OASIS, etc.)
# macOS:  brew install dcm2niix
# Ubuntu: sudo apt-get update && sudo apt-get install -y dcm2niix

# Step 1: Download or sync raw upstream files into data/<dataset>/1_raw/
python3 -m data.mimic_iv.1_raw --help

# Step 2: Extract & chronologically prefix per-subject files into 2_preprocessed/{subj_id}/{modality}/
python3 -m data.adni.2_preprocess \
  --max-subjects 50 \
  --min-free-gb 25 \
  --series-regex "(?i)(mprage|spgr|t1)"

# Step 3: Tensorize into 3_tensor/{subj_id}/{modality}/ & rebuild 3_tensor/manifest.parquet
python3 -m data.adni.3_tensorize \
  --max-subjects 50 \
  --target-shape 128 128 128 \
  --dtype float16 \
  --min-free-gb 25
```

---

## 5. Shared Pipeline Utilities (`data/utils.py`)

When implementing `1_raw.py`, `2_preprocess.py`, or `3_tensorize.py` for a new cohort:

1. **Modality Keys:** Pass `"im"`, `"ehr_txt"`, `"ehr_tab"`, or `"gen"` to `get_subject_dir(dataset, tier, subject_id, modality)`. Directories starting with `_` (such as `_metadata/`) or `.` are skipped automatically by `iter_subject_modality_dirs()`.
2. **Temporal Prefix & Anchor Helpers:**
   - `write_subject_timeline()` / `read_subject_timeline()` manage `{subj_id}/subject_timeline.json` and compute exact fractional `compute_days_from_t0(acq_dt, t0_dt)`.
   - `format_temporal_filename(stem, ext, acq_dt=..., days_from_t0=..., include_time=...)` produces canonical `YYYY-MM-DD[THHMM]_d±NNNNN_<stem>.<ext>` names (or `static_<stem>.<ext>` when `is_static=True`).
   - `format_span_filename(stem, ext, start_dt, end_dt)` produces `YYYY-MM-DD_to_YYYY-MM-DD_<stem>.<ext>` for `ehr_tab/` streams.
3. **Disk Guardrails & Atomic Writes:** Use `ensure_free_space()`, `atomic_subject_dir()`, and `save_tensor_atomic()` so partial runs never leave corrupt `.pt` files or touch sibling modalities under `{subj_id}/`.