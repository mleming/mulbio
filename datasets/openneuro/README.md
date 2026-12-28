# OpenNeuro BIDS Neuroimaging (`datasets/openneuro/`)

Three-stage acquisition, harmonization, and tensorization pipeline for public [OpenNeuro](https://openneuro.org/) BIDS datasets (`s3://openneuro.org`, Creative Commons CC0), supporting longitudinal multi-session brain MRI and multi-contrast (`T1w`, `T2w`, `FLAIR`) view pairing under `im/brain/`.

All three scripts (`1_download.py`, `2_preprocess.py`, `3_tensorize.py`) run unattended with **zero CLI arguments** so `scripts/submit_job.py` can execute any stage directly without cohort-specific flags.

## Zero-Argument Pipeline Contract (`submit_job.py` Compatible)

1. **`python3 datasets/openneuro/1_download.py`** (`s3://openneuro.org/<ds_id>/` -> `datasets/openneuro/1_raw/<ds_id>/`)
   - With no arguments, automatically mirrors the curated **7-study longitudinal & multi-contrast human structural brain MRI pack** (`ds007116`, `ds006169`, `ds001894`, `ds005012`, `ds004712`, `ds008825`, `ds003592`), restricted to `anat` (`T1w`, `T2w`, `FLAIR`) NIfTIs and BIDS TSV/JSON metadata while pruning `derivatives/` and 4D functional/diffusion folders.
   - Validates exact byte counts, 348-byte gzipped NIfTI-1 headers, and S3 single-part ETag MD5 checksums.
2. **`python3 datasets/openneuro/2_preprocess.py`** (`1_raw/<ds_id>/` -> `2_preprocessed/<ds_id>_<sub-XX>/im/brain/`)
   - With no arguments, discovers all downloaded `dsXXXXXX/` folders in `1_raw/`, defaults to `--datatypes anat`, `--body-part brain`, 3D-only structural volumes (`T1w`, `T2w`, `FLAIR`, `PDw`, `UNIT1`, `MP2RAGE`, `T2starw`), skips multi-frame 4D or phase-only series, and namespaces participants as `<ds_id>_<sub-XX>`.
   - Extracts `participants.tsv` covariates and longitudinal `*_sessions.tsv` / `*_scans.tsv` timestamps (`days_from_t0`), reorienting every volume to canonical **RAS+** 3D NIfTI-1 (`.nii.gz`) alongside `subject_timeline.json`.
3. **`python3 datasets/openneuro/3_tensorize.py`** (`2_preprocessed/` -> `3_tensor/<ds_id>_<sub-XX>/im/brain/`)
   - With no arguments, compiles all Tier-2 RAS+ NIfTIs into `128^3` foreground-normalized, `weights_only=True` PyTorch `.pt` shards (`patch_size=16` -> $8^3 = 512$ patches) with rescaled $4 \times 4$ affines.

---

## Default 7-Study Longitudinal & Multi-Contrast Brain MRI Pack

Participant and session counts reflect the upstream OpenNeuro snapshots and may vary slightly across snapshot updates or after excluding sessions without structural scans:

| Accession | Study Focus & Link | Participants & Sessions | Structural Contrasts | Role in `mulbio` Pretraining |
| :--- | :--- | :--- | :--- | :--- |
| **`ds007116`** | [Penn LEAD: Executive Functioning in Adolescent Development](https://openneuro.org/datasets/ds007116) | ~126 subjects, up to 3 longitudinal visits (`ses-1`..`ses-3`) | `T1w` + 2 `T2w` per session | Multi-visit developmental trajectories plus 3 co-registered structural views per visit |
| **`ds006169`** | [Early Brain Development & Language Trajectories](https://openneuro.org/datasets/ds006169) | ~80 subjects, up to 5 longitudinal visits (`ses-01`..`ses-05`) | Defaced `T1w` | Dense early-childhood structural growth from infancy through emergent reading |
| **`ds001894`** | [Longitudinal Brain Correlates of Multisensory Lexical Processing](https://openneuro.org/datasets/ds001894) | ~188 children (~49 rescanned ~2.5 yr later across 237 sessions) | 1 mm MPRAGE `T1w` | Multi-year pediatric longitudinal pairs (`ses-T1`, `ses-T2`) on a single 3T scanner |
| **`ds005012`** | [Adolescent Health Risk Behavior (AHRB) Study](https://openneuro.org/datasets/ds005012) | ~60 subjects, 2 longitudinal waves (2017–2021) | `T1w` + `T2w` | Paired `T1w`/`T2w` positive views across multi-year adolescent follow-ups |
| **`ds004712`** | [ON-Harmony Travelling-Heads 3T Resource](https://openneuro.org/datasets/ds004712) | ~20 healthy adults, up to 43 sessions across 6 scanners / 3 vendors | `T1w` + `T2w FLAIR` | Cross-vendor (Siemens, Philips, GE) within-subject repeats for scanner invariance |
| **`ds008825`** | [MIRROR: Myelin Imaging Reliability & Reproducibility](https://openneuro.org/datasets/ds008825) | ~26 healthy adults, 2 test-retest sessions | `T1w` + `T2w` | Adult test-retest anchor with paired `T1w`/`T2w` structural contrasts |
| **`ds003592`** | [Neurocognitive Aging Data Release](https://openneuro.org/datasets/ds003592) | ~301 healthy adults (younger & older cohorts; `anat/` in `ses-1`) | `T1w` (~301) + `FLAIR` (~246) | Extends lifespan coverage into older adulthood with ~246 `T1w` + `FLAIR` view pairs |

### Optional Expansion & Excluded Look-Alike Accessions

* **Optional additions:** [`ds001486`](https://openneuro.org/datasets/ds001486) (~132 children, ~63 longitudinal `ses-T1`/`ses-T2` `T1w`) and [`ds000224`](https://openneuro.org/datasets/ds000224) (*Midnight Scan Club*, 10 adults across 13–14 sessions with repeated `T1w`/`T2w`) can be pulled by passing `--datasets ds001486 ds000224` to `1_download.py`; `2_preprocess.py` and `3_tensorize.py` pick them up automatically without extra flags.
* **Intentionally excluded look-alikes:** `ds000221` (externally annexed NIfTIs absent on anonymous S3), `ds007088` (fMRIPrep derivatives for `ds007116`), `ds007022` & `ds004169` (averaged or single-session `anat/`), and `ds004265` / `ds006663` (non-human macaque/mouse BIDS studies).

---

## Usage

### Standard Zero-Argument Execution (Direct or via `submit_job.py`)

```bash
python3 datasets/openneuro/1_download.py
python3 datasets/openneuro/2_preprocess.py
python3 datasets/openneuro/3_tensorize.py
```

### Optional Interactive Overrides (Dry-Run, Smoke Caps, Custom Studies)

```bash
# Preview planned S3 keys and disk footprint for the default 7-study pack
python3 datasets/openneuro/1_download.py --dry-run

# Fast smoke run (3 subjects per study) before mirroring full cohorts
python3 datasets/openneuro/1_download.py --max-subjects 3
python3 datasets/openneuro/2_preprocess.py
python3 datasets/openneuro/3_tensorize.py

# Pull an arbitrary OpenNeuro study (or spinal cord BIDS study routed via --body-part auto)
python3 datasets/openneuro/1_download.py --datasets ds000102
python3 datasets/openneuro/2_preprocess.py
python3 datasets/openneuro/3_tensorize.py
```

### Stage-1 `ImagingJEPA` Pretraining

```bash
# Standalone OpenNeuro brain MRI pretraining
python3 trainer.py configs/openneuro_im.json

# Pooled cross-cohort brain MRI pretraining (ADNI + OASIS + ABIDE + OpenNeuro)
python3 trainer.py configs/pooled_brain_im.json
```
