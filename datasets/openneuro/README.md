# OpenNeuro BIDS Neuroimaging (`datasets/openneuro/`)

Three-stage acquisition, harmonization, and tensorization pipeline for public [OpenNeuro](https://openneuro.org/) BIDS datasets (`s3://openneuro.org`, Creative Commons CC0), with first-class support for longitudinal multi-session brain MRI and multi-contrast (`T1w`, `T2w`, `FLAIR`) view pairing under `im/<body_part>/`.

## Three-Stage Architecture

1. **`1_download.py`** (`s3://openneuro.org/<ds_id>/` -> `datasets/openneuro/1_raw/<ds_id>/`)
   - Indexes public BIDS trees directly over anonymous path-style HTTPS (`https://s3.amazonaws.com/openneuro.org`) and downloads files via `aws s3 cp --no-sign-request` or stdlib `urllib` with no login required.
   - Prunes bulky `derivatives/`, `sourcedata/`, and `stimuli/` trees by default while preserving root/session BIDS metadata (`dataset_description.json`, `participants.tsv`, `*_sessions.tsv`, `*_scans.tsv`) and validating gzipped 348-byte NIfTI-1 headers plus S3 single-part ETag MD5 checksums.
   - Supports optional `--tag <snapshot_version>` pinning via `--backend openneuro-py` (`pip install openneuro-py`).
2. **`2_preprocess.py`** (`1_raw/<ds_id>/` -> `2_preprocessed/<ds_id>_<sub-XX>/im/<body_part>/`)
   - Namespaces participants as `<ds_id>_<sub-XX>` (e.g., `ds007116_sub-01`) so identical `sub-01` BIDS IDs across independent studies do not collide.
   - Extracts participant covariates (`age_years`, `sex`, clinical/group columns) from `participants.tsv` and resolves longitudinal offsets (`days_from_t0`) from `*_scans.tsv` (`acq_time`), `*_sessions.tsv` (`acq_time` or per-session `age` deltas), or `ses-*` offset tags.
   - Routes scans to `im/<body_part>/` (`im/brain/` by default, or `im/spine/` when BIDS JSON `BodyPartExamined` indicates spinal cord) and reorients volumes to canonical **RAS+** 3D NIfTI-1 (`.nii.gz`) at native spatial resolution alongside `subject_timeline.json`.
3. **`3_tensorize.py`** (`2_preprocessed/` -> `3_tensor/<ds_id>_<sub-XX>/im/<body_part>/`)
   - Resamples Tier-2 RAS+ NIfTIs onto an isotropic cubic grid (`--grid-size 128` by default, yielding $8^3 = 512$ patches at `patch_size=16`), rescales the $4 \times 4$ world affine for `align_corners=False`, foreground z-score normalizes non-zero brain tissue, and saves `weights_only=True` `.pt` shards.

---

## Curated 7-Study Longitudinal & Multi-Contrast Brain MRI Pack

Because OpenNeuro hosts over 1,500 heterogeneous BIDS datasets (including task-only 4D fMRI, EEG/MEG, derivatives-only uploads, and animal studies), users focusing on human structural brain representation learning and longitudinal aging/development trajectories can pull the curated 7-study structural pack below.

Participant and session counts reflect the upstream OpenNeuro snapshots and can vary slightly across snapshot revisions or after excluding sessions without structural runs:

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

* **Optional additions:** [`ds001486`](https://openneuro.org/datasets/ds001486) (~132 children, ~63 longitudinal `ses-T1`/`ses-T2` `T1w`) and [`ds000224`](https://openneuro.org/datasets/ds000224) (*Midnight Scan Club*, 10 adults across 13–14 sessions with repeated `T1w`/`T2w`) follow the same BIDS layout and can be appended directly to `--datasets`.
* **Intentionally excluded look-alikes:**
  * `ds000221` (*MPI-Leipzig Mind-Brain-Body*): anonymous S3 exposes JSON sidecars without the externally annexed anatomical NIfTI volumes.
  * `ds007088`: fMRIPrep derivatives for Penn LEAD (use raw `ds007116` above instead).
  * `ds007022` & `ds004169`: store averaged subject-level `T1w` or single-session `anat/` rather than multi-session structural scans.
  * `ds004265` (macaque) & `ds006663` (mouse): non-human animal BIDS studies that use standard `anat/` folders and should not be mixed into human `im/brain/` pretraining.

---

## Quickstart: Downloading & Tensorizing the 7-Study Pack

Passing `--datatypes anat --suffixes T1w T2w FLAIR` restricts downloads strictly to 3D structural MRI volumes and BIDS TSV/JSON metadata, skipping hundreds of gigabytes of 4D BOLD/dMRI series and auxiliary fieldmaps.

### 1. Preview Planned S3 Keys & Disk Footprint (`--dry-run`)

```bash
python3 datasets/openneuro/1_download.py \
  --datasets ds007116 ds006169 ds001894 ds005012 ds004712 ds008825 ds003592 \
  --datatypes anat \
  --suffixes T1w T2w FLAIR \
  --dry-run
```

### 2. Fast Smoke Test (3 Subjects per Study)

To verify the full 3-stage pipeline end-to-end in ~1–2 GB before mirroring all subjects, cap `--max-subjects 3`:

```bash
python3 datasets/openneuro/1_download.py \
  --datasets ds007116 ds006169 ds001894 ds005012 ds004712 ds008825 ds003592 \
  --datatypes anat \
  --suffixes T1w T2w FLAIR \
  --max-subjects 3

python3 datasets/openneuro/2_preprocess.py --datatypes anat --body-part brain --3d-only
python3 datasets/openneuro/3_tensorize.py --body-part brain --grid-size 128
```

### 3. Full 7-Study Acquisition, Preprocessing & Tensorization

Re-running `1_download.py` without `--max-subjects` skips already-verified NIfTIs and fetches the remaining participants:

```bash
# Step 1: Mirror all structural T1w/T2w/FLAIR scans + BIDS metadata for the 7 studies
python3 datasets/openneuro/1_download.py \
  --datasets ds007116 ds006169 ds001894 ds005012 ds004712 ds008825 ds003592 \
  --datatypes anat \
  --suffixes T1w T2w FLAIR

# Step 2: Canonicalize to RAS+ 3D NIfTI-1 + subject_timeline.json in 2_preprocessed/<sid>/im/brain/
python3 datasets/openneuro/2_preprocess.py --datatypes anat --body-part brain --3d-only

# Step 3: Resample to 128^3 foreground-normalized .pt shards in 3_tensor/<sid>/im/brain/
python3 datasets/openneuro/3_tensorize.py --body-part brain --grid-size 128
```

---

## Training `ImagingJEPA` (Standalone or Multi-Cohort Pooled)

### Standalone OpenNeuro Training

```bash
python3 trainer.py configs/openneuro_im.json
```

> **Sampling balance tip:** Because `ds004712` contains up to 43 travelling-head sessions per adult whereas 2-wave studies have 2 sessions per participant, setting `"sample_unit": "subject"` in `configs/openneuro_im.json` weights each participant equally per epoch instead of weighting by raw visit count (`"visit"`).

### Joint Multi-Cohort Brain Pretraining (`ADNI + OASIS + ABIDE + OpenNeuro`)

Once `scripts/enable_multi_cohort_pooling.py` has been applied, `trainer.py` and `build_subject_dataset_splits` accept a list of cohorts (`"dataset": ["adni", "oasis", "abide", "openneuro"]`), performing cohort-stratified `train`/`val`/`test` splitting with `<cohort>:<subject_id>` namespace isolation and preserving each cohort's individual `splits_seed42.json` benchmark split:

```bash
python3 trainer.py configs/pooled_brain_im.json
```

When cohort sizes differ substantially (for example, ~1,000 ABIDE subjects alongside a 40-subject OASIS subset), set `"sample_unit": "cohort"` inside `configs/pooled_brain_im.json` to sample uniformly across active cohorts first during training.