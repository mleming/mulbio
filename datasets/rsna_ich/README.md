# RSNA Intracranial Hemorrhage Detection (`datasets/rsna_ich/`)

Three-tier ETL pipeline for the **RSNA 2019 Brain CT Hemorrhage Challenge** dataset
([Kaggle](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection) ·
[AWS Open Data Registry](https://registry.opendata.aws/rsna-intracranial-hemorrhage-detection/)).

## Overview

| Property | Value |
| :--- | :--- |
| **Access Level** | 🟡 Level 2 (Free Kaggle account + competition rules acceptance; non-commercial research/educational use) |
| **Modalities** | `im` (`im/brain/` — 3D head CT volumes reconstructed from axial DICOM slices) + 6-class ICH subtype labels |
| **Scale** | ~25,000+ head CT exams (~674,258 train + ~121,232 test DICOM slices; ~18,938 train subjects) |
| **Raw Size** | ~180 GB compressed (`.zip`) / ~400+ GB unpacked DICOMs |
| **Citation** | Flanders AE, et al. *Construction of a Machine Learning Dataset through Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge.* Radiology: Artificial Intelligence, 2020;2(3):e190211. |

> [!IMPORTANT]
> **Data governance.** You may not redistribute raw or derived copies of this dataset. Keep `1_raw/`, `2_preprocessed/`, and `3_tensor/` strictly local to your authorized machine.

## Labels

Each training slice carries six binary annotations (`stage_2_train.csv`), aggregated to both study-level binary flags and per-slice arrays in Tier-2 `.json` sidecars and Tier-3 `.pt` payloads:

1. `any` — any intracranial hemorrhage present
2. `epidural` — epidural hemorrhage (EDH)
3. `intraparenchymal` — intraparenchymal hemorrhage (IPH)
4. `intraventricular` — intraventricular hemorrhage (IVH)
5. `subarachnoid` — subarachnoid hemorrhage (SAH)
6. `subdural` — subdural hemorrhage (SDH)

## Pipeline Usage

### 1. Download (`1_download.py`)

First accept the competition rules on [Kaggle](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection/rules) and place your API credentials in `~/.kaggle/kaggle.json` (`chmod 600`) or `~/.config/mulbio/secrets.env` (`KAGGLE_USERNAME` / `KAGGLE_KEY`).

```bash
# Safe smoke test: download labels/CSVs only (~50 MB)
python3 datasets/rsna_ich/1_download.py --labels-only

# Full download + bounded local extraction (default extracts up to 2,000 DICOMs to protect disk space)
python3 datasets/rsna_ich/1_download.py --max-dicoms 5000

# Full extraction (requires >= 450 GB free disk)
python3 datasets/rsna_ich/1_download.py --full-extract
```

### 2. Preprocess (`2_preprocess.py`)

Groups axial DICOM slices by `(PatientID, StudyInstanceUID, SeriesInstanceUID)`, sorts slices along `ImagePositionPatient[2]` (falling back to `InstanceNumber`), converts pixel arrays to **Hounsfield Units (HU)**, and writes 3D NIfTI volumes (`.nii.gz`), label `.json` sidecars, and `subject_timeline.json` into `2_preprocessed/<subject_id>/`.

```bash
# Bounded test run (50 subjects)
python3 datasets/rsna_ich/2_preprocess.py --max-subjects 50 --workers 4

# Full cohort
python3 datasets/rsna_ich/2_preprocess.py --max-subjects 0 --workers 8
```

### 3. Tensorize (`3_tensorize.py`)

Resamples each 3D head CT NIfTI to a uniform grid (default `128x128x128`), applies CT Hounsfield windowing (`brain` 1-channel default for `ImagingJEPA` compatibility, or `multi` 3-channel brain/subdural/bone), and writes `weights_only=True`-safe `.pt` tensors into `3_tensor/<subject_id>/im/brain/`.

```bash
# Standard 1-channel brain-windowed 3D volumes ([1, 128, 128, 128])
python3 datasets/rsna_ich/3_tensorize.py --max-subjects 0 --window-mode brain

# Optional 3-channel neuroradiology windowing ([3, 128, 128, 128]: brain / subdural / bone)
python3 datasets/rsna_ich/3_tensorize.py --max-subjects 0 --window-mode multi
```
