# ADNI (`datasets/adni/`)

Credentialed longitudinal Alzheimer's disease bridge cohort supporting three modalities: 3D brain MRI (`im/brain`), WGS/SNP genomics (`gen`), and longitudinal clinical/cognitive tables (`ehr_tab`).

## Manual Acquisition (`1_download.py` is a stub)
LONI IDA requires an approved Data Use Agreement and interactive web download; `1_download.py` does not fetch data. Stage downloaded archives directly under `datasets/adni/1_raw/`:
* **Imaging:** Unzipped DICOM/NIfTI subject folders or LONI `.zip` exports.
* **Genomics:** Joint-called WGS `.vcf.tar` archives or per-subject `*_snps.zip` archives (in `1_raw/` or `1_raw/gen/`).
* **Clinical / Tabular:** `ADNIMERGE*.csv` / `ADNIMERGE2*.csv` tables placed under `1_raw/`.

## Quirks & Considerations
* **DICOM conversion dependency:** `2_preprocess.py` prefers `dcm2niix` on `PATH` and falls back to the `dicom2nifti` Python package; at least one must be installed to convert raw LONI DICOM exports.
* **Dynamic `t0` rebasing:** Because ADNI imaging and `ADNIMERGE` visits can arrive out of chronological order (or across multiple LONI zip batches), `2_preprocess.py` tracks each subject's earliest acquisition date and rebases existing `d+NNNNN` filenames if an earlier baseline scan is discovered later.
* **De-identified study dates:** ADNI calendar dates are study-specific and partially shifted; rely on relative `days_from_t0` for longitudinal modeling.
* **Optional tabular & covariate enrichment:** Without `ADNIMERGE`-style CSVs in `1_raw/`, `im` and `gen` still preprocess cleanly, but `ehr_tab` is skipped and `static_covariates` (`age`, `sex`, `DX`, `APOE`) remain empty.
* **Series filtering:** LONI downloads frequently mix MPRAGE, FLAIR, localizers, and fieldmaps in one folder; pass `--series-regex` to `2_preprocess.py` to restrict converted NIfTI series.

## Cohort-Specific Examples
```bash
# Preprocess all staged modalities (filter imaging to MPRAGE/T1w if needed)
python3 datasets/adni/2_preprocess.py --series-regex "(?i)mprage|t1"
python3 datasets/adni/3_tensorize.py --grid-size 128
```
