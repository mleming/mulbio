# MIMIC-IV + MIMIC-CXR-JPG + Notes + ECG (`datasets/mimic_iv/`)

Credentialed multimodal hospital/ICU bridge cohort from PhysioNet covering structured labs/vitals (`ehr_tab`), 2D chest radiographs (`im/chest`), clinical & radiology notes (`ehr_txt`), and ECG machine measurements (`ehr_tab` + `ehr_txt`).

## Credentials & Modular Downloads
Credentials are read from `~/.netrc` or `~/.config/mulbio/secrets.env` (`PHYSIONET_USERNAME` / `PHYSIONET_PASSWORD`, `chmod 600`). `1_download.py` combines four PhysioNet projects into `datasets/mimic_iv/1_raw/`:
* **MIMIC-IV v3.1** (`hosp/`, `icu/`): downloaded by default.
* **MIMIC-CXR-JPG v2.1.0**: downloaded by default, **~575 GB full**. On VMs with <600 GB free disk, cap it using `--cxr-max-subjects N`, `--cxr-partitions p10`, `--cxr-metadata-only`, or `--skip-cxr`.
* **MIMIC-IV-Note v2.2:** downloaded by default (pass `--skip-notes` to opt out).
* **Optional add-ons:** `--include-cxr-reports` (`mimic-cxr-reports.zip`) and `--include-ecg-measurements` (MIMIC-IV-ECG v1.0 `machine_measurements.csv`, ~174 MB).

## Quirks & Considerations
* **HIPAA date shifting (years 2100-2200):** All MIMIC-IV timestamps are shifted per `subject_id` into the 2100-2200 range. Within-patient intervals (`days_from_t0`) and time-of-day are preserved, but calendar dates are not comparable across patients.
* **Official split enforcement (`mimic-cxr-2.0.0-split.csv.gz`):** `mulbio.data.official_splits` automatically honors the published MIMIC-CXR `train`/`validate`/`test` split (mapping `validate` -> `val`) whenever `use_official_split: true`.
* **2D chest imaging (`im/chest/*.jpg`):** Unlike the 3D brain MRI cohorts, MIMIC-CXR stores 2D JPEGs alongside `.json` sidecars holding view position (`PA`/`AP`/`LATERAL`) and CheXpert/NegBio labels. Do not mix `im/chest` into 3D `im/brain` Stage 1 runs.
* **Long-format Tier-2 event CSVs & item labels:** `2_preprocess.py` streams 400M+ rows through 256 disk-spill hash buckets (`--num-buckets`) and writes long-format per-encounter CSVs (`charttime_iso,days_from_t0,feature_key,valuenum,valueuom,flag`) restricted to the `--top-k-items` (default 128) most frequent `lab:<itemid>` and `icu:<itemid>` codes. Human-readable names come from `1_raw/hosp/d_labitems.csv.gz` and `1_raw/icu/d_items.csv.gz` (auto-resolved by `mulbio-view`).
* **Multimodal cohort filtering:** Pass `--require-cxr` to `2_preprocess.py` to restrict preprocessing to subjects who have at least one downloaded chest X-ray on disk.

## Cohort-Specific Examples
```bash
# Bounded multimodal download (full MIMIC-IV tables + notes + 200 CXR subjects)
python3 datasets/mimic_iv/1_download.py --include-notes --cxr-max-subjects 200

# Preprocess strictly subjects with CXR + EHR, then tensorize
python3 datasets/mimic_iv/2_preprocess.py --require-cxr --max-subjects 200
python3 datasets/mimic_iv/3_tensorize.py
```
