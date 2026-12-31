# HiRID v1.1.1 (`datasets/hirid/`)

Credentialed high-time-resolution ICU dataset (`ehr_tab` only) from Bern University Hospital (Inselspital) / ETH Zurich via PhysioNet.

## Credentials & Format Selection
Credentials are read from `~/.netrc` or `~/.config/mulbio/secrets.env` (`PHYSIONET_USERNAME` / `PHYSIONET_PASSWORD`, `chmod 600`).
* **Parquet by default (`--format parquet`, ~7 GB):** Much smaller and faster than the full mirror (`--full-mirror`, ~35+ GB) or `--format csv`. Reading Parquet shards requires `pyarrow`.
* **Stream directly from `.tar.gz`:** `2_preprocess.py` can stream Parquet/CSV shards directly out of the downloaded `.tar.gz` archives without requiring `--unpack`.

## Quirks & Considerations
* **Swiss/European SI unit harmonization:** HiRID records many labs and blood gases in SI units (`mmol/L`, `umol/L`, `kPa`). `2_preprocess.py` converts them via `_convert_unit()` onto US/MIMIC-aligned units (`mg/dL`, `mmHg`, etc.) so cross-ICU channels line up with `mimic_iv` and `eicu` (e.g., glucose `mmol/L * 18.0182`, creatinine `umol/L / 88.42`, partial pressures `kPa * 7.50062`).
* **2-minute raw cadence -> 1-hour bins:** Raw HiRID observations arrive every 2 minutes; `2_preprocess.py` aggregates them into `--bin-hours 1.0` windows via 26-byte binary hash-spill buckets (default 64 buckets) and drops timestamps outside `[-1 day, +180 days]` from ICU admission.
* **Separate pharma stream:** Medication administrations live in `pharma_records` (joined via `(Source Table, ID)` against `hirid_variable_reference.csv`). Pass `--skip-pharma` if you only want physiological observations and labs.
* **Survival labels:** Maps `general_table.csv` `discharge_status` (`alive` / `dead`) and last observation offset into right-censored `subject_timeline.json` fields.

## Cohort-Specific Examples
```bash
python3 datasets/hirid/1_download.py --format parquet
python3 datasets/hirid/2_preprocess.py --bin-hours 1.0
python3 datasets/hirid/3_tensorize.py
```
