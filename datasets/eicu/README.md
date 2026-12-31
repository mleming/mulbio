# eICU Collaborative Research Database (`datasets/eicu/`)

Multi-center ICU tabular cohort (`ehr_tab` only) from PhysioNet: full **eICU-CRD v2.0** (credentialed) or open-access **eICU-CRD Demo v2.0.1** (`--demo`, no credentials required).

## Credentials
Configure `machine physionet.org` in `~/.netrc` (`chmod 600`) or pass `--user` to `1_download.py`. For smoke testing without PhysioNet approval, pass `--demo`.

## Quirks & Considerations
* **No calendar dates — relative minute offsets only:** eICU stores all timestamps as integer minutes relative to ICU admission (`offset = 0`), with pre-admission hospital events having **negative** offsets (`hospitaladmitoffset < 0`). `2_preprocess.py` filters out corrupt outliers outside `[min(hospitaladmitoffset, 0) - 1440, max(hospitaldischargeoffset, unitdischargeoffset, 60) + 1440]` minutes.
* **Multi-stay stitching on `uniquepid`:** A single patient (`uniquepid`) can have multiple `patientunitstayid` rows across hospitalizations. `2_preprocess.py` stitches stays per `uniquepid` into non-overlapping timelines rather than treating each ICU stay as an independent subject.
* **6-hour default binning & `vitalPeriodic` size:** `2_preprocess.py` aggregates events into `--bin-hours 6.0` windows via 64 binary hash-spill buckets to bound RAM. `vitalPeriodic.csv.gz` contains 5-minute vitals (hundreds of millions of rows); pass `--skip-periodic-vitals` if you only need labs, aperiodic vitals, and diagnoses.
* **Mortality labels:** Extracts both `icu_mortality` (`unitdischargestatus == "Expired"`) and `hospital_mortality` (`hospitaldischargestatus == "Expired"`) alongside discharge offsets for survival evaluation.
* **Tier-2 format:** Writes un-normalized physiological arrays (`ehr_tab/static.npz` and `ehr_tab/visits.npz` plus cohort-wide `ehr_tab_schema.json`) rather than per-encounter event CSVs.

## Cohort-Specific Examples
```bash
# Open-access demo smoke test (no PhysioNet login)
python3 datasets/eicu/1_download.py --demo
python3 datasets/eicu/2_preprocess.py --bin-hours 6.0
python3 datasets/eicu/3_tensorize.py
```
