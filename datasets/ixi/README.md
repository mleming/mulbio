# IXI Brain Development Dataset (`datasets/ixi/`)

Open-access healthy adult multi-contrast brain MRI cohort (`im/brain`, CC BY-SA 3.0, no login or DUA required) hosted by Imperial College London (`biomedic.doc.ic.ac.uk`).

## Default Sequences & Optional DTI
`1_download.py` fetches `IXI-T1.tar`, `IXI-T2.tar`, `IXI-PD.tar`, `IXI-MRA.tar`, and `IXI.xls` by default. `IXI-DTI.tar` (~11 GB) is excluded unless you pass `--include-dti` to both `1_download.py` and `2_preprocess.py`.

## Quirks & Considerations
* **Multi-contrast positive views without longitudinal visits:** Every subject is cross-sectional (single study date, anchored to `STUDY_DATE` from `IXI.xls` or `2005-06-01` when missing), but carries up to 4 co-occurring structural contrasts (`T1`, `T2`, `PD`, `MRA`) on the same day — giving Stage 1 `VisitViewDataset` natural cross-contrast positive pairs.
* **Scanner site encoded in filenames:** IXI encodes hospital/scanner hardware directly in each NIfTI filename: `Guys` (Guy's Hospital, Philips 1.5T), `HH` (Hammersmith Hospital, Philips 3.0T), and `IOP` (Institute of Psychiatry, GE 1.5T). `2_preprocess.py` extracts `site_id` and field strength into `subject_timeline.json` for site-invariance evaluation.
* **Zero-dependency legacy `.xls` parsing:** `IXI.xls` is an older BIFF8 binary Excel workbook. `2_preprocess.py` uses `xlrd` if installed, otherwise falls back to a built-in pure-Python OLE2/BIFF8 reader so `age_years`, `sex`, `height_cm`, `weight_kg`, and `STUDY_DATE` always parse without extra packages.
* **Direct `.tar` streaming:** `2_preprocess.py` reads `.nii.gz` members straight out of `IXI-*.tar` without unpacking duplicate raw bytes to disk.

## Cohort-Specific Examples
```bash
# Download T1 + T2 only (skip PD/MRA) and preprocess
python3 datasets/ixi/1_download.py --modalities T1 T2
python3 datasets/ixi/2_preprocess.py --max-subjects 50
python3 datasets/ixi/3_tensorize.py --body-part brain --grid-size 128
```
