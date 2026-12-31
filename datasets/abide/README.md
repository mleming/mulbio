# ABIDE I (`datasets/abide/`)

Open-access multi-site autism neuroimaging cohort (`im/brain`) mirrored anonymously from the FCP/INDI public S3 bucket (`s3://fcp-indi`, `us-east-1`, no login required).

## Volume Variants (`--variant`)
`1_download.py` supports multiple S3 products, defaulting to `freesurfer_brain` (FreeSurfer 5.1 skull-stripped 3D T1w `brain.mgz`). Other options include `freesurfer_t1` (`T1.mgz`), `anat_preproc`, `func_mean`, and `func_preproc` (with `--pipeline cpac` and `--strategy nofilt_noglobal` for functional variants).

## Quirks & Considerations
* **ABIDE I vs. ABIDE II:** Only ABIDE I preprocessed outputs live on open S3. Raw ABIDE II and LONI IDA archives require interactive web login and manual staging into `1_raw/`.
* **4D rs-fMRI temporal collapse:** If 4D functional volumes (`.nii.gz`) are present in `1_raw/`, `2_preprocess.py` collapses them along the time axis via temporal mean into a 3D volume before RAS+ canonicalization.
* **FreeSurfer `.mgz` input:** `2_preprocess.py` reads `.mgz` directly alongside `.nii`/`.nii.gz` and converts everything to standard 3D RAS+ NIfTI-1.
* **Multi-site ID layouts & covariates:** `infer_subject_and_series()` normalizes subject IDs across FCP-INDI (`FILE_ID`, e.g. `Pitt_0050003`), FreeSurfer, BIDS, and LONI directory layouts, joining `Phenotypic_V1_0b_preprocessed1.csv` to populate `asd_label`, `dx_group`, `age_years`, `sex`, `site_id`, and `fiq` in `subject_timeline.json`. Because ABIDE spans ~17 acquisition sites, `site_id` is important for site-invariance probes.
* **Cross-sectional only:** ABIDE I has no longitudinal follow-up dates; all scans sit at `d+00000`.

## Cohort-Specific Examples
```bash
# Download 2 sites (skull-stripped FreeSurfer T1w) and preprocess
python3 datasets/abide/1_download.py --sites PITT NYU --max-subjects 20
python3 datasets/abide/2_preprocess.py --body-part brain
python3 datasets/abide/3_tensorize.py --body-part brain
```
