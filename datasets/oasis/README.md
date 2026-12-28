# OASIS Neuroimaging (`datasets/oasis/`)

Three-stage pipeline for OASIS-1 (cross-sectional), OASIS-2 (longitudinal), and OASIS-3 (NITRC-IR / XNAT) brain MRI scans targeting `im/brain/`.

## Pipeline Usage

```bash
# 1. Download open-access OASIS-1 Disc 1 (no login) or credentialed OASIS-3 sessions
python3 datasets/oasis/1_download.py --oasis1-disc 1

# 2. Harmonize Analyze/NIfTI volumes to canonical RAS+ 3D NIfTI-1 in 2_preprocessed/<sid>/im/brain/
python3 datasets/oasis/2_preprocess.py --body-part brain

# 3. Compile Tier-2 RAS+ NIfTIs into 128^3 foreground-normalized .pt shards in 3_tensor/<sid>/im/brain/
python3 datasets/oasis/3_tensorize.py --body-part brain --grid-size 128

# 4. Train Stage-1 brain ImagingJEPA
python3 trainer.py configs/oasis_im.json
```
