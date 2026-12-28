# MulBio Datasets (`datasets/`)

Cohort-specific acquisition, harmonization, and tensorization pipelines live under `datasets/<cohort>/`, decoupled from the core `src/mulbio/` modeling package.

## Three-Tier Cohort Contract

Each cohort directory separates raw acquisition, inspectable scientific preprocessing, and PyTorch tensor compilation into three resumable stages:

1. **`1_download.py`** -> `datasets/<cohort>/1_raw/`
   Mirrors untouched upstream archives into `1_raw/` via anonymous public S3/HTTPS or credentials kept outside the repository (`~/.netrc` or `~/.config/mulbio/secrets.env` with `0600` permissions), validating file framing and checksums.
2. **`2_preprocess.py`** -> `datasets/<cohort>/2_preprocessed/<subject_id>/`
   Harmonizes raw files into inspectable clinical/scientific formats (canonical RAS+ 3D `.nii.gz`, `.parquet`, cleaned clinical notes, or `static_variants.npz`) and writes `subject_timeline.json` anchored to `t0_iso` (`YYYY-MM-DD_d+NNNNN_<desc>`).
3. **`3_tensorize.py`** -> `datasets/<cohort>/3_tensor/<subject_id>/`
   Compiles `2_preprocessed/` artifacts into `weights_only=True` PyTorch `.pt` dictionaries consumed by `trainer.py`.

## Why Certain Cohorts Omit `1_download.py`

A cohort directory omits `1_download.py` when its upstream repository gates downloads behind interactive browser workflows—such as web-cart query builders, institutional Data Use Agreement (DUA) session portals, or single-use signed bundle URLs—that do not expose a stable REST, S3, or HTTP mirror tree for unattended CLI pulls.

* **ADNI (`datasets/adni/` — `1_download.py` omitted):** Hosted on the [USC LONI Image & Data Archive (IDA)](https://ida.loni.usc.edu/) (application and DUA details at [ADNI Data Access](https://adni.loni.usc.edu/data-samples/adni-data/)). LONI IDA requires interactive login, cohort/collection selection in the web search builder, and ephemeral packaged ZIP downloads rather than static per-file HTTPS/S3 URLs. Download your selected MRI/WGS/tabular archives from LONI IDA into `datasets/adni/1_raw/`, then run `2_preprocess.py` and `3_tensorize.py`.
* **ABIDE (`datasets/abide/` — `1_download.py` included for ABIDE I S3; manual option for LONI/NITRC):** While accessing ABIDE I & II through [USC LONI IDA](https://ida.loni.usc.edu/) or [NITRC-IR](https://fcon_1000.projects.nitrc.org/indi/abide/databases.html) requires an interactive account login, the International Neuroimaging Data-sharing Initiative (INDI) and [ABIDE Preprocessed Connectomes Project](http://preprocessed-connectomes-project.org/abide/download.html) mirror **ABIDE I** openly on AWS S3 (`s3://fcp-indi`, no login required). `datasets/abide/1_download.py` pulls directly from `s3://fcp-indi`, and `2_preprocess.py` also accepts manually placed ABIDE I or [ABIDE II](https://fcon_1000.projects.nitrc.org/indi/abide/abide_II.html) archives inside `datasets/abide/1_raw/`.

### Cohort Acquisition Matrix

| Cohort (`datasets/<cohort>/`) | Modalities | `1_download.py` | Upstream Portal & Access Method |
| :--- | :--- | :--- | :--- |
| **`adni`** | `im/brain/`, `gen/`, `ehr_tab/` | **Omitted** *(manual portal)* | [ADNI Overview](https://adni.loni.usc.edu/data-samples/adni-data/) / [USC LONI IDA](https://ida.loni.usc.edu/) — requires approved DUA and interactive web-cart export into `datasets/adni/1_raw/`. |
| **`abide`** | `im/brain/` | **Included** | Anonymous S3 pull from `s3://fcp-indi` ([ABIDE Preprocessed](http://preprocessed-connectomes-project.org/abide/download.html) & Raw BIDS). Alternative raw/ABIDE II browser portals: [INDI / NITRC Database Access](https://fcon_1000.projects.nitrc.org/indi/abide/databases.html) and [USC LONI IDA](https://ida.loni.usc.edu/). |
| **`oasis`** | `im/brain/` | **Included** | Open-access OASIS-1 & OASIS-2 tarballs from [OASIS Brains](https://sites.wustl.edu/oasisbrains/), plus credentialed OASIS-3 XNAT REST pulls from [NITRC-IR](https://www.nitrc.org/ir/). |
| **`1000_genomes`** | `gen/` | **Included** | Anonymous S3/HTTPS pull from `s3://1000genomes` ([AWS Open Data Registry](https://registry.opendata.aws/1000-genomes/), [IGSR Portal](https://www.internationalgenome.org/)). |
| **`mimic_iv`** | `ehr_tab/`, `ehr_txt/` | **Included** | Credentialed HTTPS mirror via `~/.netrc` from [PhysioNet MIMIC-IV](https://physionet.org/content/mimiciv/) and [MIMIC-IV-Note](https://physionet.org/content/mimic-iv-note/) (requires CITI training + PhysioNet DUA). |
| **`eicu`** | `ehr_tab/` | **Included** | Credentialed HTTPS mirror from [PhysioNet eICU-CRD](https://physionet.org/content/eicu-crd/) (or open-access `--demo` from [eICU-CRD Demo](https://physionet.org/content/eicu-crd-demo/)). |

## Anatomical Subfolders Under `im/<body_part>/`

Medical imaging across Tiers 2 and 3 is organized by anatomical region under `<subject_id>/im/<body_part>/` so multi-organ cohorts separate distinct spatial grids and avoid pairing cross-organ scans as same-visit JEPA views:

```text
datasets/<cohort>/
├── 1_download.py               # Present when upstream supports programmatic CLI mirroring
├── 2_preprocess.py
├── 3_tensorize.py
├── 1_raw/
├── 2_preprocessed/
│   └── <subject_id>/
│       ├── subject_timeline.json
│       ├── im/
│       │   └── brain/          # Canonical regions: brain, head_neck, chest, cardiac,
│       │       └── *.nii.gz    # abdomen, pelvis, spine, msk, breast, retina, whole_body
│       ├── ehr_tab/
│       ├── ehr_txt/
│       └── gen/
└── 3_tensor/
    └── <subject_id>/
        └── im/
            └── brain/
                └── *.pt
```

Training configs can select all imaging regions (`"modalities": ["im"]`) or a specific anatomy (`"body_part": "brain"`, `"modalities": ["im/brain"]`).
