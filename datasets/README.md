# MulBio Datasets (`datasets/`)

Each dataset has its own download, preprocessing, and tensorization scripts under `datasets/<cohort>/`, kept separate from the model code in `src/mulbio/`.

The boundary is simple: these scripts output PyTorch `.pt` files and a `subject_timeline.json` per subject under `3_tensor/`. The training code reads only those files, so new datasets can be added without modifying `src/mulbio/`.

## Table of Contents

1. [The Three-Tier Pipeline](#1-the-three-tier-pipeline)
2. [Directory Layout](#2-directory-layout)
3. [Timelines and File Naming](#3-timelines-and-file-naming)
4. [Tensor Format (Tier 3)](#4-tensor-format-tier-3)
5. [Preventing Data Leakage](#5-preventing-data-leakage)
6. [Supported Datasets](#6-supported-datasets)
7. [Manual Downloads](#7-manual-downloads)
8. [Running and Inspecting Data](#8-running-and-inspecting-data)
9. [Adding a New Dataset](#9-adding-a-new-dataset)

> [!IMPORTANT]
> **Data governance.** MulBio distributes code and model weights only. No real patient data or credentialed datasets are hosted in this repository, bundled into the pip package, or served by the web demo. Request access directly from each data provider.

### Synthetic Data Disclosure

All example inputs and evaluation artifacts committed to this repository (`web/data/`, `web/samples/demo_patient.json`, and fixtures under `tests/`) are synthetic.

1. **Generation method:** Simulated mathematically (random Gaussian factors, geometric 3D phantoms, and linear relationships) with IDs `SYN00000`–`SYN00479`.
2. **Purpose:** Used for CI testing, quick-start demos, and the GitHub Pages site without requiring access to controlled datasets.
3. **Code:** Reproducible via [`scripts/build_pages_assets.py`](../scripts/build_pages_assets.py) and [`tests/conftest.py`](../tests/conftest.py).
4. **No participant data:** No individual-level UK Biobank or other controlled-access clinical/genomic data was used to generate or calibrate any committed files.

## 1. The Three-Tier Pipeline

Every dataset runs through three independent, resumable stages:

```text
1_download.py   ──>  1_raw/            original upstream files
2_preprocess.py ──>  2_preprocessed/   standard scientific formats
3_tensorize.py  ──>  3_tensor/         model-ready PyTorch tensors
```

| Stage | Script | Output Directory | Purpose |
| :--- | :--- | :--- | :--- |
| **1** | `1_download.py` | `1_raw/` | Download upstream files verbatim and verify checksums. Credentials stay outside the repo (`~/.netrc` or `~/.config/mulbio/secrets.env` with `chmod 600`). |
| **2** | `2_preprocess.py` | `2_preprocessed/<subject_id>/` | Convert raw data into standard formats you can open without PyTorch (`.nii.gz`, `.jpg`, `.npz`, `.csv`, `.json`). Sets `t0` and writes `subject_timeline.json`. |
| **3** | `3_tensorize.py` | `3_tensor/<subject_id>/` | Compile into `.pt` dicts loadable with `torch.load(..., weights_only=True)` using fixed shapes and dtypes. |

Each stage skips subjects that already have outputs on disk unless `--overwrite` is passed. Keeping Tier 2 separate lets you inspect images and tables in standard tools (like FSLeyes or pandas) before they are packed into tensors.

## 2. Directory Layout

```text
datasets/<cohort>/
├── 1_download.py                    # Present for every dataset (stub for ADNI — see §7)
├── 2_preprocess.py
├── 3_tensorize.py
│
├── 1_raw/                           # Original downloads
│
├── 2_preprocessed/
│   ├── <subject_id>/
│   │   ├── subject_timeline.json    # Baseline date + metadata — see §3
│   │   ├── im/
│   │   │   └── <body_part>/         # brain, head_neck, chest, cardiac, abdomen, pelvis,
│   │   │       └── *.nii.gz         # spine, msk, breast, retina, whole_body
│   │   ├── ehr_tab/                 # static.npz, visits.npz, or *.csv
│   │   ├── ehr_txt/                 # *.json (cleaned notes + metadata)
│   │   └── gen/
│   │       └── static_variants.npz
│   │
│   ├── ehr_tab_schema.json          # Dataset-level column/unit schema
│   ├── ehr_tab_feature_spec.json    # Dataset-level feature list
│   ├── gen_haplotype_grammar.json   # Dataset-level fitted Set-BPE grammar
│   ├── unique_variants.tsv.gz       # Dataset-level variant dictionary
│   └── ntv3_deltas.pt               # Optional per-variant functional vectors (scripts/annotate_variants.py)
│
└── 3_tensor/
    ├── <subject_id>/
    │   ├── subject_timeline.json    # Copied from Tier 2
    │   ├── im/<body_part>/<stamp>.pt
    │   ├── ehr_tab/static_ehr_tab.pt, <stamp>.pt
    │   ├── ehr_txt/<stamp>.pt
    │   └── gen/static_gen.pt
    │
    ├── manifest.parquet                  # Fast subject/event index
    ├── ehr_tab_scaler.pt                 # Train-only feature scaler
    ├── ehr_tab_train_stats.pt            # Train-only summary statistics
    ├── gen_grammar_compiled.pt           # Runtime Set-BPE merge table
    ├── preprocessing_fit_manifest.json   # Leak guard — see §5
    └── splits_seed<N>.json               # Frozen train/val/test splits — see §5
```

Files at the root of `2_preprocessed/` or `3_tensor/` (outside `<subject_id>/`) store dataset-level state fitted across subjects.

### Anatomical subfolders under `im/<body_part>/`

Imaging is grouped by body part so multi-organ datasets keep different image shapes separate and never pair, say, a chest X-ray with a brain MRI as views of the same scan. Supported regions:

`brain` · `head_neck` · `chest` · `cardiac` · `abdomen` · `pelvis` · `spine` · `msk` · `breast` · `retina` · `whole_body`

Training configs can select all imaging (`"modalities": ["im"]`) or a specific region (`"modalities": ["im/brain"]`).

## 3. Timelines and File Naming

Every longitudinal event needs a timestamp relative to a per-subject baseline date (`t0`).

### `subject_timeline.json`

Written at Tier 2 and copied to Tier 3 (one per subject):

```json
{
  "subject_id": "sub-0042",
  "dataset": "oasis",
  "t0_iso": "2008-03-14",
  "t0_source": "earliest_observed_encounter",
  "date_shift_note": "",
  "modalities_present": ["gen", "im"],
  "static_covariates": {},
  "censoring": {}
}
```

| Field | Description |
| :--- | :--- |
| `t0_iso` | Baseline date for the subject. All `days_from_t0` offsets are measured from here. |
| `t0_source` | How `t0_iso` was determined (distinguishes real dates from static placeholders). |
| `date_shift_note` | Notes dataset-level date shifting (used for de-identified cohorts like MIMIC and eICU). |
| `modalities_present` | Modalities available for this subject. |
| `static_covariates` | Time-invariant attributes (age, sex, site) used by conditioned decoders. |
| `censoring` | Right-censoring fields used by `CensoredSurvivalHead`. |

`upsert_subject_timeline` merges updates rather than overwriting. If a later preprocessing step finds an earlier dated event, it rebases `t0` and renames existing files to match.

### Filename convention

```text
<YYYY-MM-DD[THHMM]>_d+<NNNNN>_<descriptor>.pt
         │              │          └─ series / stay / note identifier
         │              └─ zero-padded days from t0 (keeps alphabetical sort chronological)
         └─ acquisition date (THHMM added when intra-day times exist)
```

Each `.pt` file also stores `days_from_t0` internally so the timing is preserved even if a file is renamed. Time-invariant data (genomics and baseline tabular features) is saved as `static_<modality>.pt` with `"is_static": True` and treated as available at every timepoint.

## 4. Tensor Format (Tier 3)

All Tier-3 `.pt` files are plain dictionaries loadable with `weights_only=True`.

### `im/<body_part>/<stamp>.pt`

| Key | Type | Notes |
| :--- | :--- | :--- |
| `volume` | `float16/32 [1, D, H, W]` | Foreground-normalized and resampled. 2D radiographs use `D=1`. |
| `days_from_t0` | scalar | Days since `t0`. |
| `acq_date_iso` | `str` | Acquisition date. |
| `body_part` | `str` | Region name (falls back to parent folder if omitted). |

### `ehr_tab/*.pt`

| Key | Type | Notes |
| :--- | :--- | :--- |
| `values` | `float [T_bins, F]` | Binned clinical measurements. |
| `obs_mask` | `bool [T_bins, F]` | Distinguishes observed values from missing/imputed entries. |
| `feature_names` | `list[str]` | Column order. |
| `days_from_t0`, `acq_date_iso` | | Same as above. |

### `ehr_txt/*.pt`

| Key | Type | Notes |
| :--- | :--- | :--- |
| `input_ids` | `long [L]` | Pre-tokenized IDs (raw note text is not stored in Tier 3). |
| `attention_mask` | `long [L]` | Attention mask. |
| `days_from_t0`, `acq_date_iso` | | Same as above. |

### `gen/static_gen.pt`

Genomics uses a chromosome-partitioned Set-BPE format separating common variants (tokenized via the fitted grammar) from rare variants (stored by position):

| Key | Type | Notes |
| :--- | :--- | :--- |
| `is_static` | `bool` | Always `True`. |
| `window_bp` | `int` | Genomic window size (default 50 kb). |
| `common_window_ids`, `common_positions`, `common_base_token_ids`, `common_dosages` | | Grammar-tokenized common variants. |
| `rare_window_ids`, `rare_positions`, `rare_dosages` | | Untokenized rare variants. |
| `positions`, `dosages` | `[seq_len]` | Dense fallback view. |

Decoding `common_base_token_ids` requires the dataset's `gen_grammar_compiled.pt` file.

## 5. Preventing Data Leakage

Tabular scalers, summary statistics, and Set-BPE genomic grammars are fitted across subjects. To keep held-out subjects from leaking into those artifacts, `preprocessing_fit_manifest.json` (at the root of `3_tensor/`) lists every subject used during fitting.

`build_stratified_subject_splits` reads that manifest and pins all listed subjects to the `train` split, raising an error if any would otherwise land in `val` or `test`.

```text
preprocessing_fit_manifest.json   ──>  subjects used to fit scalers/grammars
                                        │
                                        ▼
splits_seed<N>.json               ──>  pinned to `train`
```

Splits are deterministic: subjects are hashed by `sha256(f"{seed}:{dataset}:{sid}")` and allocated per stratum by largest remainder. Loading a split file verifies that its dataset, seed, and ratios match the current config.

If you add a new preprocessing step that fits parameters across subjects, register those subject IDs in `preprocessing_fit_manifest.json`.

## 6. Supported Datasets

MulBio trains on two kinds of datasets: single-modality datasets (which provide large sample sizes for individual encoders) and multi-modality datasets (which link different data types from the same patient). Subject counts and download sizes below are approximate and depend on the release version.

### Access Level Key

| Icon | Level | Meaning |
| :---: | :--- | :--- |
| 🟢 | **Level 1** | **Open & automated.** Downloadable openly by anyone automatically — no login, training, or DUA required. |
| 🟡 | **Level 2** | **Gated / credentialed.** Requires free registration, ethics/CITI training, or DUA approval from the custodian. |
| 🟠 | **Level 3** | **High-cost / enclave-restricted.** Requires a substantial access fee and/or institutional cloud workbench rather than direct bulk download (e.g. UK Biobank). |
| 🔴 | **Level 4** | **Closed / proprietary.** Not open-source or publicly available to external researchers (none currently in this repo). |

**Modality legend** — ✅ available · — not present. Italics mark a partial or derived subset.

### Integrated datasets

These datasets have working ETL scripts in this repository.

| Access | Dataset | `gen` | `im` | `ehr_tab` | `ehr_txt` | `1_download.py` | Subjects | Raw size | Upstream access & notes | ETL |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| 🟢 L1 | [**1000 Genomes (30x GRCh38)**](https://www.internationalgenome.org/data-portal/data-collection/30x-grch38) | ✅ | — | — | — | Functional | 3,202 (2,504 unrelated + 698 trio) | 70–90 GB phased chr1–22 `.vcf.gz` | Anonymous S3 from `s3://1000genomes` ([AWS Open Data](https://registry.opendata.aws/1000-genomes/), [IGSR](https://www.internationalgenome.org/) / [EBI FTP](http://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/)). Phased WGS VCFs plus population panels. | [`1000_genomes/`](1000_genomes) |
| 🟢 L1 | [**OpenNeuro (BIDS)**](https://openneuro.org/) | — | ✅ (`im/<body_part>/`) | — | — | Functional | 55,000+ across 1,000+ datasets | 5–100+ GB per collection | Open CC0 anonymous S3 from `s3://openneuro.org` — public BIDS datasets by accession (`dsXXXXXX`). See default 7-study pack in [`openneuro/README.md`](openneuro/README.md). | [`openneuro/`](openneuro) |
| 🟢 L1 | [**IXI Dataset**](https://brain-development.org/ixi-dataset/) | — | ✅ (`im/brain/`) | — | — | Functional | 581 healthy adults across 3 sites | 12–27 GB multi-contrast `.tar` | Open CC BY-SA 3.0 HTTP tarballs (`T1`, `T2`, `PD`, `MRA`, `DTI`) + `IXI.xls` from [Imperial mirror](http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/). | [`ixi/`](ixi) |
| 🟢 L1 | [**HGDP (30x GRCh38)**](https://www.internationalgenome.org/data-portal/data-collection/hgdp) | ✅ | — | — | — | Functional | 929 across 54 populations (7 regions) | ~390 GB full chr1–22,X,Y `.vcf.gz` | Open GRCh38 WGS VCFs + 54-population metadata from [Sanger FTP](ftp://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/) ([IGSR HGDP](https://www.internationalgenome.org/data-portal/data-collection/hgdp)), with gnomAD v3.1.2 GCS/S3 fallback. | [`hgdp/`](hgdp) |
| 🟢 L1 / 🟡 L2 | [**ABIDE-I & ABIDE-II**](https://fcon_1000.projects.nitrc.org/indi/abide/) | — | ✅ (`im/brain/`) | ✅ *phenotypic* | — | Functional *(ABIDE I)* | 2,226 across 20+ sites | 35–60 GB structural T1w | 🟢 Anonymous S3 from `s3://fcp-indi` ([ABIDE Preprocessed](http://preprocessed-connectomes-project.org/abide/download.html)); 🟡 ABIDE II and raw BIDS via [INDI / NITRC](https://fcon_1000.projects.nitrc.org/indi/abide/databases.html) or [LONI IDA](https://ida.loni.usc.edu/), placed manually. | [`abide/`](abide) |
| 🟢 L1 / 🟡 L2 | [**OASIS**](https://sites.wustl.edu/oasisbrains/) | — | ✅ (`im/brain/`) | ✅ *CDR only* | — | Functional | ~2,000+ (1,378 OASIS-3; 663 OASIS-4) | 150–400+ GB structural MRI | 🟢 Open OASIS-1 / OASIS-2 tarballs from [OASIS Brains](https://sites.wustl.edu/oasisbrains/); 🟡 credentialed OASIS-3 / OASIS-4 XNAT REST pulls via DUA from [NITRC-IR](https://www.nitrc.org/ir/). | [`oasis/`](oasis) |
| 🟡 L2 | [**ADNI**](https://adni.loni.usc.edu/data-samples/access-data/) | ✅ | ✅ (`im/brain/`) | ✅ | ✅ | **Stub** *(empty — see §7)* | 2,500–3,000+ longitudinal (ADNI-1/GO/2/3/4) | 250–500+ GB (~295 GB structural MRI) | [ADNI Overview](https://adni.loni.usc.edu/data-samples/adni-data/) via [USC LONI IDA](https://ida.loni.usc.edu/). Approved DUA plus interactive web-cart export into `1_raw/`. | [`adni/`](adni) |
| 🟡 L2 | [**MIMIC-IV v3.1**](https://physionet.org/content/mimiciv/) **+ [CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/) + [Note](https://physionet.org/content/mimic-iv-note/) + [ECG](https://physionet.org/content/mimic-iv-ecg/)** | — | ✅ (`im/chest/`) | ✅ | ✅ | Functional | ~365k patients; 65,379 w/ CXR (377,110 images) | 8–12 GB tables + 550–600 GB CXR-JPG | Credentialed PhysioNet mirror via `~/.netrc` (requires CITI training + DUA). Bounds the 550 GB image pull with `--cxr-max-images`, `--cxr-max-subjects`, `--cxr-partitions`, or `--cxr-metadata-only`. [MIMIC-IV-Echo](https://physionet.org/content/mimic-iv-echo/) not yet wired in. | [`mimic_iv/`](mimic_iv) |
| 🟡 L2 | [**eICU-CRD v2.0**](https://physionet.org/content/eicu-crd/) | — | — | ✅ | — | Functional | ~139k patients, 200k+ ICU stays, 208 hospitals | 2.5–3.5 GB `.csv.gz` | Credentialed PhysioNet CITI + DUA, or 🟢 `--demo` for the open [Demo v2.0.1](https://physionet.org/content/eicu-crd-demo/). | [`eicu/`](eicu) |
| 🟡 L2 | [**HiRID v1.1.1**](https://physionet.org/content/hirid/) | — | — | ✅ | — | Functional | 33,905 ICU admissions (Bern / Inselspital) | 7–14 GB Parquet / CSV `.tar.gz` | Credentialed PhysioNet CITI + DUA (`reference_data.tar.gz` + `raw_stage/` Parquet or CSV archives) via `~/.netrc` or `secrets.env`. | [`hirid/`](hirid) |
| 🟢 L1 / 🟡 L2 | [**CPTAC**](https://proteomics.cancer.gov/programs/cptac) ([TCIA](https://www.cancerimagingarchive.net/)) | ✅ | ✅ (`im/<body_part>/`) | ✅ | ✅ *path reports* | Functional | 1,500+ patients (1,000+ w/ scans) | 50–200 GB+ | Open NCI GDC + TCIA radiology/clinical/somatic MAF/pathology; controlled germline VCFs via dbGaP. | [`cptac/`](cptac) |
| 🟡 L2 | [**RSNA Intracranial Hemorrhage**](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection) | — | ✅ (`im/brain/`) | — | — | Functional | ~25,000+ head CT exams (~18.9k train subj.) | ~180 GB `.zip` (~450 GB unpacked) | Kaggle competition rules acceptance + API token (`~/.kaggle/kaggle.json` or `secrets.env`). Bounds extraction via `--max-dicoms` or `--labels-only`; 6 ICH subtype labels stored in `.json` sidecars / `.pt` payloads. | [`rsna_ich/`](rsna_ich) |

`mimic_iv` currently spans three modalities end-to-end. Chest radiographs remain `.jpg` at Tier 2 (with `.json` sidecars for view position and CheXpert labels) and are stored as `[1, 1, H, W]` tensors at Tier 3.

### Candidate datasets

Planned for future ETL (not yet implemented).

| Access | Dataset | `gen` | `im` | `ehr_tab` | `ehr_txt` | Access details | Subjects | Raw size | Role in MulBio |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- | :--- |
| 🟢 L1 | [**MIMIC-IV Clinical Database Demo**](https://physionet.org/content/mimic-iv-demo/) | — | — | ✅ | — | **Open ODC-By, no login** | 100 patients, 275 admissions | 15–25 MB | Open EHR fixture for CI tests and tutorials |
| 🟢 L1 | [**SGDP**](https://www.internationalgenome.org/data-portal/data-collection/sgdp) | ✅ | — | — | — | Open (IGSR / EBI / Harvard) | 300 across 142 populations | 10–25 GB phased WGS | High-diversity global panel complementing 1000 Genomes & HGDP |
| 🟢 L1 | [**HGSVC**](https://www.internationalgenome.org/data-portal/data-collection/hgsvc3) | ✅ | — | — | — | Open (IGSR / [hgsvc.org](https://www.hgsvc.org/resources)) | 65–70 haplotype-resolved samples | 5–20 GB phased SV/indel VCFs | Haplotype-resolved structural variants overlapping 1000 Genomes |
| 🟢 L1 | [**ClinVar**](https://www.ncbi.nlm.nih.gov/clinvar/) | ✅ *(annotation)* | — | — | — | Open (NCBI FTP) | 2.5M+ variant records | ~200 MB | Pathogenicity labels for rare-variant perturbations |
| 🟢 L1 | [**gnomAD v4**](https://gnomad.broadinstitute.org/downloads) | ✅ *(annotation)* | — | — | — | Open (Broad / GCS / AWS) | 807,162 individuals | 450–600 GB | Population allele frequencies for rare-variant filtering |
| 🟢 L1 | [**NIH ChestX-ray14**](https://nihcc.app.box.com/v/ChestXray-NIHCC) | — | ✅ | — | — | Open (NIH / Box) | 30,805 patients (112k CXRs) | ~42 GB | Open chest radiograph pretraining and linear-probe benchmarks |
| 🟢 L1 | [**Yale-Brain-Mets-Longitudinal**](https://www.cancerimagingarchive.net/collection/yale-brain-mets-longitudinal/) | — | ✅ | ✅ *(demographics)* | — | Open (TCIA NIfTI) | 1,430 patients, 11,892 studies | ~200+ GB | Large-scale longitudinal brain-metastasis MRI series with exact study dates |
| 🟢 L1 | [**MU-Glioma-Post**](https://www.net4brain-cost.eu/database) | — | ✅ | ✅ *(clinical + markers)* | — | Open (TCIA NIfTI) | 203 patients, 596 post-op timepoints | ~15–30 GB | Post-treatment serial glioma MRI with therapy history, IDH/MGMT/EGFR markers, and PFS |
| 🟢 L1 | [**LUMIERE**](https://pmc.ncbi.nlm.nih.gov/articles/PMC9755255/) | — | ✅ | ✅ *(RANO + survival)* | — | Open (Figshare / Bern NIfTI) | 91 GBM patients, 638 timepoints (2,487 scans) | ~10–15 GB | Dense longitudinal glioblastoma trajectories with expert RANO progression ratings and survival |
| 🟢 L1 | [**UPENN-GBM**](https://www.cancerimagingarchive.net/collection/upenn-gbm/) | — | ✅ | ✅ *(survival + markers)* | — | Open (TCIA NIfTI / DICOM) | 630 patients (671 sessions) | ~118 GB NIfTI (~357 GB full) | Multi-parametric glioma MRI (structural, DTI, perfusion), overall survival, IDH/MGMT, and pathology |
| 🟢 L1 | [**UCSF-PDGM**](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/) | — | ✅ | ✅ *(survival + markers)* | — | Open (TCIA NIfTI) | 495 diffuse glioma patients (501 exams) | ~142 GB | WHO 2021 grades 2–4 mpMRI with IDH, MGMT, 1p/19q codeletion, and overall survival in days |
| 🟢 L1 / 🟡 L2 | [**TCGA**](https://portal.gdc.cancer.gov/) ([TCIA](https://www.cancerimagingarchive.net/)) | ✅ | ✅ | ✅ | ✅ *path reports* | Open clinical/imaging; controlled germline (NCI GDC / dbGaP) | 11,000+ patients (incl. 262 GBM + 199 LGG w/ MRI) | 50–200 GB clinical to multi-TB imaging | Oncology genomics ↔ imaging ↔ survival bridge (including TCGA-GBM / TCGA-LGG) |
| 🟡 L2 | [**CheXpert Plus**](https://aimi.stanford.edu/datasets/chexpert-plus) | — | ✅ | — | ✅ *reports* | Academic DUA (Stanford AIMI) | 64,540 patients (223k CXRs) | 11–440 GB | Radiograph ↔ radiology report synthesis probing |
| 🟡 L2 | [**PadChest**](https://bimcv.cipf.es/bimcv-projects/padchest/) | — | ✅ | — | ✅ *reports* | Academic DUA (BIMCV) | 67,000 patients (160k CXRs) | ~1 TB full-res | Multilingual radiograph ↔ report synthesis and cross-site generalization |
| 🟡 L2 | [**ROSMAP / AMP-AD**](https://adknowledgeportal.synapse.org/) | ✅ | ✅ *subset MRI* | ✅ | — | Controlled DUA (Synapse) | 3,500+ enrolled, 1,200+ w/ WGS | 50–150 GB WGS + clinical | Paired WGS, cognitive trajectories, neuropathology outcomes |
| 🟡 L2 | [**MIMIC-IV-ED**](https://physionet.org/content/mimic-iv-ed/) | — | — | ✅ *triage* | — | Credentialed (PhysioNet CITI + DUA) | ~205k patients, 425k ED stays | 500–700 MB `.csv.gz` | ED triage vitals linked to inpatient trajectories |
| 🟡 L2 | [**AmsterdamUMCdb**](https://amsterdammedicaldatascience.nl/amsterdamumcdb/) | — | — | ✅ | — | Credentialed (EASY/DANS + DUA) | 20,109 patients, 23,106 ICU admissions | 7–12 GB `.csv.gz` | European ICU series complementing MIMIC-IV, eICU & HiRID |
| 🟡 L2 | [**Human Connectome Project**](https://www.humanconnectome.org/study/hcp-young-adult) | — *(twin/SNP restricted)* | ✅ | — | — | Open w/ data use terms ([ConnectomeDB](https://balsa.wustl.edu/)) | 1,206 young adults (1,113 w/ 3T/7T) | 40–80 GB structural subset | High-resolution 3T/7T spatial representation learning |
| 🟡 L2 | [**BraTS**](https://www.synapse.org/brats) | — | ✅ | — | — | Open competition / Synapse registration | 1,250–2,000+ patients | 15–35 GB | Neuro-oncology multi-modal MRI linear-probe benchmarks |
| 🟡 L2 | [**BraTS-PEDs**](https://www.cancerimagingarchive.net/collection/brats-peds/) | ✅ *(via CBTN IDs)* | ✅ | — | — | Registration (TCIA + CBTN) | 457 pediatric HGG patients | ~33 GB | Pediatric neuro-oncology mpMRI with linking IDs to CBTN genomic profiles |
| 🟡 L2 | [**Burdenko-GBM-Progression**](https://www.cancerimagingarchive.net/collection/burdenko-gbm-progression/) | — | ✅ | ✅ *(molecular + survival)* | — | Registration (TCIA NBIA DICOM) | 180 GBM patients, 645 studies | ~131 GB | Longitudinal GBM MRI/CT with radiation dose plans, IDH/MGMT status, and death dates |
| 🟡 L2 | [**RSNA Intracranial Hemorrhage**](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection) | — | ✅ | — | — | Competition terms (Kaggle) | 25,000+ head CT exams | ~180 GB | Acute head CT linear-probe benchmarks |
| 🟠 L3 | [**UK Biobank**](https://www.ukbiobank.ac.uk/) | ✅ | ✅ | ✅ | ✅ | Institutional fee + RAP cloud workbench | 500k participants (100k imaging) | Petabyte-scale; 5–50+ GB per extract | Population-scale paired WGS + MRI + EHR trajectory modelling |
| 🟠 L3 | [**All of Us**](https://www.researchallofus.org/) | ✅ | — | ✅ | — | Institutional DUA + Researcher Workbench enclave | 400k+ participants (245k+ WGS) | Cloud enclave; 5–50+ GB per extract | Diverse US population-scale paired WGS + longitudinal EHR modelling |

> [!NOTE]
> **BraTS overlap:** If you pool **BraTS** with **UPENN-GBM**, **UCSF-PDGM**, or **TCGA-GBM/LGG**, deduplicate subjects before splitting — BraTS is compiled largely from those TCIA collections (UCSF-PDGM includes a BraTS-ID mapping table for this).

## 7. Manual Downloads

Some providers gate downloads behind interactive web portals (search builders, cart exports, or single-use signed URLs) that cannot be automated in `1_download.py`.

**ADNI** is the only fully manual dataset here. `datasets/adni/1_download.py` is an empty stub. To acquire ADNI:

1. Sign in to [LONI IDA](https://ida.loni.usc.edu/) with an approved ADNI DUA.
2. Export your MRI / WGS / tabular ZIP collections from the web search builder.
3. Extract them into `datasets/adni/1_raw/`.
4. Run `2_preprocess.py` and `3_tensorize.py` as normal.

**ABIDE** is partially manual: ABIDE I downloads automatically from S3, while ABIDE II and raw BIDS files require a NITRC or LONI login and must be placed into `datasets/abide/1_raw/` manually.

## 8. Running and Inspecting Data

Run any dataset pipeline from the repository root:

```bash
python3 datasets/oasis/1_download.py
python3 datasets/oasis/2_preprocess.py
python3 datasets/oasis/3_tensorize.py

# equivalently
python3 -m datasets.oasis.3_tensorize --help
```

Common flags (check `--help` on each script for exact support):

| Flag | Scope | Effect |
| :--- | :--- | :--- |
| `--min-free-gb` | Nearly universal | Abort before filling the disk. |
| `--overwrite` | Nearly universal | Recompute subjects whose outputs already exist. |
| `--max-subjects` | Nearly universal | Cap the subject count for a smoke run. |
| `--dry-run` | Most stages | Report what would be written without writing. |
| `--subjects` | Most stages | Restrict to named subject IDs. |
| `--dtype` | Tensorize stages | Storage dtype (`float16`, `bfloat16`, `float32`). |
| `--seed` | Sampling stages | Seeds subject sampling; keep consistent with your training config. |
| `--target-shape` | ADNI / IXI tensorize | Imaging resample grid (`D H W`). |
| `--grammar-from` | HGDP tensorize | Reuse another dataset's fitted `gen_haplotype_grammar.json` (e.g. `1000_genomes`). |
| `--demo` | eICU download | Pull the open-access demo instead of the credentialed full release. |

Start with `--max-subjects 20 --dry-run` on a new dataset.

### Inspecting outputs with `mulbio-view`

Installing `mulbio` (`pip install -e .`) provides the `mulbio-view` terminal viewer for checking Tier 1–3 files directly over SSH (no X11 required). It auto-detects imaging vs. genomics targets, or accepts an explicit `im` / `gen` subcommand:

```bash
# Medical imaging: NIfTI, DICOM folder, 2D CXR, or Tier-3 .pt (add --rg for R/G overlay, --gui for Matplotlib)
mulbio-view datasets/oasis/3_tensor/OAS30001/im/brain/*.pt
mulbio-view baseline.nii.gz followup.nii.gz --rg

# Genomics: raw .vcf.gz, Tier-2 static_variants.npz, or Tier-3 subject folder
mulbio-view datasets/1000_genomes/3_tensor/HG00096
mulbio-view datasets/hgdp/1_raw/hgdp_wgs.20190516.full.chr19.vcf.gz --region chr19:44850000-44950000

# Multimodal subject directory (contains both im/ and gen/)
mulbio-view im  datasets/adni/3_tensor/002_S_0413
mulbio-view gen datasets/adni/3_tensor/002_S_0413
```

Pass `--summary` for non-interactive stdout metadata, or `mulbio-view im --help` / `mulbio-view gen --help` for full keybindings and flags.

## 9. Adding a New Dataset

1. Create `datasets/<cohort>/` with `1_download.py`, `2_preprocess.py`, `3_tensorize.py`, and an empty `__init__.py`.
2. Write Tier-2 files in the standard formats (§2) and call `upsert_subject_timeline` for each subject and modality.
3. Write Tier-3 `.pt` files matching the schema in §4 (no changes to `src/mulbio/` are needed).
4. If any step fits parameters across subjects, call `write_fit_manifest` with the contributing subject IDs (§5).
5. Use the `<YYYY-MM-DD[THHMM]>_d+<NNNNN>_<descriptor>` filename format so chronological sorting works.

Shared helpers live in `src/mulbio/data/`: `utils.py` (tiers, timelines, fit manifests), `tensorize.py`, `genomics_utils.py`, `ehr_tab_utils.py`, `splits.py`, and `preprocessed.py`.