# CPTAC Dataset Pipeline (`datasets/cptac/`)

CPTAC (`CPTAC-3` and `CPTAC-2`) spans two NCI portals — the **NCI Genomic Data Commons (GDC)** and **The Cancer Imaging Archive (TCIA)** — whose records join 1-to-1 on the CPTAC case `submitter_id` (`C3L-XXXXX`, `C3N-XXXXX`, `01BR001`). This makes it an **open-by-default four-modality bridge cohort** (`im`, `gen`, `ehr_tab`, `ehr_txt`) with right-censored oncology survival labels:

- **🟢 Level 1 (Open, no login required):** GDC clinical demographics, baseline staging, treatments, longitudinal follow-up visits, survival times, Masked Somatic Mutation `.maf.gz` variant calls, Pathology Report PDFs/supplements, and TCIA 3D radiology (`MR` / `CT`) DICOM series.
- **🟡 Level 2 (Controlled, optional):** Controlled germline and raw somatic `.vcf.gz` files from GDC when dbGaP access (`phs001287` / `phs000892`) and a `GDC_TOKEN` are available.

---

## 1. How the CPTAC Pipeline Works

### Stage 1: Raw Acquisition (`datasets/cptac/1_download.py`)
Stdlib-only downloader (imports nothing from `src/mulbio` so it can run standalone on any VM or transfer node):
- **NCI GDC REST API (`https://api.gdc.cancer.gov`):** Fetches open-access clinical, survival, and longitudinal follow-up JSON (`/cases`), open-access Masked Somatic Mutation `.maf.gz` tables, and open-access Pathology Report PDFs and clinical supplements (`/files` + `/data`), verifying GDC MD5 checksums on every file.
- **TCIA NBIA v4 REST API (`https://services.cancerimagingarchive.net/nbia-api/services/v4`):** Pulls 3D `MR` and `CT` DICOM series `.zip` archives across `CPTAC-GBM`, `CPTAC-CCRCC`, `CPTAC-LUAD`, `CPTAC-LSCC`, `CPTAC-PDA`, `CPTAC-UCEC`, and `CPTAC-HNSCC` (plus optional `CPTAC-BRCA`, `CPTAC-SAR`, `CPTAC-CM`, `CPTAC-AML`), joined 1-to-1 to GDC cases.
- **Controlled VCFs (optional):** Passing `--include-controlled` alongside `GDC_TOKEN` in `~/.config/mulbio/secrets.env` (`chmod 600`) or `--gdc-token-file` additionally pulls controlled germline and somatic `.vcf.gz` archives.

### Stage 2: Multimodal Harmonization (`datasets/cptac/2_preprocess.py`)
Harmonizes all four modalities into `datasets/cptac/2_preprocessed/<subject_id>/`:
- **`im/<body_part>/*.nii.gz`:** Maps each TCIA collection and DICOM `BodyPartExamined` tag onto `CANONICAL_BODY_PARTS` and converts DICOM series `.zip` archives into canonical `RAS+` 3D NIfTI-1 volumes (using `dcm2niix` if on `PATH`, or a built-in `pydicom` slice-normal `LPS` $\to$ `RAS+` assembler).
- **`gen/static_variants.npz`:** Runs `run_genomics_preprocess()` on any controlled `.vcf[.gz]` archives and streams open-access GDC somatic `.maf[.gz]` files into GRCh38 `(chrom_id, pos, allele_hash, dosage)` arrays using `hash_variant_id()` (merging cleanly with `unique_variants.tsv.gz`), so `gen` works both with and without dbGaP controlled VCF access.
- **`ehr_tab/visits.npz` & `subject_timeline.json`:** Compiles an 18-feature oncology trajectory (`ehr_tab_features.json`) across baseline diagnosis (`day = 0`) and longitudinal GDC `follow_ups` visits (`days_to_follow_up`), and writes `deceased`, `death_days_from_t0`, and `censor_days_from_t0` for `mulbio.data.survival.build_survival_labels()`.
- **`ehr_txt/*.json`:** Extracts embedded text from GDC pathology report PDFs (via `pypdf`, skipping scanned image-only PDFs with fewer than 20 characters of text) and `.txt`/`.json` clinical supplements.

### Stage 3: Tensor Compilation (`datasets/cptac/3_tensorize.py`)
Thin wrapper around `mulbio.data.tensorize.run_tensorize_cli` that compiles all four Tier-2 modalities into `datasets/cptac/3_tensor/<subject_id>/`, fits leakage-free train-split scalers/grammars, and builds `manifest.parquet`.

---

## 2. TCIA Collection to Anatomy (`im/<body_part>/`) Routing

`2_preprocess.py` routes each TCIA collection (falling back to DICOM `BodyPartExamined` and GDC `primary_site`) into MulBio's canonical anatomical folders so distinct organ geometries stay separated:

| TCIA Collection | Disease Site | MulBio `im/<body_part>/` |
| :--- | :--- | :--- |
| `CPTAC-GBM` | Glioblastoma | `im/brain/` |
| `CPTAC-HNSCC` | Head and neck squamous cell carcinoma | `im/head_neck/` |
| `CPTAC-LUAD`, `CPTAC-LSCC` | Lung adenocarcinoma & squamous cell carcinoma | `im/chest/` |
| `CPTAC-CCRCC`, `CPTAC-PDA`, `CPTAC-COAD` | Clear cell renal, pancreatic, colon | `im/abdomen/` |
| `CPTAC-UCEC`, `CPTAC-OV` | Uterine corpus endometrial, ovarian | `im/pelvis/` |
| `CPTAC-BRCA` | Breast invasive carcinoma | `im/breast/` |
| `CPTAC-SAR` | Sarcoma | `im/msk/` |
| `CPTAC-CM`, `CPTAC-AML` | Cutaneous melanoma, acute myeloid leukemia | `im/whole_body/` |

> [!NOTE]
> **BraTS subject overlap:** Some `CPTAC-GBM` subjects are included in multi-institutional **BraTS** releases. Deduplicate subject IDs before pooling `cptac` and `brats` in the same train/test split.

---

## 3. Dependencies & Quick-Start Commands

`1_download.py` requires only Python's standard library. For `2_preprocess.py` and `3_tensorize.py`, install the optional imaging, text, and PDF dependencies in your virtual environment:

```bash
pip install -e ".[imaging,text]" pypdf
```

*(If [`dcm2niix`](https://github.com/rordenlab/dcm2niix) is available on `PATH`, Stage 2 prefers it automatically for DICOM conversion; otherwise `pydicom` handles 3D volume assembly directly.)*

### Bounded Smoke Test (20 Subjects, GBM + Renal)

```bash
# 1. Preview the GDC + TCIA download plan without writing raw files
python3 datasets/cptac/1_download.py \
  --tcia-collections CPTAC-GBM CPTAC-CCRCC \
  --max-subjects 20 \
  --dry-run

# 2. Pull open-access clinical, somatic MAF, pathology reports, and 3D MR/CT scans for 20 overlapping subjects
python3 datasets/cptac/1_download.py \
  --tcia-collections CPTAC-GBM CPTAC-CCRCC \
  --max-subjects 20 \
  --require-gdc-overlap

# 3. Preprocess and tensorize all 4 modalities
python3 datasets/cptac/2_preprocess.py
python3 datasets/cptac/3_tensorize.py
```

### Full Open-Access Run

```bash
python3 datasets/cptac/1_download.py
python3 datasets/cptac/2_preprocess.py
python3 datasets/cptac/3_tensorize.py --grammar-from 1000_genomes
```

*(Passing `--grammar-from 1000_genomes` is optional; when `1000_genomes` has already been preprocessed, it aligns CPTAC variant token IDs onto the same Set-BPE haplotype vocabulary.)*

### Adding Controlled-Access GDC VCFs (Level 2)

If you have dbGaP authorization for CPTAC on the NCI GDC Data Portal, save your GDC token outside the repository with `0600` permissions (or set `GDC_TOKEN=...` in `~/.config/mulbio/secrets.env`):

```bash
mkdir -p ~/.config/mulbio
cp ~/Downloads/gdc-user-token.*.txt ~/.config/mulbio/gdc_token.txt
chmod 600 ~/.config/mulbio/gdc_token.txt

python3 datasets/cptac/1_download.py \
  --include-controlled \
  --gdc-token-file ~/.config/mulbio/gdc_token.txt

python3 datasets/cptac/2_preprocess.py --overwrite
python3 datasets/cptac/3_tensorize.py --overwrite
```

---

## 4. Tabular Features (`ehr_tab/`) & Survival Schema

`ehr_tab/visits.npz` encodes 18 longitudinal clinical features (`ehr_tab_features.json`) across baseline (`day = 0`) and follow-up encounters:

- **Demographics & exposures:** `age_years` (incremented by `days_to_follow_up / 365.25` at follow-ups), `sex_male`, `bmi_kg_m2`, `pack_years_smoked`
- **Baseline tumor staging & therapy:** `ajcc_stage_num`, `tumor_grade_num`, `residual_tumor_num`, `treatment_radiation`, `treatment_pharmaceutical`
- **Longitudinal performance & response:** `ecog_performance_status`, `karnofsky_performance_status`, `progression_or_recurrence`, `disease_response_complete`
- **Primary organ indicators:** `organ_brain`, `organ_lung`, `organ_kidney`, `organ_pancreas`, `organ_uterus_ovary`, `organ_head_neck`, `organ_breast`, `organ_colon`

`subject_timeline.json` records `deceased`, `death_days_from_t0`, and `censor_days_from_t0` under `censoring`, matching `SCHEMA_MIMIC` in `mulbio.data.survival`.

---

## 5. Inspecting Outputs with `mulbio-view`

Because CPTAC subjects frequently carry both `im/` and `gen/` subdirectories, pass `im` or `gen` explicitly when pointing `mulbio-view` at a subject folder:

```bash
mulbio-view im  datasets/cptac/3_tensor/C3L_00016
mulbio-view gen datasets/cptac/3_tensor/C3L_00016
```