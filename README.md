# MulBio: Multimodal Biomedical World-Model & Cross-Modal Synthesis Framework

Note that this project is currently in early development.

**MulBio** (`pip install mulbio`) is a PyTorch library and clinical world-model framework comprising **four modality-specific Joint-Embedding Predictive Architectures (JEPAs)**—for **Whole-Genome Sequencing (`gen`)**, **Medical/Neuroimaging (`im`)**, **Unstructured Clinical Notes (`ehr_txt`)**, and **Structured Longitudinal EHR (`ehr_tab`)**—that project onto a **common patient latent space** $Z$. By unifying heterogeneous, time-stamped patient records on a shared manifold, MulBio targets two primary downstream outcomes:

1. **Cross-Modal Synthetic Data Generation:** Translating representations in the shared latent space $Z$ into target biological or clinical modalities to synthesize realistic, patient-conditioned cross-modal data (e.g., generating synthetic imaging or clinical trajectories conditioned on genomic, narrative, and structured EHR embeddings).

2. **Longitudinal Outcome & Counterfactual Modeling:** Performing direct latent-space perturbations, interventions, and continuous-time rollouts ($\Delta z$ over elapsed $\Delta t$) within a JEPA world-model framework—paired with Mahalanobis out-of-distribution reality checking and right-censored survival readouts—to forecast disease progression and treatment trajectories.

MulBio uses multiple open-source biomedical datasets. These are not themselves open to the public, but this repo contains preprocessing scripts (`datasets/<dataset>/`) for each if you have copies of the datasets on your own computing environments or wish to apply for access directly from their custodians.

## Architecture Overview

```mermaid
flowchart LR
    subgraph Modality_JEPAs ["1. Four Modality-Specific Self-Supervised JEPAs"]
        direction TB
        G_IN["Genomics (gen)<br/>WGS / Variant Windows & Sets"] --> G_ENC["Genomic JEPA<br/>(Variant Set Trunk + EMA Target)"]
        I_IN["Medical Imaging (im)<br/>3D Brain MRI / Radiology Patches"] --> I_ENC["Imaging JEPA<br/>(3D/2D-ViT Trunk + EMA Target)"]
        T_IN["EHR Clinical Text (ehr_txt)<br/>Discharge, Radiology & Clinical Notes"] --> T_ENC["EHR Text JEPA<br/>(Narrative Trunk + EMA Target)"]
        E_IN["EHR Tabular (ehr_tab)<br/>Labs, Vitals, Medications & ICD"] --> E_ENC["EHR Tabular JEPA<br/>(Temporal Event Trunk + EMA Target)"]
    end

    subgraph Shared_Manifold ["2. Time-Anchored Patient Latent Space (Z)"]
        direction TB
        G_ENC -- "Proj_G(z_g)" --> Z(("Shared Latent<br/>Manifold Z(t)<br/>(R^d)"))
        I_ENC -- "Proj_I(z_i, Δt)" --> Z
        T_ENC -- "Proj_T(z_txt, Δt)" --> Z
        E_ENC -- "Proj_E(z_tab, Δt)" --> Z
    end

    subgraph Outcomes ["3. Primary Downstream Outcomes"]
        direction TB
        Z -- "Cross-Modal Latent Translation" --> SYNTH["Synthetic Data Generation<br/>(Decode Z -> Target Modality)"]
        Z -- "Direct JEPA Latent Modification (z + Δz)" --> LONG["Longitudinal Outcome Modeling<br/>(Trajectory Rollout, Survival & Reality Check)"]
    end
```

### Key Design Principles

1. **Four Modality-Specific JEPA Trunks:** Separating structured clinical event streams (`ehr_tab`) from unstructured clinical narratives (`ehr_txt`) alongside `im` and `gen` allows each unimodal encoder to pretrain on its largest native corpus via masked latent prediction against a stop-gradient exponential moving average (EMA) target encoder plus a VICReg variance floor.

2. **Graceful Missing-Modality Projection into $Z$:** Lightweight projection adapters align `GenomicJEPA`, `ImagingJEPA`, `EHRTextJEPA`, and `EHRTabularJEPA` onto the shared manifold $Z$. At inference time, patients with any subset of 1 to 4 modalities map directly into $Z$.

3. **Synthetic Data Generation via Cross-Modal Translation:** Conditioned decoders and cross-modal translators map embeddings from $Z$ into unobserved or target modalities, enabling privacy-aware synthetic cohort generation and missing-modality imputation grounded in real patient geometry.

4. **Longitudinal Outcome Modeling via Direct JEPA Latent Perturbations:** Rather than autoregressively simulating noisy raw tokens or pixels at every future step, MulBio applies continuous-time temporal dynamics and counterfactual modifications directly to $z \in Z$ ($z_{t+\Delta t} = f_{\text{JEPA}}(z_t, \Delta t, a_t)$), pairing latent rollouts with Mahalanobis manifold-drift checks and discrete-time right-censored survival heads $h(t_k \mid z)$.

## Longitudinal Data Pipeline & Storage Schema (`datasets/`)

All dataset ETL scripts follow a reproducible three-tier layout under `datasets/<dataset>/{1_raw,2_preprocessed,3_tensor}` (documented in full in [`datasets/README.md`](datasets/README.md)):

- **`1_raw/`** stores untouched upstream downloads (unsplit `.zip` archives, multi-sample `.vcf.gz`, bulk `.csv.gz`, BIDS directories).
- **`2_preprocessed/{subj_id}/{im/<body_part>,ehr_txt,ehr_tab,gen}/`** and **`3_tensor/{subj_id}/{im/<body_part>,ehr_txt,ehr_tab,gen}/`** partition each patient's records into standardized modality directories with **human-readable, chronologically sorted filenames** anchored to each subject's baseline $t_0$ (`subject_timeline.json`):
  - **Episodic encounters (`im/brain/`, `im/chest/`, `ehr_txt/`):** `YYYY-MM-DD[THHMM]_d+NNNNN_<desc>.pt` (e.g., `2008-05-08_d+00737_ses-m24_t1-mprage.pt`), keeping chronological trajectories obvious in `ls` while embedding exact fractional `days_from_t0` inside every `.pt` dictionary so HIPAA date-shifted cohorts (such as MIMIC-IV) align seamlessly with real-date cohorts (such as ADNI).
  - **Dense tabular streams (`ehr_tab/`):** `YYYY-MM-DD_to_YYYY-MM-DD_trajectory.pt` packing irregular event sequences with per-event `days_from_t0` vectors.
  - **Time-invariant germline priors (`gen/`):** `static_wgs-grch38.pt` conditioning baseline synthesis and longitudinal transitions across all $t$.

Multi-cohort pooling is supported across `LongitudinalSubjectDataset`, `LongitudinalPairDataset`, `VisitViewDataset`, and `trainer.py` via `"dataset": ["adni", "oasis", "abide", "openneuro"]` (see `configs/pooled_brain_im.json`).

## Interactive Job Launcher (`scripts/submit_job.py`) & Pipeline Stages

`scripts/submit_job.py` provides an arrow-key (`curses`) terminal launcher and live `PGID` process tracker for detached (`nohup`) jobs, with rough disk and runtime estimates shown in each menu:

```bash
chmod +x scripts/submit_job.py
./scripts/submit_job.py
```

Key workflows available from the menu (or directly via the `submit_job.py` stage flags):

- **Dataset ETL (`1_download.py`, `2_preprocess.py`, `3_tensorize.py`):** Run individual stages or chained `2_preprocess -> 3_tensorize` with zero required CLI arguments across discovered cohorts in `datasets/`.
- **Full End-to-End Smoke Test (`~50 MB disk | ~10–30 sec`):** Pools tiny/synthetic inputs through JEPA heads, Stage-2 fusion + continuous-time predictor, exports a unified `MulbioPipeline` bundle, runs the **`age + 0` identity check**, logs to MLflow, and writes the GitHub Pages stage artifacts (`python3 scripts/submit_job.py --run-smoke-e2e`).
- **Stage-1 JEPA Heads (`trainer.py configs/*.json`):** Pretrain individual or pooled modality encoders (`im`, `ehr_tab`, `ehr_txt`, `gen`).
- **Stage-2 Fusion & Predictor (`~200 MB–1 GB | ~5–30 min GPU`):** Train `SharedLatentSpace` / `ModalityFusionBlock` and the continuous-time predictor with selected heads (`python3 scripts/submit_job.py --stage2-only --head-ckpts im=checkpoints/toy_smoke_im/jepa_im.pt`).
- **Stage-3 CVAE Decoders (`~500 MB–2 GB | ~15–60 min GPU`):** Train frozen-JEPA-conditioned output decoders for imaging, tabular, text, or genomic synthesis (`python3 scripts/submit_job.py --stage3-only --fusion-ckpt checkpoints/fusion_stage2/fusion_predictor.pt --modalities im`).
- **Export & Verify:** `--run-smoke-e2e` packages weights into a unified `.pt` bundle compatible with `mulbio.api.MulbioPipeline` and verifies `age_out = age_in + 0` identity preservation (`checkpoints/smoke_e2e/mulbio_unified.pt`).
- **GitHub Pages stage artifacts:** Render per-stage metrics and figures into `web/data/` (`python3 scripts/build_pages_assets.py`). See [Deploying the Interactive Website](#deploying-the-interactive-website-githubio--google-cloud-run-services).

## Viewers & Inspection

Inspect preprocessed or generated artifacts locally with standard viewers or the web sandbox:

- **3D Neuroimaging (`.nii.gz`):** Open canonical RAS+ volumes in `datasets/<cohort>/2_preprocessed/<sid>/im/brain/` or rolled-out NIfTI outputs from `mulbio --input ... --age ... --out-age ...` with **FSLeyes**, **ITK-SNAP**, **3D Slicer**, or any browser NIfTI viewer.
- **Chest Radiographs (`.dcm` / `.jpg`):** Inspect Tier-2 scans and CheXpert sidecar JSONs under `datasets/mimic_iv/2_preprocessed/<sid>/im/chest/`.
- **Timelines & MLflow Metrics:** Each subject folder includes a human-readable `subject_timeline.json`; training runs log to `mlflow`, and `scripts/build_pages_assets.py` renders per-stage metrics and figures into `web/data/` for viewing on GitHub Pages (`https://mleming.github.io/mulbio/`).

## Installation & Downloading Pretrained Models

Install directly via `pip`:

```bash
pip install mulbio
# Optional extras for local VCF/Zarr ETL, NIfTI/DICOM imaging, or running the Cloud Run API:
pip install "mulbio[genomics,imaging,api]"
```

List and download pretrained `.safetensors` checkpoints hosted on **Hugging Face Hub**:

```bash
mulbio list
mulbio download --model mulbio-genomic-jepa-base
```

Or load directly in Python:

```python
from mulbio import load_pretrained

genomic_jepa = load_pretrained("mulbio-genomic-jepa-base", device="cpu")
imaging_jepa = load_pretrained("mulbio-imaging-jepa-base", device="cpu")
ehr_jepa     = load_pretrained("mulbio-ehr-jepa-base", device="cpu")  # shared by ehr_tab and ehr_txt
shared_space = load_pretrained("mulbio-shared-latent-v1", device="cpu")
survival     = load_pretrained("mulbio-survival-head-v1", device="cpu")
```

## Open-Source Datasets & Collection Checklist

> **Data Governance Notice:** MulBio distributes source code and model weights only. **No raw patient records or credentialed DUA datasets are hosted in this repository, bundled in the pip package, or served by the web demo.** Researchers reproducing pretraining from scratch should request access directly from each upstream data custodian. See [`datasets/README.md`](datasets/README.md) for the three-tier ETL pipeline (`1_raw` $\rightarrow$ `2_preprocessed` $\rightarrow$ `3_tensor`). Every cohort ships all three stages; portal-gated cohorts such as ADNI still require you to obtain credentials from the custodian before `1_download.py` can fetch anything.

Because unimodal corpora rarely contain all four modalities at once, large unimodal benchmarks sharpen individual JEPA trunks while **multi-modality bridge cohorts** train the `SharedLatentSpace` alignment adapters (`Proj_G`, `Proj_I`, `Proj_T`, `Proj_E`) and cross-modal translators. Approximate subject counts and raw storage footprints below depend on release versions and selected modalities/derivatives:

| Collected & Processed | Dataset & Portal Link | EHR (`ehr_tab` / `ehr_txt`) | Medical Imaging (`im`) | Genomics (`gen`) | Access & Governance Tier | Approx. Patients / Subjects | Approx. Raw Size | Role & Primary Use Case in MulBio |
| :---: | ----- | :---: | :---: | :---: | ----- | ----- | ----- | ----- |
| ⬜ | [**1000 Genomes Project (30x GRCh38)**](https://www.internationalgenome.org/data-portal/data-collection/30x-grch38) | — | — | ✅ | **Open Access** ([EBI FTP](http://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/) / IGSR) | 3,202 individuals (2,504 unrelated + 698 trio relatives) | ~70–90 GB (phased chr1–22 `.vcf.gz`; ~15–25 GB for Phase 3; multi-TB w/ CRAMs) | Core unimodal `GenomicJEPA` pretraining & Zarr windowing (`datasets/1000_genomes/`) |
| ⬜ | [**MIMIC-IV (v3.1)**](https://physionet.org/content/mimiciv/) | ✅ (`ehr_tab`) | — | — | **Credentialed Open** (PhysioNet CITI + DUA) | ~365,000 patients (~546k hospital admissions, ~94k ICU stays) | ~8–12 GB (`.csv.gz`; ~40–50 GB uncompressed) | Core `EHRTabularJEPA` temporal pretraining & longitudinal outcome benchmarking |
| ⬜ | [**eICU Collaborative Research Database**](https://physionet.org/content/eicu-crd/) | ✅ (`ehr_tab`) | — | — | **Credentialed Open** (PhysioNet CITI + DUA) | ~139,000 patients (>200,000 ICU admissions across 208 hospitals) | ~2.5–3.5 GB (`.csv.gz`; ~12–15 GB uncompressed) | Core multi-center OOD generalization for `EHRTabularJEPA` |
| ⬜ | [**OASIS (OASIS-3 & OASIS-4)**](https://sites.wustl.edu/oasisbrains/) | ✅ (`ehr_tab` CDR) | ✅ | — | **Open w/ DUA** ([NITRC / XNAT](https://www.nitrc.org/projects/oasis)) | ~2,000+ participants (~1,378 in OASIS-3; ~663 in OASIS-4) | ~150–400+ GB (structural MRI subset; ~1.5+ TB w/ all PET & raw scans) | Core `ImagingJEPA` 3D T1w/T2/FLAIR MRI & PET pretraining + longitudinal dementia progression |
| ⬜ | [**ABIDE (ABIDE-I & ABIDE-II)**](https://fcon_1000.projects.nitrc.org/indi/abide/) | — *(Phenotypic)* | ✅ | — | **Open w/ Login** ([NITRC](https://www.nitrc.org/projects/abide/) / INDI AWS S3) | ~2,226 participants (1,112 ABIDE-I + 1,114 ABIDE-II across 20+ sites) | ~35–60 GB (structural T1w + derivatives; ~150–250 GB w/ raw 4D rs-fMRI) | Core scanner-invariance probing & multi-site 3D brain MRI pretraining for `ImagingJEPA` |
| ⬜ | [**ADNI (Alzheimer's Disease Neuroimaging Initiative)**](https://adni.loni.usc.edu/data-samples/access-data/) | ✅ (`ehr_tab` + `ehr_txt`) | ✅ | ✅ | **Open w/ DUA** ([LONI IDA](https://ida.loni.usc.edu/)) | ~2,500–3,000+ longitudinal participants (ADNI-1/GO/2/3/4) | ~250–500+ GB (~295 GB structural MRI zip; multi-TB w/ all PET/fMRI/WGS) | Paired 3D Brain MRI/PET, WGS/SNP arrays & clinical records; full **4-modality synthesis & longitudinal progression** bridge |
| ⬜ | [**MIMIC-CXR-JPG**](https://physionet.org/content/mimic-cxr-jpg/) **(+ [MIMIC-IV-Note](https://physionet.org/content/mimic-iv-note/) / [ECG](https://physionet.org/content/mimic-iv-ecg/) / [Echo](https://physionet.org/content/mimic-iv-echo/))** | ✅ (`ehr_tab` + `ehr_txt`) | ✅ | — | **Credentialed Open** (PhysioNet CITI + DUA) | ~65,379 CXR patients (377,110 chest X-rays + discharge/radiology notes linked by `subject_id`) | ~550–600 GB (CXR-JPG; ~4.7 TB raw DICOM; +~40 GB Note/ECG) | Primary **`ehr_tab` $\leftrightarrow$ `ehr_txt` $\leftrightarrow$ `im`** cross-modal translation & longitudinal outcome bridge |
| ⬜ | [**TCGA**](https://portal.gdc.cancer.gov/) **& [CPTAC](https://proteomics.cancer.gov/programs/cptac) ([TCIA](https://www.cancerimagingarchive.net/))** | ✅ (`ehr_tab` + path reports) | ✅ | ✅ | **Open / Controlled Germline** (NCI GDC & TCIA) | ~11,000+ TCGA & ~1,500+ CPTAC cancer patients (~4,000+ w/ paired TCIA scans) | ~50–200 GB (clinical + somatic VCFs/tables) to multi-TB (radiology/WSI) | Paired sequencing, CT/MRI/pathology & overall survival; **Genomics $\leftrightarrow$ Imaging $\leftrightarrow$ Survival** bridge |
| ⬜ | [**ROSMAP / AMP-AD**](https://adknowledgeportal.synapse.org/) | ✅ (`ehr_tab` longitudinal) | ✅ *(Subset MRI)* | ✅ | **Controlled DUA** (Synapse AD Knowledge Portal) | ~3,500+ enrolled participants (~1,200+ w/ WGS & post-mortem/MRI data) | ~50–150 GB (jointly called WGS VCFs + clinical; multi-TB w/ raw omics) | Paired WGS, longitudinal cognitive trajectories & neuropathology outcomes |
| ⬜ | [**UK Biobank**](https://www.ukbiobank.ac.uk/) **/ [All of Us](https://www.researchallofus.org/)** | ✅ (`ehr_tab` + `ehr_txt`) | ✅ | ✅ | **Institutional / Cloud Workbench Tier** | ~500,000 UKB (~100k imaging subset) / ~400,000+ All of Us (~245k+ WGS) | Cloud-hosted petabyte-scale (~5–50+ GB per extracted workbench cohort) | Population-scale paired WGS + Brain/Cardiac MRI + longitudinal EHR synthesis & trajectory modeling |
| ⬜ | [**IXI Dataset**](https://brain-development.org/ixi-dataset/) | — | ✅ | — | **Open CC BY-SA 3.0** (No DUA wait) | ~580–600 healthy adult subjects (T1, T2, PD, MRA, DTI) | ~15–25 GB (compressed `.nii.gz` archives across modalities) | Fast `ImagingJEPA` smoke testing and multi-contrast synthetic MRI translation checks |
| ⬜ | [**OpenNeuro (BIDS Collections)**](https://openneuro.org/) | — | ✅ | — | **Open CC0 / Public Domain** (AWS S3 / DataLad) | ~55,000+ participants across 1,000+ public BIDS datasets | ~5–100+ GB per selected collection (~20+ TB across entire archive) | Multi-protocol structural, diffusion & functional MRI pretraining (default 7-study pack in `datasets/openneuro/README.md`) |
| ⬜ | [**Human Connectome Project (HCP)**](https://www.humanconnectome.org/study/hcp-young-adult) | — | ✅ | — *(Twin/SNP restricted)* | **Open w/ Data Use Terms** ([ConnectomeDB / BALSA](https://balsa.wustl.edu/)) | ~1,206 young adults (~1,113 w/ 3T/7T structural & functional MRI) | ~40–80 GB (structural T1w/T2w subset; ~10+ TB w/ full preprocessed fMRI/dMRI) | High-resolution 3T/7T structural & functional MRI spatial representation learning |
| ⬜ | [**BraTS**](https://www.synapse.org/brats) **& [RSNA Intracranial Hemorrhage](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection)** | — | ✅ | — | **Open Competition / Academic** (Synapse & Kaggle) | ~1,250–2,000+ BraTS glioma cases; ~25,000+ RSNA head CT exams (~874k slices) | ~15–35 GB (BraTS 3D `.nii.gz`) + ~180 GB (RSNA DICOM zip) | 3D neuro-oncology MRI & acute head CT linear-probe benchmarks |
| ⬜ | [**CheXpert Plus**](https://aimi.stanford.edu/datasets/chexpert-plus) **/ [PadChest](https://bimcv.cipf.es/bimcv-projects/padchest/) / [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC)** | ✅ (`ehr_txt` reports) | ✅ | — | **Open / Academic DUA** (Stanford AIMI / BIMCV / NIH) | ~64,540 (CheXpert), ~67,000 (PadChest), & ~30,805 patients (NIH14; >500k CXRs total) | ~11 GB (CheXpert downsampled) to ~45 GB (NIH14), ~1 TB (PadChest/CheXpert full-res) | Large-scale 2D radiography + paired radiology report (`ehr_txt` $\leftrightarrow$ `im`) synthesis probing |
| ⬜ | [**MIMIC-IV Clinical Database Demo**](https://physionet.org/content/mimic-iv-demo/) | ✅ (`ehr_tab`) | — | — | **Open ODC-By** (Redistributable, no login) | 100 patients (275 hospital admissions, 140 ICU stays) | ~15–25 MB (`.csv.gz`; ~110 MB uncompressed) | Publicly shareable tutorial, CI unit-test fixtures & `github.io` sandbox payloads |
| ⬜ | [**MIMIC-IV-ED**](https://physionet.org/content/mimic-iv-ed/) | ✅ (`ehr_tab` + triage) | — | — | **Credentialed Open** (PhysioNet CITI + DUA) | ~205,000 patients (~425,000 emergency department stays) | ~500–700 MB (`.csv.gz`; ~3–4 GB uncompressed) | Emergency department triage vitals linked to MIMIC-IV inpatient longitudinal trajectories |
| ⬜ | [**HiRID**](https://physionet.org/content/hirid/) **& [AmsterdamUMCdb](https://amsterdammedicaldatascience.nl/amsterdamumcdb/)** | ✅ (`ehr_tab`) | — | — | **Credentialed Open** (PhysioNet & EASY/DANS DUA) | ~33,905 HiRID admissions & ~20,109 AmsterdamUMCdb patients (~23k admissions) | ~5–10 GB (HiRID Parquet/CSV.gz) + ~7–12 GB (AmsterdamUMCdb `.csv.gz`) | High-frequency European ICU time-series for cross-continent EHR domain-shift testing |
| ⬜ | [**HGDP**](https://www.internationalgenome.org/data-portal/data-collection/hgdp) **& [SGDP](https://www.internationalgenome.org/data-portal/data-collection/sgdp) (Genome Diversity)** | — | — | ✅ | **Open Access** (IGSR / EBI / Sanger FTP) | 929 HGDP (54 populations) + 300 SGDP individuals (142 populations) | ~30–60 GB (phased WGS `.vcf.gz` callsets; multi-TB w/ raw CRAMs) | Diverse global high-coverage WGS panels complementing 1000 Genomes |
| ⬜ | [**HGSVC (Structural Variation Consortium)**](https://www.internationalgenome.org/data-portal/data-collection/hgsvc3) | — | — | ✅ | **Open Access** (IGSR / [hgsvc.org](https://www.hgsvc.org/resources)) | ~65–70 haplotype-resolved samples (HGSVC2/3, overlapping 1000 Genomes) | ~5–20 GB (phased SV/indel/SNV VCFs; ~300+ GB w/ de novo assemblies) | Haplotype-resolved structural variants overlapping 1000 Genomes subjects |
| ⬜ | [**ClinVar**](https://www.ncbi.nlm.nih.gov/clinvar/) **& [gnomAD (v4)](https://gnomad.broadinstitute.org/downloads)** | — | — | ✅ | **Open Access** (NCBI FTP / Broad GCS & AWS) | ~807,162 gnomAD v4 individuals (730k exomes + 76k genomes) + >2.5M ClinVar records | ~200 MB (ClinVar `.vcf.gz`), ~15–25 GB (gnomAD exomes), ~450–600 GB (gnomAD genomes) | Variant pathogenicity labels & population allele frequencies for rare-variant latent perturbations |

## Deploying the Interactive Website (`github.io`) & Google Cloud Run Services

1. **Enable GitHub Pages:** In your GitHub repo, open **Settings** $\rightarrow$ **Pages**, set **Source** to **GitHub Actions**. Add `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` under **Settings** $\rightarrow$ **Secrets and variables** $\rightarrow$ **Actions**. Pushes to `main` that touch `web/`, `src/`, `docs/`, `mkdocs.yml` or the build scripts trigger `.github/workflows/publish-pages.yaml`, deploying:
   * Project portal at `https://mleming.github.io/mulbio/`
   * Per-stage metrics, figures and the sanitized MLflow leaderboard at `https://mleming.github.io/mulbio/experiments/`
   * Auto-generated Python API reference (via `mkdocstrings`) at `https://mleming.github.io/mulbio/api/`

   The site renders from artifacts committed under `web/data/` (written by `scripts/build_pages_assets.py`), so it always shows real content; live MLflow runs are layered on at deploy time by `scripts/export_mlflow_public.py` and the dashboard reports their absence rather than substituting placeholder numbers. Refresh and publish with:

   ```bash
   pip install -e ".[pages]"                        # once: adds matplotlib for rendering
   python3 scripts/build_pages_assets.py            # regenerate web/data/ stage metrics + figures
   git add web/data && git commit -m "Refresh Pages stage artifacts"
   git push origin main                             # the push triggers the deploy

   gh workflow run publish-pages.yaml --ref main    # or redeploy without a commit (re-pulls MLflow)
   gh api repos/mleming/mulbio/dispatches \
     -f event_type=mlflow-run-completed             # or trigger from a training box when a run finishes
   ```

2. **Deploy the Inference Backend to Google Cloud Run:**

   ```bash
   gcloud run deploy mulbio-api \
     --source . \
     --dockerfile cloud_api/Dockerfile \
     --region us-east1 \
     --allow-unauthenticated \
     --memory 2Gi \
     --max-instances 2 \
     --set-env-vars MULBIO_CORS_ORIGINS="https://mleming.github.io"
   ```

   Copy the resulting `https://mulbio-api-xxxxx.a.run.app` URL into `web/index.html` (or paste it directly into the endpoint box on the webpage).

## Local Development & Automated Tests

```bash
pip install -e ".[dev,api]"
pytest                      # Runs unit tests across data loaders, 4 JEPAs, shared latent space, HF hub, and FastAPI
ruff check src/ tests/      # Linting
mypy src/mulbio             # Static type annotation verification
mkdocs serve                # Live-preview auto-generated documentation locally
```