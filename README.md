# MulBio: Multimodal Biomedical JEPA Framework

[![CI Tests](https://github.com/matthewleming/mulbio/actions/workflows/ci.yml/badge.svg)](https://github.com/matthewleming/mulbio/actions/workflows/ci.yml)
[![Pages & Docs](https://github.com/matthewleming/mulbio/actions/workflows/pages.yml/badge.svg)](https://matthewleming.github.io/mulbio/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

**MulBio** (`pip install mulbio`) is a PyTorch library and clinical world-model framework comprising **three modality-specific Joint-Embedding Predictive Architectures (JEPAs)**—for **Whole-Genome Sequencing**, **Medical/Neuroimaging**, and **Longitudinal EHR**—that project onto a **common patient latent space $Z$** for trajectory rollouts, Mahalanobis out-of-distribution reality checking, and right-censored survival prediction.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Modality_JEPAs ["1. Modality-Specific Self-Supervised JEPAs"]
        direction TB
        G_IN["Genomics (WGS / Zarr)<br/>Variant Windows & Hierarchical Sets"] --> G_ENC["Genomic JEPA<br/>(NTv3 / Set Trunk + EMA Target)"]
        I_IN["Medical Imaging<br/>3D Brain MRI / Radiology Patches"] --> I_ENC["Imaging JEPA<br/>(DINO / 3D-ViT Trunk + EMA Target)"]
        E_IN["Longitudinal EHR<br/>Labs, Vitals, Medications & ICD"] --> E_ENC["EHR JEPA<br/>(Temporal Trunk + EMA Target)"]
    end

    subgraph Shared_Manifold ["2. Common Patient Latent Space (Z)"]
        direction TB
        G_ENC -- "Proj_G(z_g)" --> Z(("Shared Latent<br/>Manifold Z<br/>(R^d)"))
        I_ENC -- "Proj_I(z_i)" --> Z
        E_ENC -- "Proj_E(z_e)" --> Z
        Z --> ROLL["Latent World-Model Rollout<br/>+ Mahalanobis Reality Check"]
    end

    subgraph Readouts ["3. Clinical Outcome Readouts"]
        direction TB
        ROLL --> SURV["Censored Survival<br/>Hazard Head h(t | z)"]
        ROLL --> RISK["Phenotype & Risk<br/>Classification Probes"]
    end
```

### Key Design Principles
1. **Modality-Specific JEPAs Without Generative Pixel/Base Decoders:** Each unimodal encoder is pretrained on its largest available corpus via masked latent prediction against a stop-gradient exponential moving average (EMA) target encoder plus a VICReg variance floor.
2. **Graceful Missing-Modality Projection into $Z$:** Lightweight projection adapters align `GenomicJEPA`, `ImagingJEPA`, and `EHRJEPA` onto the unit hypersphere $Z$. At inference time, patients with any subset of 1, 2, or all 3 modalities map directly into $Z$.
3. **Latent World-Model Rollout & Mahalanobis Check:** Forward latent dynamics predict future patient states $z_{t+\Delta t}$ while flagging trajectories that drift outside the empirical clinical manifold covariance.
4. **Right-Censored Survival Modeling:** Discrete-time hazard modeling estimates interval hazards $h(t_k \mid z)$ and cumulative survival curves $S(t_k \mid z)$ under clinical right-censoring.

---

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
ehr_jepa     = load_pretrained("mulbio-ehr-jepa-base", device="cpu")
shared_space = load_pretrained("mulbio-shared-latent-v1", device="cpu")
survival     = load_pretrained("mulbio-survival-head-v1", device="cpu")
```

---

## Open-Source Datasets & Training Provenance

> **Data Governance Notice:** MulBio distributes source code and model weights only. **No raw patient records or credentialed DUA datasets are hosted in this repository, bundled in the pip package, or served by the web demo.** Researchers wishing to reproduce pretraining from scratch must obtain access directly from each upstream data custodian.

### 1. Core Datasets Anchoring MulBio

| Modality | Dataset | Scale & Data Modalities | Access & Governance Tier | Role in MulBio |
| :--- | :--- | :--- | :--- | :--- |
| **Genomics** | **1000 Genomes Project (30x GRCh38)** | 3,202 high-coverage phased WGS profiles (SNVs, INDELs, SVs) | **Open Access** (EBI FTP / International Genome Sample Resource) | Unimodal `GenomicJEPA` pretraining, Zarr windowing (`scripts/download_convert_genomes.py`), and benign polymorphism background |
| **Longitudinal EHR** | **MIMIC-IV (v3.1)** | ~360k hospital admissions & ~94k ICU stays (BIDMC); labs, vitals, medications, ICD codes, 1-year mortality | **Credentialed Open** (PhysioNet CITI Human Subjects training + DUA) | Primary `EHRJEPA` temporal pretraining and right-censored survival benchmarking |
| **Longitudinal EHR** | **eICU Collaborative Research Database** | >200,000 ICU admissions across 200+ US hospitals | **Credentialed Open** (PhysioNet CITI training + DUA) | Multi-hospital out-of-distribution (OOD) generalization and cross-institution EHR validation |
| **Neuroimaging** | **OASIS (OASIS-3 & OASIS-4)** | >1,300 longitudinal participants; >2,800 3D T1w/T2/FLAIR MRI & PET sessions + clinical dementia follow-up | **Open w/ DUA** (`oasis-brains.org` registration) | `ImagingJEPA` 3D volumetric pretraining and longitudinal neurodegenerative survival trajectories |
| **Neuroimaging** | **ABIDE (ABIDE-I & ABIDE-II)** | >2,100 structural T1w MRI & resting-state fMRI scans across 20+ international acquisition sites | **Open w/ Login** (NITRC / 1000 Functional Connectomes INDI) | Multi-scanner domain invariance and neurodevelopmental phenotype probing for `ImagingJEPA` |

---

### 2. Checklist of Well-Known Open-Source Datasets for Scaling & Cross-Modal Alignment

Because unimodal datasets rarely contain all three modalities simultaneously, use **Cross-Modal Bridge Cohorts** (Section A) to train the `SharedLatentSpace` alignment adapters (`Proj_G`, `Proj_I`, `Proj_E`) while scaling individual trunks on large unimodal benchmarks (Sections B–D):

#### A. Cross-Modal Bridge Cohorts (For Aligning Separate JEPAs into Common Space $Z$)
- [ ] **MIMIC-CXR-JPG + MIMIC-IV (+ MIMIC-IV-Note / MIMIC-IV-ECG / MIMIC-IV-Echo):** Links 377,110 chest radiographs, discharge summaries, 800k ECGs, and echocardiograms directly to MIMIC-IV `subject_id` (PhysioNet credentialed) — ideal bridge for **EHR $\leftrightarrow$ Imaging + Survival**.
- [ ] **ADNI (Alzheimer's Disease Neuroimaging Initiative):** Longitudinal 3D Brain MRI, amyloid/tau PET, Whole-Genome Sequencing / SNP arrays, CSF biomarkers, and cognitive outcomes (`adni.loni.usc.edu` DUA) — premier cohort for **Genomics $\leftrightarrow$ Neuroimaging $\leftrightarrow$ Clinical EHR**.
- [ ] **TCGA & CPTAC (NCI Genomic Data Commons + The Cancer Imaging Archive / TCIA):** Paired somatic/germline sequencing, diagnostic CT/MRI/histopathology (TCIA), clinical staging, and right-censored overall survival — openly accessible bridge for **Genomics $\leftrightarrow$ Imaging $\leftrightarrow$ Survival**.
- [ ] **ROSMAP / AMP-AD (Synapse AD Knowledge Portal):** Paired WGS, brain phenotypes, longitudinal cognitive assessments, and neuropathology outcomes (controlled DUA).
- [ ] **UK Biobank / All of Us Research Program (Cloud Workbench Tier):** Population-scale paired WGS + Brain/Cardiac MRI + Longitudinal EHR for large-scale institutional runs.

#### B. Additional Open Medical & Neuroimaging Benchmarks
- [ ] **IXI Dataset (~600 Brain MRIs) & OpenNeuro (BIDS):** Completely open Creative Commons structural/diffusion/fMRI scans requiring zero DUA wait time — ideal for rapid smoke tests and redistributable demo examples.
- [ ] **Human Connectome Project (HCP Young Adult & Lifespan):** High-resolution 3T/7T structural and functional neuroimaging for refining `ImagingJEPA` spatial predictors.
- [ ] **BraTS (Brain Tumor Segmentation) & RSNA Intracranial Hemorrhage / Cervical Spine CT:** Large multi-institutional 3D neuro-oncology MRI and acute head CT benchmarks.
- [ ] **CheXpert Plus / PadChest / NIH ChestX-ray14:** Large-scale 2D thoracic radiography corpora with structured radiology findings.

#### C. Additional Open Longitudinal EHR Benchmarks
- [ ] **MIMIC-IV Clinical Database Demo (100 patients):** Openly redistributable ODC-By subset of MIMIC-IV on PhysioNet — safe for public tutorials and browser payload examples without violating full MIMIC-IV DUA rules.
- [ ] **HiRID (Bern University Hospital) & AmsterdamUMCdb:** High-resolution European ICU cohorts on PhysioNet/credentialed portals for transatlantic domain-shift evaluation.
- [ ] **MIMIC-IV-ED:** >400,000 emergency department stays linking pre-admission triage vitals to inpatient trajectories.

#### D. Additional Open Genomics & Variant Interpretation Benchmarks
- [ ] **HGDP (Human Genome Diversity Project) & SGDP (Simons Genome Diversity Project):** Open high-coverage global whole-genome sequencing panels complementing 1000 Genomes population structure.
- [ ] **HGSVC (Human Genome Structural Variation Consortium):** Haplotype-resolved assemblies and structural variant callsets overlapping 1000 Genomes samples.
- [ ] **ClinVar & gnomAD (v4):** Open variant pathogenicity classifications and population allele frequencies for probing `GenomicJEPA` rare-variant sensitivity.

---

## Deploying the Interactive Website (`github.io`) & Google Cloud Run API

1. **Enable GitHub Pages:** In your GitHub repo, open **Settings $ightarrow$ Pages**, set **Source** to **GitHub Actions**. Every push to `main` triggers `.github/workflows/pages.yml`, deploying:
   - Interactive project portal & live model sandbox at `https://<your-username>.github.io/mulbio/`
   - Auto-generated Python API reference (built from function type annotations via `mkdocstrings`) at `https://<your-username>.github.io/mulbio/docs/`
2. **Deploy the Inference Backend to Google Cloud Run (Scales to $0 when idle):**
   ```bash
   gcloud run deploy mulbio-api \
     --source . \
     --dockerfile cloud_api/Dockerfile \
     --region us-east1 \
     --allow-unauthenticated \
     --memory 2Gi \
     --max-instances 2 \
     --set-env-vars MULBIO_CORS_ORIGINS="https://<your-username>.github.io"
   ```
   Copy the resulting `https://mulbio-api-xxxxx.a.run.app` URL into `web/index.html` (or paste it directly into the endpoint box on the webpage).

---

## Local Development & Automated Tests

```bash
pip install -e ".[dev,api]"
pytest                      # Runs unit tests across data loaders, 3 JEPAs, shared latent space, HF hub, and FastAPI
ruff check src/ tests/      # Linting
mypy src/mulbio             # Static type annotation verification
mkdocs serve                # Live-preview auto-generated documentation locally
```
