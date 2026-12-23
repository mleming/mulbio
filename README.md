# MulBio: Multimodal Biomedical Outcome Prediction Deep Learning Framework

[![CI Tests](https://github.com/mleming/mulbio/actions/workflows/ci.yml/badge.svg)](https://github.com/mleming/mulbio/actions/workflows/ci.yml)
[![Pages & Docs](https://github.com/mleming/mulbio/actions/workflows/pages.yml/badge.svg)](https://mleming.github.io/mulbio/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

Note that this project is currently in early development.

**MulBio** (`pip install mulbio`) is a PyTorch library and clinical world-model framework comprising **three modality-specific Joint-Embedding Predictive Architectures (JEPAs)**—for **Whole-Genome Sequencing**, **Medical/Neuroimaging**, and **Longitudinal EHR**—that project onto a **common patient latent space $Z$** for trajectory rollouts, Mahalanobis out-of-distribution reality checking, and right-censored survival prediction.

MulBio uses multiple open-source biomedical datasets. These are not themselves open to the public, but this repo contains preprocessing scripts for each if you had copies of the dataset on your own computing environments, or wanted to apply for access on your own.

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

## Open-Source Datasets & Collection Checklist

> **Data Governance Notice:** MulBio distributes source code and model weights only. **No raw patient records or credentialed DUA datasets are hosted in this repository, bundled in the pip package, or served by the web demo.** Researchers reproducing pretraining from scratch should request access directly from each upstream data custodian.

*(Tip: Toggle `<input type="checkbox">` to `<input type="checkbox" checked>` as each cohort finishes ETL processing into Zarr/tensor shards.)*

### 1. Core Pretraining Datasets Anchoring MulBio

| Collected & Processed | Dataset | EHR | Medical Imaging | Genomics | Access & Governance Tier | Scale & Role in MulBio |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| <input type="checkbox"> | **1000 Genomes Project (30x GRCh38)** | — | — | ✅ | **Open Access** (EBI FTP / IGSR) | 3,202 phased WGS profiles; unimodal `GenomicJEPA` pretraining & Zarr windowing (`scripts/download_convert_genomes.py`) |
| <input type="checkbox"> | **MIMIC-IV (v3.1)** | ✅ | — | — | **Credentialed Open** (PhysioNet CITI + DUA) | ~360k hospital admissions & ~94k ICU stays (BIDMC); primary `EHRJEPA` temporal pretraining & survival benchmarking |
| <input type="checkbox"> | **eICU Collaborative Research Database** | ✅ | — | — | **Credentialed Open** (PhysioNet CITI + DUA) | >200k ICU admissions across 200+ US hospitals; multi-center OOD generalization for `EHRJEPA` |
| <input type="checkbox"> | **OASIS (OASIS-3 & OASIS-4)** | ✅ *(Clinical/CDR)* | ✅ | — | **Open w/ DUA** (`oasis-brains.org`) | >1,300 participants, >2,800 3D T1w/T2/FLAIR MRI & PET sessions + dementia follow-up for `ImagingJEPA` |
| <input type="checkbox"> | **ABIDE (ABIDE-I & ABIDE-II)** | — *(Phenotypic)* | ✅ | — | **Open w/ Login** (NITRC / INDI) | >2,100 multi-site 3D T1w MRI & rs-fMRI scans across 20+ sites; scanner-invariance probing for `ImagingJEPA` |

---

### 2. Expansion & Cross-Modal Alignment Dataset Checklist

Because unimodal corpora rarely contain all three modalities at once, **multi-modality bridge cohorts** train the `SharedLatentSpace` alignment adapters (`Proj_G`, `Proj_I`, `Proj_E`), while large unimodal benchmarks sharpen individual JEPA trunks:

| Collected & Processed | Dataset | EHR | Medical Imaging | Genomics | Access & Governance Tier | Primary Use Case in MulBio |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| <input type="checkbox"> | **MIMIC-CXR-JPG + MIMIC-IV (+ Note/ECG/Echo)** | ✅ | ✅ | — | **Credentialed Open** (PhysioNet CITI + DUA) | 377k chest X-rays linked to MIMIC-IV `subject_id`; primary **EHR $\leftrightarrow$ Imaging + Survival** bridge |
| <input type="checkbox"> | **ADNI (Alzheimer's Disease Neuroimaging Initiative)** | ✅ | ✅ | ✅ | **Open w/ DUA** (`adni.loni.usc.edu`) | Paired longitudinal 3D Brain MRI/PET, WGS/SNP arrays & clinical records; full **trimodal alignment** bridge |
| <input type="checkbox"> | **TCGA & CPTAC (NCI GDC + TCIA)** | ✅ *(Clinical/OS)* | ✅ | ✅ | **Open / Controlled Germline** (GDC & TCIA) | Paired sequencing, CT/MRI/pathology scans & right-censored overall survival; **Genomics $\leftrightarrow$ Imaging $\leftrightarrow$ Survival** bridge |
| <input type="checkbox"> | **ROSMAP / AMP-AD (Synapse)** | ✅ *(Longitudinal)* | ✅ *(Subset MRI)* | ✅ | **Controlled DUA** (AD Knowledge Portal) | Paired WGS, longitudinal cognitive trajectories & neuropathology outcomes |
| <input type="checkbox"> | **UK Biobank / All of Us** | ✅ | ✅ | ✅ | **Institutional / Workbench Tier** | Population-scale paired WGS + Brain/Cardiac MRI + longitudinal EHR for large-scale alignment |
| <input type="checkbox"> | **IXI Dataset (~600 Brain MRIs)** | — | ✅ | — | **Open CC License** (No DUA wait) | Fast `ImagingJEPA` smoke testing and redistributable public demo brain scans |
| <input type="checkbox"> | **OpenNeuro (BIDS Collections)** | — | ✅ | — | **Open CC0 / Public Domain** | Multi-protocol structural, diffusion & functional MRI pretraining |
| <input type="checkbox"> | **Human Connectome Project (HCP)** | — | ✅ | — *(Twin/SNP restricted)* | **Open w/ Data Use Terms** (`humanconnectome.org`) | High-resolution 3T/7T structural & functional MRI spatial representation learning |
| <input type="checkbox"> | **BraTS & RSNA Intracranial Hemorrhage** | — | ✅ | — | **Open Competition / Academic** | 3D neuro-oncology MRI & acute head CT linear-probe benchmarks |
| <input type="checkbox"> | **CheXpert Plus / PadChest / NIH ChestX-ray14** | — *(Radiology reports)* | ✅ | — | **Open / Academic DUA** | Large-scale 2D thoracic radiography pretraining & zero-shot pathology probing |
| <input type="checkbox"> | **MIMIC-IV Clinical Database Demo (100 pts)** | ✅ | — | — | **Open ODC-By** (Redistributable) | Publicly shareable tutorial and `github.io` sandbox sample payloads |
| <input type="checkbox"> | **MIMIC-IV-ED** | ✅ | — | — | **Credentialed Open** (PhysioNet CITI + DUA) | >400k emergency department stays linking triage vitals to inpatient admissions |
| <input type="checkbox"> | **HiRID & AmsterdamUMCdb** | ✅ | — | — | **Credentialed Open** (PhysioNet / EGA) | High-frequency European ICU time-series for cross-continent EHR domain-shift testing |
| <input type="checkbox"> | **HGDP & SGDP (Genome Diversity Projects)** | — | — | ✅ | **Open Access** (IGSR / EBI) | Diverse global high-coverage WGS panels complementing 1000 Genomes |
| <input type="checkbox"> | **HGSVC (Structural Variation Consortium)** | — | — | ✅ | **Open Access** (IGSR) | Haplotype-resolved assemblies & structural variants overlapping 1000 Genomes subjects |
| <input type="checkbox"> | **ClinVar & gnomAD (v4)** | — | — | ✅ | **Open Access** (NCBI / Broad) | Variant pathogenicity labels & population allele frequencies for rare-variant probing |

---

## Deploying the Interactive Website (`github.io`) & Google Cloud Run API

1. **Enable GitHub Pages:** In your GitHub repo, open **Settings $\rightarrow$ Pages**, set **Source** to **GitHub Actions**. Every push to `main` triggers `.github/workflows/pages.yml`, deploying:
   - Interactive project portal & live model sandbox at `https://mleming.github.io/mulbio/`
   - Auto-generated Python API reference (built from function type annotations via `mkdocstrings`) at `https://mleming.github.io/mulbio/docs/`
2. **Deploy the Inference Backend to Google Cloud Run:**
   ```bash
   gcloud run deploy mulbio-api \
     --source . \
     --dockerfile cloud_api/Dockerfile \
     --region us-east1 \
     --allow-unauthenticated \
     --memory 2Gi \
     --max-instances 2 \
     --set-env-vars MULBIO_CORS_ORIGINS="[https://mleming.github.io](https://mleming.github.io)"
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
