<p align="center">
  <img src="https://raw.githubusercontent.com/mleming/mulbio/refs/heads/main/docs/assets/logo.png" alt="MulBio mascot" width="160" />
</p>

<h1 align="center">MulBio</h1>

<p align="center">
  <strong>Connect genomics, medical scans, lab results, and clinical notes in one shared patient model.</strong>
</p>

<p align="center">
  <a href="https://github.com/mleming/mulbio/actions/workflows/ci.yml"><img src="https://github.com/mleming/mulbio/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/mleming/mulbio/actions/workflows/publish-pages.yaml"><img src="https://github.com/mleming/mulbio/actions/workflows/publish-pages.yaml/badge.svg" alt="Pages" /></a>
  <a href="https://pypi.org/project/mulbio/"><img src="https://img.shields.io/pypi/v/mulbio.svg" alt="PyPI" /></a>
  <a href="https://pypi.org/project/mulbio/"><img src="https://img.shields.io/pypi/pyversions/mulbio.svg" alt="Python" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License" /></a>
  <a href="https://github.com/sponsors/mleming"><img src="https://img.shields.io/github/sponsors/mleming?label=Sponsor&logo=githubsponsors&color=ea4aaa" alt="Sponsor" /></a>
</p>

<p align="center">
  <a href="https://mleming.github.io/mulbio/experiments/"><strong>Live results</strong></a> ·
  <a href="https://mleming.github.io/mulbio/api/"><strong>API reference</strong></a> ·
  <a href="datasets"><strong>Datasets</strong></a> ·
  <a href="scripts"><strong>Scripts</strong></a> ·
  <a href="https://huggingface.co/mulbio"><strong>HuggingFace</strong></a> ·
  <a href="https://github.com/sponsors/mleming"><strong>Sponsor</strong></a>
</p>

> [!NOTE]
> MulBio is under active development. CLI flags, Python APIs, and checkpoint schemas may still change between releases.

Patient health records rarely come in a single format. One hospital visit might produce a 3D brain MRI, a blood panel, and a discharge note, while another study only has whole-genome sequencing. Most machine learning tools process one of those data types in isolation.

**MulBio** trains four specialized encoders — for **whole-genome variants** (`gen`), **medical imaging** (`im`), **clinical text** (`ehr_txt`), and **structured lab/vital tables** (`ehr_tab`) — using self-supervised Joint-Embedding Predictive Architectures (JEPAs), and maps them into a single time-aware patient representation $Z$. Putting different clinical records into one shared space lets you do two practical things:

1. **Cross-modal generation & imputation.** Estimate what an unmeasured modality looks like from the records you *do* have — for example, generating synthetic brain scans or expected lab values conditioned on a patient's genome and clinical history, or building privacy-safe synthetic cohorts.
2. **Forecasting over time.** Step a patient's representation forward across elapsed time ($\Delta t$) to model aging, disease progression, or right-censored survival, with built-in distance checks (Mahalanobis drift) that flag when a simulated trajectory strays outside realistic training data.

MulBio distributes code and pretrained model weights only. No real patient records are included in this repository or pip package; see [`datasets`](datasets) if you have access to clinical cohorts and want to run the data pipelines yourself.

---

## Quick start (CLI & Python inference)

We recommend installing inside a virtual environment (Homebrew and Linux system Pythons block global `pip install` under [PEP 668](https://peps.python.org/pep-0668/)):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install "mulbio[genomics,imaging]"
```

For CLI-only usage (`mulbio`, `mulbio-view`) without manually activating a virtual environment, you can also install in an isolated tool environment:

```bash
uv tool install "mulbio[genomics,imaging]"   # or: pipx install "mulbio[genomics,imaging]"
```

### 1. Browse and download pretrained weights

Checkpoints are hosted as `.safetensors` on the Hugging Face Hub and cached automatically on first use:

```bash
mulbio list
mulbio download --model mulbio-genomic-jepa-base
```

### 2. Run inference from the command line

`mulbio` reads common scientific formats directly — `.vcf` / `.vcf.gz` or `.npz` for genomics, and `.nii.gz` / `.npy` / `.pt` for imaging:

```bash
# Generate a synthetic 3D brain volume rolled to age 5
mulbio --seed 42 --out-age 5 --image -o brain.nii.gz

# Cross-modal translation: encode a genome and decode a brain scan or lab panel
mulbio --genomics sample.vcf.gz --image --out-age 60 -o brain_60.nii.gz
mulbio --genomics sample.vcf.gz --ehr-tab -o labs.json

# Age an existing brain MRI from 40 to 55, or export the shared patient vector Z
mulbio --input scan.nii.gz --age 40 --out-age 55 -o aged_55.nii.gz
mulbio --genomics sample.vcf.gz --latent -o patient_z.pt
```

> [!IMPORTANT]
> **No silent random outputs.** If a requested encoder or decoder has no trained weights available locally (`--weights DIR`) or on the Hub, `mulbio` refuses to run rather than writing random noise shaped like a brain scan. Passing `--allow-untrained` overrides this for smoke-testing and stamps `UNTRAINED-WEIGHTS` / `"is_real_prediction": false` into the NIfTI header and `.meta.json` sidecar.

### 3. Inspect scans and genomes in your terminal

Installing `mulbio` also gives you `mulbio-view`, an interactive terminal viewer that renders 3D NIfTI/DICOM volumes, 2D chest X-rays, and VCF variant windows directly over SSH (no X11 forwarding needed), or open `.nii.gz` outputs in [FSLeyes](https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FSLeyes), [ITK-SNAP](http://www.itksnap.org/), or [3D Slicer](https://www.slicer.org/):

```bash
mulbio-view brain.nii.gz
mulbio-view scan.nii.gz aged_55.nii.gz --rg   # red/green overlay to inspect longitudinal change
mulbio-view sample.vcf.gz --region chr19:44850000-44950000
```

### 4. Use MulBio from Python

```python
from mulbio import load_pretrained

genomic_jepa = load_pretrained("mulbio-genomic-jepa-base", device="cpu")
imaging_jepa = load_pretrained("mulbio-imaging-jepa-base", device="cpu")
ehr_jepa     = load_pretrained("mulbio-ehr-jepa-base",     device="cpu")  # ehr_tab and ehr_txt
shared_space = load_pretrained("mulbio-shared-latent-v1",  device="cpu")
survival     = load_pretrained("mulbio-survival-head-v1",  device="cpu")
```

*(Other optional install extras: `pip install "mulbio[text,api,pages]"` adds Hugging Face clinical text backbones, the FastAPI server, and figure rendering.)*

---

## Architecture overview

![MulBio Architecture Overview](https://raw.githubusercontent.com/mleming/mulbio/main/docs/assets/architecture.png)

<!-- Source diagram: docs/assets/architecture.mmd (auto-rendered to 3x PNG on push via .github/workflows/render-diagrams.yml) -->

### Core design choices

1. **Separate encoders per data type.** Structured lab/vital streams (`ehr_tab`), clinical narratives (`ehr_txt`), radiology volumes (`im`), and variant sets (`gen`) have very different statistics. Keeping four separate trunks lets each encoder pretrain on large single-modality datasets before learning cross-modal alignment. All four predict masked or future representations in latent space against a stop-gradient exponential-moving-average (EMA) teacher, with a VICReg variance floor to prevent representation collapse.
2. **Works with partial records.** Projection adapters in [`SharedLatentSpace`](src/mulbio/models/latent_space.py) map any available subset of 1 to 4 modalities into $Z$, so inference does not require every patient to have every test.
3. **Decoders conditioned on frozen latents.** Conditional generative decoders ([`cvae_decoders.py`](src/mulbio/models/cvae_decoders.py), [`spatial_flow_decoder.py`](src/mulbio/models/spatial_flow_decoder.py), [`text_decoder.py`](src/mulbio/models/text_decoder.py)) translate points in $Z$ back into target modalities without altering the pretrained encoders.
4. **Latent dynamics instead of token-by-token simulation.** Longitudinal rollouts operate directly on $z \in Z$ ($z_{t+\Delta t} = f(z_t, \Delta t, a_t)$), paired with Mahalanobis out-of-distribution checks and discrete-time right-censored survival heads ([`heads.py`](src/mulbio/models/heads.py)).

---

## Repository layout

| Path | Contents |
| ----- | ----- |
| [`src/mulbio/models/`](src/mulbio/models) | The four JEPA encoders, `SharedLatentSpace`, fusion block, generative decoders, survival head |
| [`src/mulbio/data/`](src/mulbio/data) | Tensor loaders, leak-checked subject splits, collation, genomic and EHR feature utilities |
| [`src/mulbio/eval/`](src/mulbio/eval) | Benchmark controls and [clinical readout metrics](src/mulbio/eval/clinical.py) (ridge probes, C-index, Brier, PSNR/SSIM) |
| [`src/mulbio/view/`](src/mulbio/view) | `mulbio-view` terminal and Matplotlib viewers for medical scans and genomics |
| [`datasets/<cohort>/`](datasets) | Per-dataset pipelines: `1_download.py` → `2_preprocess.py` → `3_tensorize.py` |
| [`configs/`](configs) | Stage 1–4 JSON configs for [`mulbio-train`](src/mulbio/training/trainer.py) and pipeline runners |
| [`scripts/`](scripts) | `mulbio-submit` ([`submit_job.py`](scripts/submit_job.py)), [HF Hub uploader](scripts/upload_hf.py), evaluation and Pages asset builders |
| [`web/`](web) | Static GitHub Pages portal and [experiment leaderboard](https://mleming.github.io/mulbio/experiments/) |
| [`cloud_api/`](cloud_api) | FastAPI inference service for Cloud Run |

---

## Datasets

> [!IMPORTANT]
> **Data governance.** MulBio distributes source code and model weights only. No raw patient records or credentialed DUA datasets are hosted in this repository, bundled into the pip package, or served by the web demo. All committed test fixtures and [`web/data/`](web/data) artifacts are mathematically simulated synthetic data.

MulBio includes ETL pipelines for **11 biomedical cohorts** spanning genomics (`gen`), medical imaging (`im`), structured EHR (`ehr_tab`), and clinical notes (`ehr_txt`):

- **Open / public access:** `1000_genomes`, `hgdp`, `openneuro`, `ixi`, and `cptac` (open NCI GDC + TCIA radiology/clinical/somatic MAF/pathology, optional controlled germline VCFs)
- **Credentialed / DUA cohorts:** `mimic_iv`, `eicu` (also supports `--demo`), `hirid`, `adni`, `oasis`, and `abide`

See **[`datasets/README.md`](datasets/README.md)** for the full dataset table, access-difficulty ratings (Levels 1–4), synthetic data disclosure, three-tier storage layout, and download instructions.

---

## For researchers: training, architecture & evaluation

If you only want to run pretrained models, the sections above are all you need. Everything below covers how the encoders, data splits, multi-stage training pipeline, and evaluation controls work under the hood.

### Training quick start (synthetic smoke run)

You can verify the codebase and run a single encoder on synthetic inputs on CPU in a couple of minutes without downloading any clinical datasets:

```bash
git clone https://github.com/mleming/mulbio && cd mulbio
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,api,pages]"

pytest                                           # run test suite (~2 min on CPU)
mulbio-train configs/smoke_gen_1000g.json  # smoke-train a single JEPA trunk
```

### Multi-stage training pipeline

`mulbio-submit` ([`scripts/submit_job.py`](scripts/submit_job.py)) provides an interactive `curses` menu for launching and monitoring detached background jobs (including pre-detach login prompts for credentialed dataset downloads):

```bash
mulbio-submit
```

| Stage | Purpose | Typical cost | Direct command |
| ----- | ----- | ----- | ----- |
| **ETL** | Download, preprocess, and tensorize a dataset | Varies by dataset | `python3 datasets/<cohort>/{1_download,2_preprocess,3_tensorize}.py` |
| **1 — JEPA trunks** | Pretrain each modality encoder independently | Dataset-dependent | `mulbio-train configs/stage1_im_brain_auto.json` |
| **1.5 — Procrustes (optional)** | Fit frozen Generalized Orthogonal Procrustes rotations ($`Q_m \in O(d)`$) across Stage-1 trunks on multi-modal subjects via [`procrustes_align.py`](src/mulbio/models/procrustes_align.py) | < 5 MB, ~1 min CPU/GPU | `python3 scripts/fit_procrustes_rotations.py --tier3-roots datasets/*/3_tensor --checkpoints-dir checkpoints` (or pass `--fit-procrustes` to Stage 2) |
| **2 — Fusion & predictor** | Train `SharedLatentSpace`, `ModalityFusionBlock`, and temporal rollout under [`FusionObjective`](src/mulbio/models/fusion_objective.py) (with optional Stage-1.5 pre-alignment) | 200 MB–1 GB, 5–30 min GPU | `mulbio-submit --stage2-only --head-ckpts im=checkpoints/stage1_im_brain_auto/jepa_im.safetensors --fit-procrustes` |
| **3 — Decoders** | Train frozen-latent generative decoders (CVAE, 3D spatial AE / rectified flow, clinical text decoder) | 500 MB–2 GB, 15–60 min GPU | `mulbio-submit --stage3-only --fusion-ckpt checkpoints/fusion_stage2/fusion_predictor.pt --modalities im` |
| **4 — Evaluation** | Score trained checkpoints on real held-out test splits and write JSON metrics to `results/<model-id>/` | ~1 min CPU/GPU | `python3 scripts/run_stage4_eval.py --head-ckpts im=<ckpt> --fusion-ckpt <ckpt> --out results` |
| **5 — Pages** | Render `results/<model-id>/` into SVG/PNG/PDF figures for the website (needs no PyTorch or model weights) | Seconds | `python3 scripts/build_pages_assets.py --results results/<model-id> --model-id <id>` |

Stage 1 writes `jepa_<head>.safetensors` into its `training.output_dir`, which Stages 2–4 consume. Inside Stage 1, each trunk maintains a trainable **student** (`context_encoder`) and a stop-gradient **teacher** (`target_encoder`, updated via cosine-annealed EMA from `0.996` to `1.0` in [`clone_as_ema_target`](src/mulbio/models/base.py)) — there is no separate teacher pretraining or distillation phase.

#### Hardware & multi-GPU

`--device auto` (the default) selects CUDA, then Apple MPS, then CPU, enabling mixed precision, pinned memory, and TF32 matmuls automatically on CUDA. Multi-GPU training uses `torchrun`:

```bash
torchrun --nproc_per_node=4 -m mulbio.training.trainer configs/stage1_im_brain_auto.json
```

Optional `training` config keys include `matmul_precision` (`"high"` default, `"highest"` for strict fp32), `compile` (`torch.compile`, off by default), and `ddp_find_unused_parameters`.

### Modality encoders in detail

Each modality uses its own tokenization and self-supervised objective; modalities only meet in $Z$:

| | `im` | `gen` | `ehr_tab` | `ehr_txt` |
| :--- | :--- | :--- | :--- | :--- |
| **Tier-3 input** | `volume [1, D, H, W]`, $128^3$ grid | `static_gen.pt` — common variants tokenized via Set-BPE grammar, rare variants kept by coordinate | `values [T_bins, F]` + `obs_mask` | `input_ids` + `attention_mask`, pre-tokenized at Tier 3 |
| **Tokenization** | Cubic patches (`patch_size=8`), flattened to $C \cdot p^3$ vectors | `nn.Embedding` over grammar tokens + set-type and zygosity embeddings; learned prototypes for rare/reference windows; optional NTv3 deltas | Flattened to events: `nn.Embedding` on feature index | Default: `nn.Embedding(32768)` from scratch. Opt-in: frozen Hugging Face clinical trunk |
| **Value channel** | — (voxel intensity is in the patch) | Dosage and zygosity encoded as typed set elements | `nn.Linear(1, D)` on the **raw scalar** (no histogram binning) | `attention_mask` (padding indicator only) |
| **Position / time** | Learned `pos_embed` (`max_patches=1024`) | Log-spaced Fourier features over genomic coordinates (~50 kb to ~250 Mb) | `time_mlp(log1p(days_from_t0))` | `time_mlp(log1p(sequence_pos))`; patient age enters as an `[age N y]` text prefix |
| **Trunk** | 4-layer transformer ([`ImagingJEPA`](src/mulbio/models/imaging_jepa.py)) | Hierarchical set encoder: intra-window sets → window tokens → summary registers ([`GenomicJEPA`](src/mulbio/models/genomic_jepa.py)) | 3-layer transformer ([`EHRJEPA`](src/mulbio/models/ehr_jepa.py)) | 3-layer transformer ([`EHRJEPA`](src/mulbio/models/ehr_jepa.py), separate weights) |
| **Objective** | Masked 3D/2D patches (30%), or dual 3D crops (40–90%) with 15% masking | Masked genomic windows (25%) | Forecast the final 25% of the timeline from earlier history | Same temporal forecasting objective |

Key details worth noting:

- **Continuous `ehr_tab` values are projected directly, not binned.** Adding `nn.Linear(1, D)` on the raw scalar outperformed 16-bin and 64-bin quantile histograms (0.771 vs. 0.741 and 0.693 AUROC) on reference-range benchmarks because fine-grained bins fragment sample counts at clinical cohort sizes.
- **Patient age in `ehr_txt` is prepended to the note text.** `3_tensorize.py` adds `[age N y] ` (or `[age 90+ y]` for top-coded ages, omitted when age is unknown) before tokenization so pretrained clinical language models see age in natural text. Disable with `--no-age-prefix`.
- **Opt-in pretrained clinical text backbone.** Because Tier-3 notes record the Hugging Face `tokenizer` used during ETL (default `emilyalsentzer/Bio_ClinicalBERT`), you can swap the from-scratch embedding table for the matching frozen or fine-tuned backbone (`pip install "mulbio[text]"`):
  ```jsonc
  "model": {
    "modality": "ehr_txt",
    "embed_dim": 256,
    "text_encoder": "emilyalsentzer/Bio_ClinicalBERT",
    "text_encoder_trainable": false
  }
  ```
  Training verifies that `model.text_encoder` matches the tensor's recorded `tokenizer` and shares a single frozen backbone instance between student and EMA teacher.

### Storage tiers & split integrity

Every dataset under `datasets/<cohort>/` uses a three-tier directory contract (`1_raw/` → `2_preprocessed/` → `3_tensor/`), partitioned per subject into `<subject_id>/{im/<body_part>,ehr_txt,ehr_tab,gen}/` and anchored to baseline $t_0$ in `subject_timeline.json`.

- **Zero subject leakage:** Splits are subject-level and stratified. Any subject used to fit scalers or Set-BPE vocabularies during ETL is recorded in `preprocessing_fit_manifest.json` and automatically pinned to `train`.
- **Official splits honored by default:** Where a dataset publishes an official split (such as MIMIC-CXR-JPG `mimic-cxr-2.0.0-split.csv.gz` in `mimic_iv`, fetched by [`datasets/mimic_iv/1_download.py`](datasets/mimic_iv/1_download.py)), MulBio applies it verbatim and partitions only the remaining subjects by `data.ratios`. Each split file records its `split_source` and raises an error on mismatch rather than silently reusing a stale split. Set `"data": {"use_official_split": false}` to force a local hash split.
- **Multi-cohort pooling:** Configs accept either `"dataset": "auto"` (discovers all tensorized cohorts with the requested modality on disk) or an explicit list such as `["adni", "oasis", "abide", "openneuro"]`.

### Evaluation & scientific controls

Every benchmark run in [`src/mulbio/eval/benchmarks.py`](src/mulbio/eval/benchmarks.py) and [`src/mulbio/eval/clinical.py`](src/mulbio/eval/clinical.py) includes built-in sanity checks on held-out test subjects:

- **Sanity controls:** `random_encoder_control` compares trained weights against an identically structured, freshly initialized random network on the exact same split and ridge probe; `unimodal_ablation` tests whether `z_fused` actually beats its strongest individual input modality on cross-modal factors.
- **Stage 2 anti-collapse ([`FusionObjective`](src/mulbio/models/fusion_objective.py)):** Pure temporal smoothness (`rollout(z, 0) == z`) can be trivially satisfied by a constant vector. Pairing temporal rollout with per-modality latent reconstruction heads and a VICReg variance/covariance floor prevents Stage 2 from washing out encoder signal.
- **3D imaging resolution:** `ImagingLatentCVAE` defaults to `base_grid=128` ($1.5\text{ mm/voxel}$ over a $192\text{ mm}$ FOV, matching Tier-3 ETL) and warns whenever downsampling is requested; for sharp 3D synthesis beyond pixel-MSE VAEs, Stage 3 also includes [`spatial_autoencoder.py`](src/mulbio/models/spatial_autoencoder.py) and [`spatial_flow_decoder.py`](src/mulbio/models/spatial_flow_decoder.py).
- **Choosing which latent to probe:** Across controlled probes, `z_fused` wins on factors split across multiple modalities (such as systemic inflammation across labs + notes), whereas single-modality trunks remain stronger for purely modality-specific signals (such as polygenic scores from `gen` alone). Probe the modality trunk for unimodal readouts and `z_fused` for multimodal state.
- **Baseline provenance tiers:** Every comparison baseline is tagged as `TIER_ANALYTIC`, `TIER_SAME_SPLIT`, `TIER_EXTERNAL`, or `TIER_LITERATURE` (which requires a citation string and renders with a dashed *published* marker on the leaderboard so literature numbers are never confused with same-split measurements).

---

## Deployment & development

### Local development & CI checks

```bash
pip install -e ".[dev,api,pages]"

pytest                                                  # unit & integration tests
ruff check src/ tests/ cloud_api/                       # linter
mypy src/mulbio                                         # static type checks
mkdocs serve                                            # preview API docs locally
python3 scripts/build_pages_assets.py --validate-only   # verify web/data/ manifests & figures
```

CI runs Ruff, Mypy and the full test suite on every push and pull request.

### GitHub Pages leaderboard

Pushes to `main` touching `web/`, `src/`, `docs/`, `mkdocs.yml`, or the build scripts trigger [`publish-pages.yaml`](.github/workflows/publish-pages.yaml), publishing the [landing portal](https://mleming.github.io/mulbio/), [experiments dashboard](https://mleming.github.io/mulbio/experiments/), and [API docs](https://mleming.github.io/mulbio/api/). Live MLflow metrics are layered in at deploy time by [`scripts/export_mlflow_public.py`](scripts/export_mlflow_public.py) when `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, and `MLFLOW_TRACKING_PASSWORD` are configured in repository Actions secrets.

Every figure is exported simultaneously as `.svg` (web display), `.png` (slides/tooling), and `.pdf` (vector for LaTeX papers). To publish or update named model runs in the multi-model comparison tabs (`web/data/models.json`):

```bash
python3 scripts/build_pages_assets.py --results results/baseline --model-id baseline --model-label "Baseline (d=128)" --make-default
python3 scripts/build_pages_assets.py --validate-only
```

### Cloud Run inference API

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

Paste the deployed `https://mulbio-api-xxxxx.a.run.app` URL into [`web/index.html`](web/index.html) or the endpoint field in the web UI.

## Supporting MulBio

MulBio is free, open-source software under Apache 2.0. If you find the codebase useful, you can optionally support ongoing open-source software maintenance and documentation via [GitHub Sponsors](https://github.com/sponsors/mleming). Donations are strictly voluntary — no features, checkpoints, or datasets are paywalled.

## License

[Apache-2.0](LICENSE). Distributes source code and model weights only — see [`datasets/README.md`](datasets/README.md) for dataset access and governance.
