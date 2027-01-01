# MulBio Utility & Inspection Scripts (`scripts/`)

Interactive terminal launchers, data viewers, and offline enrichment utilities for the MulBio multimodal clinical + genomic JEPA repository. All interactive tools use Python's built-in `curses` and ANSI terminal rendering so they work natively over headless SSH sessions (`ml-training-vm`) without requiring X11 forwarding.

Training itself is not here: it lives in the package as `mulbio-train` (`python -m mulbio.training.trainer`). These are the things around it.

| Script | What it is for | Section |
| :--- | :--- | :--- |
| `submit_job.py` | Launch and track detached pipeline and training jobs | [1](#1-mulbio-submit-scriptssubmit_jobpy-detached-nohup-job-launcher-live-tracker) |
| `mulbio-view im` | Look at a volume or radiograph in the terminal | [2](#2-mulbio-view-im-in-shell-gui-medical-image-slice-viewer) |
| `mulbio-view gen` | Browse VCFs, LD windows and live JEPA views | [3](#3-mulbio-view-gen-vcf-ld-window-live-set-bpe-jepa-view-explorer) |
| `upload_hf.py` | Audit and publish checkpoints to the Hugging Face Hub | [4](#4-upload_hfpy-hugging-face-hub-model-publisher-pre-flight-auditor) |
| `annotate_variants.py` | Fill the per-variant functional slot the rare-variant stream reads | [5](#5-annotate_variantspy-the-per-variant-functional-slot) |
| `probe_genomic_streams.py` | Measure which genomic input stream actually carries signal | [6](#6-probe_genomic_streamspy-which-stream-carries-the-signal) |
| `measure_stage_a.py` | Decide whether a spatial latent is worth a diffusion head | [7](#7-measure_stage_apy-the-stage-a-gate) |
| `train_spatial_flow.py` | Train the spatial autoencoder and rectified-flow stages | [8](#8-train_spatial_flowpy-stage-3a-3b-trainer) |
| `train_text_decoder.py` | Train the latent-to-text decoder on real notes | [9](#9-train_text_decoderpy-latent-to-text-decoder) |
| `run_stage4_eval.py` | Run the evaluation batteries on held-out data | [10](#10-run_stage4_evalpy-stage-4-evaluation-batteries) |
| `run_leaderboard_eval.py` | Score a frozen checkpoint on the leaderboard tasks | [11](#11-run_leaderboard_evalpy-two-stage-leaderboard-runner) |
| `run_ablation.py` | Controlled ablations against known generative factors | [12](#12-run_ablationpy-controlled-ablations-on-a-simulated-cohort) |
| `build_pages_assets.py` | Render the GitHub Pages data root | [13](#13-build_pages_assetspy-github-pages-data-root) |
| `export_mlflow_public.py` | Export a DUA-safe MLflow run feed for the site | [14](#14-export_mlflow_publicpy-sanitized-mlflow-feed) |

---

## 1. `mulbio-submit` (`scripts/submit_job.py`) — Detached `nohup` Job Launcher & Live Tracker

Arrow-key TUI for launching detached background preprocessing, tensorization, and JEPA training jobs while tracking which previously submitted jobs are still running.

### Basic Usage

```bash
# Run from anywhere once scripts/ is on your PATH (or `python3 scripts/mulbio-submit` (`scripts/submit_job.py`))
submit_job.py
```

### Key Capabilities

* **Live Submitted-Job Tracking:** Reconciles `logs/jobs_history.jsonl` against active OS process groups (`PGID`), showing `RUNNING` (with aggregated CPU% and RSS RAM across child `python3`/`pigz` workers), `DONE (code=0)`, `OOM/SIGKILL (137)`, or `FAILED`.
* **Chained Submissions:** Supports running `2_preprocess.py`, `3_tensorize.py`, or chained `2_preprocess && 3_tensorize` runs in a single submission.
* **Standardized Logs:** Streams unbuffered output to `logs/<target>_<stage>_<YYYYMMDD_HHMMSS>.log` and updates `logs/<target>_<stage>_latest.log`.

---

## 2. `mulbio-view im` — In-Shell & GUI Medical Image Slice Viewer

Interactive 2D/3D medical image explorer supporting NIfTI (`.nii`, `.nii.gz`), MulBio Tier-3 PyTorch tensors (`.pt`), DICOM files or slice directories (`.dcm`), 2D radiographs (`.jpg`, `.png`), and NumPy arrays (`.npy`, `.npz`).

### Basic Usage

```bash
# View a Tier-3 resampled 3D MRI tensor directly inside the SSH terminal
mulbio-view im data/adni/3_tensor/002_S_0413/im/brain/*.pt

# View a raw NIfTI scan or a directory of DICOM slices
mulbio-view im data/adni/2_preprocessed/002_S_0413/im/brain/2006-05-02_d+00000_MPRAGE.nii.gz
mulbio-view im data/adni/1_raw/002_S_0413/MPRAGE_dir/

# Overlay two aligned grayscale scans into Red/Green channels
mulbio-view im baseline.nii.gz followup.nii.gz --rg

# View a 2D MIMIC-CXR radiograph (or add --gui on a local desktop with a display)
mulbio-view im cxr_scan.jpg
mulbio-view im scan.nii.gz --gui
```

### Controls

| Key | Action |
| :--- | :--- |
| `Up` / `Down` (or `k` / `j`) | Step +1 / -1 slice |
| `PgUp` / `PgDn` (or `K` / `J`) | Jump +10 / -10 slices |
| `Left` (or `a`) | Cycle anatomical axis (Axial / Coronal / Sagittal) |
| `Right` (or `r`) | Rotate slice 90 degrees clockwise |
| `c` | Cycle contrast window (`Auto 1-99%`, `Full Min-Max`, `Tight 5-95%`) |
| `i` | Invert pixel intensities |
| `q` / `Esc` | Quit viewer |

---

## 3. `mulbio-view gen` — VCF, LD-Window & Live Set-BPE JEPA View Explorer

Interactive TUI for inspecting genomic variants across Tier-1 raw VCFs (`.vcf.gz` / `.vcf`), Tier-2 sparse calls (`static_variants.npz`), and Tier-3 tensors (`static_gen.pt`), including live Student vs. EMA Teacher Set-BPE haplotype re-rolling.

### Basic Usage

```bash
# Browse a Tier-3 subject's 50 kb LD windows and re-roll Student/Teacher JEPA views
mulbio-view gen data/1000_genomes/3_tensor/HG00096

# Inspect a Tier-2 sparse variant archive
mulbio-view gen data/1000_genomes/2_preprocessed/HG00096/gen/static_variants.npz

# Inspect a specific sample and locus (e.g., APOE on chr19) inside a multi-sample VCF
mulbio-view gen data/1000_genomes/1_raw/ALL.chr19.vcf.gz \
  --sample HG00096 \
  --region chr19:44850000-44950000

# Print a non-interactive chromosome sparkline + densest-window snapshot to stdout
mulbio-view gen data/1000_genomes/3_tensor/HG00096 --summary
```

### Controls

| Key | Action |
| :--- | :--- |
| `Up` / `Down` (or `k` / `j`) | Previous / Next occupied 50 kb LD window |
| `PgUp` / `PgDn` (or `K` / `J`) | Jump -10 / +10 windows |
| `Left` / `Right` (or `h` / `l`) | Jump to previous / next chromosome |
| `Space` (or `r`) | Re-roll stochastic Online Student & EMA Teacher views |
| `[` / `]` | Decrease / Increase Student Set-BPE merge dropout (`p_split` +/- 0.05) |
| `-` / `=` | Decrease / Increase Student NTv3 demotion rate (`p_ntv3` +/- 0.05) |
| `n` | Toggle simulated NTv3 variant shattering (for Phase-1 unscored runs) |
| `g` (or `/`) | Jump to genomic coordinate (e.g., `chr19:44908684`) |
| `s` | Cycle sample column (multi-sample raw `.vcf.gz` files) |
| `q` / `Esc` | Quit explorer |

---

## 4. `upload_hf.py` — Hugging Face Hub Model Publisher & Pre-Flight Auditor

Split-pane `curses` TUI and CLI publisher for packaging and uploading trained MulBio Stage 1–3 checkpoints to Hugging Face Hub (`mulbio/*` or your personal/org namespace).

### Basic Usage

```bash
# Launch interactive split-pane Curses TUI over SSH
python3 scripts/upload_hf.py

# Print discovered checkpoints, inferred architectures, RMS sparklines & audit verdicts
python3 scripts/upload_hf.py --list

# Stage zero-pickle `.safetensors` + sanitized `config.json` + Model Card locally
python3 scripts/upload_hf.py --stage-only --namespace mleming

# Non-interactive private upload to Hugging Face Hub
python3 scripts/upload_hf.py --push --private --namespace mulbio
```

### Controls

| Key | Action |
| :--- | :--- |
| `Up` / `Down` (or `k` / `j`) | Move cursor across discovered checkpoints |
| `Space` / `a` / `n` | Toggle selection `[x]` / Select all publishable / Clear selection |
| `Tab` (or `1` / `2` / `3`) | Switch Inspector pane (`1:Tensor X-Ray`, `2:DUA/UKB Audit`, `3:Model Card`) |
| `[` / `]` | Scroll right-hand inspector pane up / down |
| `o` / `r` | Change Hugging Face namespace/org (`mulbio`, username) / Custom repo slug |
| `v` / `p` / `b` / `m` | Toggle `PRIVATE` vs `PUBLIC` / Toggle Pull Request mode / Edit branch / Commit msg |
| `e` / `R` | Show/hide intermediate `model_epoch_*` snapshots / Rescan `checkpoints/` |
| `t` | Enter masked Hugging Face write token (optionally save to `~/.config/mulbio/secrets.env` at `0600`) |
| `d` | Dry-run stage upload-ready bundles under `dist/hf_staging/` |
| `u` (or `Enter`) | Confirm & upload selected models to Hugging Face Hub (logged to `logs/hf_uploads.jsonl`) |
| `q` / `Esc` | Quit publisher |

---

## 5. `annotate_variants.py` — the per-variant functional slot

Fills `data/<dataset>/2_preprocessed/ntv3_deltas.pt`, the `{allele_hash: vector}` mapping `3_tensorize.py` attaches to the compiled grammar.

**Why it matters.** The genomic trunk gives a variant seen often enough a learned token id and routes a rarer one to the ID-free stream, to be carried by a functional vector instead. That stream is `rare_set_token + ntv3_proj(delta)`, and `ntv3_proj` opens with a LayerNorm — so a zero delta yields the layer's own bias, the same constant for every variant. Without this file every rare variant in the cohort shares one embedding and the ID-free stream carries no per-variant information at all.

**What it reads.** Coordinate-sorted annotation tables other people have already computed — CADD, conservation, VEP consequence, allele frequency — matched against `unique_variants.tsv.gz` on the full allele, never on position alone. CADD has a shorthand (`--cadd`); anything else is described in a small JSON spec (`--spec`). Run `--help` for the format.

```bash
python3 scripts/annotate_variants.py --dataset adni \
    --build GRCh38 --cadd /refs/whole_genome_SNVs.tsv.gz
```

**Guards worth knowing about.** Annotation tables are genome-build specific and a mismatch produces plausible, wrong scores rather than an error, so the run refuses to write when a source matches implausibly little of the catalog (`--min-hit-rate`, override with `--allow-low-hit-rate`). Each catalog row's `allele_hash` is recomputed and checked, since that hash is the only key tying this table to what the trunk reads. Every source contributes an explicit presence dimension, so a variant whose annotations are genuinely near zero stays distinguishable from one that was never looked up — the trunk tests `deltas.abs().amax() > 1e-6`.

A sidecar `ntv3_deltas.json` records the build, the feature names, per-source hit rates and the scaling statistics. It is written beside the tensor rather than inside it: the grammar compiler reads `k_dim` from the first value of the mapping, so a metadata entry sharing that dict would be read as a variant's feature vector.

**On NTv3 itself.** The file keeps its name for compatibility with the loader. Model-derived deltas ($\Delta f(v) = \text{NTv3}(S_{\text{alt}}) - \text{NTv3}(S_{\text{ref}})$) would fill the same slot, but need a reference genome and two forward passes per variant, and the variants that most need a vector are the rare, cohort-specific ones that cannot be amortised across cohorts. Annotation tables are precomputed genome-wide and cost a lookup. Measure with `probe_genomic_streams.py` before paying for inference.

---

## 6. `probe_genomic_streams.py` — which stream carries the signal

The genomic trunk sums three per-element channels — Set-BPE token ids, NTv3 functional deltas and dosage — plus a fourth implicit one, set occupancy. This asks which of them the pooled embedding actually depends on, by planting a signal in one channel at a time and measuring what survives to the output.

```bash
python3 scripts/probe_genomic_streams.py --steps 200 --seeds 3
```

**Why it matters.** It is the measurement to run before paying for model-derived deltas, and the one that showed a zeroed functional vector collapses every rare variant onto a single point — maximum pairwise distance across four distinct rare variants of `0.000e+00`, against `1.112` with real deltas.

---

## 7. `measure_stage_a.py` — the Stage-A gate

Answers one question before any diffusion work starts: is a spatial latent worth building a head on? `ImagingLatentCVAE` compresses a volume to a vector — 288 numbers at the defaults, 7,282:1 at 128³ — and a head built on that cannot recover spatial detail no matter how good the sampler is.

```bash
python3 scripts/measure_stage_a.py --grid 64 --steps 2000 --min-psnr 22 --min-retention 0.6
```

`--min-psnr` and `--min-retention` are the gate: the script reports pass or fail against them rather than leaving the judgement to a plot.

---

## 8. `train_spatial_flow.py` — Stage-3A / 3B trainer

Config-driven trainer for the spatial autoencoder with its sharpness gate (3A) and the rectified-flow model on top of it (3B).

```bash
python3 scripts/train_spatial_flow.py --stage 3a --config configs/pipeline/stage3a_spatial_ae.json
python3 scripts/train_spatial_flow.py --stage 3b --config configs/pipeline/stage3b_rectified_flow.json
```

`--allow-synthetic-smoke` runs the stage on generated data for a wiring check; leave it off for anything whose numbers you intend to report.

---

## 9. `train_text_decoder.py` — latent to text decoder

The step between a latent and a note. `TextEmbeddingLatentCVAE` decodes a latent to a text *embedding*, and an embedding is not text; this trains the decoder that closes that gap on real Tier-3 clinical notes.

```bash
python3 scripts/train_text_decoder.py --head-ckpt checkpoints/ehr_txt.pt \
    --cohorts mimic_iv --epochs 10
```

---

## 10. `run_stage4_eval.py` — Stage-4 evaluation batteries

Loads trained checkpoints and the real Tier-3 test sets, runs every battery the available data can support, and writes one results folder. Batteries whose data is absent are skipped rather than silently scored on substitutes.

```bash
python3 scripts/run_stage4_eval.py --head-ckpts checkpoints/ \
    --fusion-ckpt checkpoints/fusion.pt --cohorts mimic_iv,eicu
```

The results folder is what `build_pages_assets.py` renders, so the two are meant to run in that order.

---

## 11. `run_leaderboard_eval.py` — two-stage leaderboard runner

Freezes every JEPA parameter in a trained checkpoint, then scores the leaderboard tasks on top of it — longitudinal latent prediction against a persistence baseline, direction cosine, and future reconstruction.

```bash
python3 scripts/run_leaderboard_eval.py --config configs/stage1_im_brain_auto.json \
    --checkpoint checkpoints/im.pt --out-json results/leaderboard.json
```

Freezing is the point: a number that moved because the trunk kept training is not a leaderboard number.

---

## 12. `run_ablation.py` — controlled ablations on a simulated cohort

The instrument real data cannot replace. Asking whether fusion preserves the genomic signal needs a quantity to score against, and no real cohort publishes its generative factors; this one does, because it made them.

```bash
python3 scripts/run_ablation.py --name fusion_retains_genomic --n 512 --seed 42
```

`--allow-simulated-ckpts` exists because checkpoints trained on simulated data are refused by default — provenance is stamped at save time precisely so a simulated run cannot be reported as a real one.

---

## 13. `build_pages_assets.py` — GitHub Pages data root

Deterministically renders `web/data/`: one `metrics.json` plus a small set of figures per pipeline stage, indexed by a single `manifest.json`. Everything it writes is derived from a results folder, so the site never holds a number that no run produced.

```bash
python3 scripts/build_pages_assets.py --results results/ --out web/data
python3 scripts/build_pages_assets.py --validate-only   # what CI runs
```

`--validate-only` checks the existing tree without rewriting it, which is how the publish workflow fails fast on a malformed manifest.

---

## 14. `export_mlflow_public.py` — sanitized MLflow feed

Queries the authenticated Cloud Run MLflow server and writes a DUA-safe static JSON payload for the site (`web/data/runs.json`). This feed is *enrichment*: the published site renders from the committed assets, so a failed or empty export degrades the page rather than breaking it.

```bash
python3 scripts/export_mlflow_public.py --out web/data/runs.json --allow-empty
```

`--allow-empty` is what the workflow passes, so a site build does not fail when the tracking server is unreachable.

---

## Adding `scripts/` to Your `PATH`

Run the following once from the repository root (`~/mulbio`) so these utilities can be called directly from any folder:

```bash
chmod +x scripts/*.py
RC_FILE="${HOME}/.$(basename "${SHELL}")rc"
SCRIPTS_PATH="$(cd scripts && pwd)"
grep -qxF "export PATH=\"${SCRIPTS_PATH}:\$PATH\"" "$RC_FILE" 2>/dev/null || \
  echo "export PATH=\"${SCRIPTS_PATH}:\$PATH\"" >> "$RC_FILE"
export PATH="${SCRIPTS_PATH}:$PATH"
```

- `fit_procrustes_rotations.py` — Stage 1.5: scan Tier-3 cohorts for multi-modal
  subjects and fit Generalized Orthogonal Procrustes rotations across the frozen
  Stage-1 JEPA trunks, writing `procrustes_rotations.pt`. `load_models` picks that
  file up automatically when it sits beside the Stage-1 weights.
- `publish_cadd_to_hf.py` — Download CADD v1.7 GRCh38 whole-genome SNVs, shard by chromosome (`bgzip/chr<C>.tsv.gz` + `.tbi`), and upload to a Hugging Face Dataset repo.

### `fit_procrustes_rotations.py`

Stage 1.5 helper that scans Tier-3 cohort directories for multi-modal subjects, encodes them with frozen Stage-1 JEPA trunks, and fits Generalized Orthogonal Procrustes rotations (`procrustes_rotations.pt`) before Stage-2 fusion.
