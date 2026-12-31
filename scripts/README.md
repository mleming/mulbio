# MulBio Utility & Inspection Scripts (`scripts/`)

Interactive terminal launchers, data viewers, and offline enrichment utilities for the MulBio multimodal clinical + genomic JEPA repository. All interactive tools use Python's built-in `curses` and ANSI terminal rendering so they work natively over headless SSH sessions (`ml-training-vm`) without requiring X11 forwarding.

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

## 2. `view_medical.py` — In-Shell & GUI Medical Image Slice Viewer

Interactive 2D/3D medical image explorer supporting NIfTI (`.nii`, `.nii.gz`), MulBio Tier-3 PyTorch tensors (`.pt`), DICOM files or slice directories (`.dcm`), 2D radiographs (`.jpg`, `.png`), and NumPy arrays (`.npy`, `.npz`).

### Basic Usage

```bash
# View a Tier-3 resampled 3D MRI tensor directly inside the SSH terminal
view_medical.py data/adni/3_tensor/002_S_0413/im/brain/*.pt

# View a raw NIfTI scan or a directory of DICOM slices
view_medical.py data/adni/2_preprocessed/002_S_0413/im/brain/2006-05-02_d+00000_MPRAGE.nii.gz
view_medical.py data/adni/1_raw/002_S_0413/MPRAGE_dir/

# Overlay two aligned grayscale scans into Red/Green channels
view_medical.py baseline.nii.gz followup.nii.gz --rg

# View a 2D MIMIC-CXR radiograph (or add --gui on a local desktop with a display)
view_medical.py cxr_scan.jpg
view_medical.py scan.nii.gz --gui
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

## 3. `view_genomics.py` — VCF, LD-Window & Live Set-BPE JEPA View Explorer

Interactive TUI for inspecting genomic variants across Tier-1 raw VCFs (`.vcf.gz` / `.vcf`), Tier-2 sparse calls (`static_variants.npz`), and Tier-3 tensors (`static_gen.pt`), including live Student vs. EMA Teacher Set-BPE haplotype re-rolling.

### Basic Usage

```bash
# Browse a Tier-3 subject's 50 kb LD windows and re-roll Student/Teacher JEPA views
view_genomics.py data/1000_genomes/3_tensor/HG00096

# Inspect a Tier-2 sparse variant archive
view_genomics.py data/1000_genomes/2_preprocessed/HG00096/gen/static_variants.npz

# Inspect a specific sample and locus (e.g., APOE on chr19) inside a multi-sample VCF
view_genomics.py data/1000_genomes/1_raw/ALL.chr19.vcf.gz \
  --sample HG00096 \
  --region chr19:44850000-44950000

# Print a non-interactive chromosome sparkline + densest-window snapshot to stdout
view_genomics.py data/1000_genomes/3_tensor/HG00096 --summary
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