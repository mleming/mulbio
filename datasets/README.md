# MulBio Datasets (`datasets/`)

Cohort-specific acquisition, harmonization, and tensorization pipelines live under
`datasets/<cohort>/`, deliberately decoupled from the core `src/mulbio/` modeling package.

The contract between the two is narrow and worth stating up front: **ETL writes Tier-3
`.pt` files and `subject_timeline.json`; the model package reads nothing else.** Any cohort
that honours the layout and payload keys below can be trained on without touching
`src/mulbio/`.

> \[!IMPORTANT\]
> **Data governance.** MulBio distributes source code and model weights only. No raw patient
> records or credentialed DUA datasets are hosted in this repository, bundled into the pip package,
> or served by the web demo. Request access from each custodian directly. Portal-gated cohorts such
> as ADNI require credentials before `1_download.py` can fetch anything.

### Synthetic Data Disclosure

All example inputs and evaluation artifacts committed to this repository (`web/data/`,
`web/samples/demo_patient.json`, and test fixtures under `tests/`) are purely synthetic.

1. **Generation method:** Synthetic cohorts are generated purely from mathematical simulation
   (random Gaussian factors, synthetic geometric 3D phantoms, and planted linear relationships)
   using alphanumeric identifiers (`SYN00000` to `SYN00479`).

2. **Purpose:** These synthetic artifacts exist solely to power automated CI testing, quick-start
   demos, and the static GitHub Pages documentation site without requiring access to controlled
   cohorts.

3. **Code:** The exact generation methodology is open-source and reproducible via
   [`scripts/build_pages_assets.py`](../scripts/build_pages_assets.py) and
   [`tests/conftest.py`](../tests/conftest.py).

4. **No participant data:** No individual-level UK Biobank data (or any other controlled-access
   participant-level clinical or genomic data) was used to generate, calibrate, or derive any
   synthetic data committed to this repository.

## 1. The Three-Tier Contract

Each cohort separates raw acquisition, inspectable scientific preprocessing, and tensor
compilation into three independently resumable stages:

```
1_download.py  ──>  1_raw/            untouched upstream bytes
2_preprocess.py ─>  2_preprocessed/   open, inspectable scientific formats
3_tensorize.py ──>  3_tensor/         weights_only-safe PyTorch payloads

```

| Stage | Script | Writes | Format philosophy | 
| ----- | ----- | ----- | ----- | 
| **1** | `1_download.py` | `1_raw/` | Mirror upstream archives byte-for-byte. Validate framing and checksums; never reshape. Credentials stay outside the repo (`~/.netrc`, or `~/.config/mulbio/secrets.env` at mode `0600`). | 
| **2** | `2_preprocess.py` | `2_preprocessed/<subject_id>/` | Harmonize into formats a scientist can open and audit without PyTorch: `.nii.gz`, `.jpg`, `.npz`, `.csv`, `.parquet`, `.json`. Establishes `t0` and writes `subject_timeline.json`. | 
| **3** | `3_tensorize.py` | `3_tensor/<subject_id>/` | Compile into `.pt` dictionaries loadable under `torch.load(..., weights_only=True)`. Fixed shapes, model-ready dtypes. | 

Each stage is idempotent and restartable: re-running skips subjects whose outputs already
exist unless `--overwrite` is passed.

Why Tier 2 exists at all: it is the only tier where a clinician or imaging scientist can
inspect the data in native tools. Collapsing stages 2 and 3 would make every preprocessing
decision invisible inside a tensor blob.

## 2. Directory Layout

```
datasets/<cohort>/
├── 1_download.py                    # Present (possibly a stub) for every cohort — see §7
├── 2_preprocess.py
├── 3_tensorize.py
│
├── 1_raw/                           # Upstream mirror, untouched
│
├── 2_preprocessed/
│   ├── <subject_id>/
│   │   ├── subject_timeline.json    # Temporal anchor + covariates — see §3
│   │   ├── im/
│   │   │   └── <body_part>/         # brain, head_neck, chest, cardiac, abdomen, pelvis,
│   │   │       └── *.nii.gz         # spine, msk, breast, retina, whole_body
│   │   ├── ehr_tab/                 # static.npz, visits.npz, or *.csv
│   │   ├── ehr_txt/                 # *.json (cleaned notes + metadata)
│   │   └── gen/
│   │       └── static_variants.npz
│   │
│   ├── ehr_tab_schema.json          # Cohort-level: column/unit schema
│   ├── ehr_tab_feature_spec.json    # Cohort-level: resolved feature set
│   ├── gen_haplotype_grammar.json   # Cohort-level: fitted Set-BPE grammar
│   ├── unique_variants.tsv.gz       # Cohort-level: variant dictionary
│   └── ntv3_deltas.pt               # Cohort-level: optional NTv3 embedding deltas
│
└── 3_tensor/
    ├── <subject_id>/
    │   ├── subject_timeline.json    # Propagated from Tier 2
    │   ├── im/<body_part>/<stamp>.pt
    │   ├── ehr_tab/static_ehr_tab.pt, <stamp>.pt
    │   ├── ehr_txt/<stamp>.pt
    │   └── gen/static_gen.pt
    │
    ├── manifest.parquet                  # Cohort-level: fast subject/event index
    ├── ehr_tab_scaler.pt                 # Cohort-level: train-only normalization
    ├── ehr_tab_train_stats.pt            # Cohort-level: train-only statistics
    ├── gen_grammar_compiled.pt           # Cohort-level: runtime merge table
    ├── preprocessing_fit_manifest.json   # Cohort-level: leak guard — see §5
    └── splits_seed<N>.json               # Cohort-level: frozen subject splits — see §5

```

Anything at the root of a tier (rather than under `<subject_id>/`) is **cohort-level
state**, usually something fitted across subjects. Those files are the reason §5 exists.

### Anatomical subfolders under `im/<body_part>/`

Imaging is partitioned by anatomy at Tiers 2 and 3 so that multi-organ cohorts keep
distinct spatial grids apart, and so JEPA never pairs a chest radiograph with a brain MRI
as two views of the same visit. The canonical regions are:

`brain` · `head_neck` · `chest` · `cardiac` · `abdomen` · `pelvis` · `spine` · `msk` ·
`breast` · `retina` · `whole_body`

Training configs select all imaging (`"modalities": ["im"]`) or one anatomy
(`"modalities": ["im/brain"]`).

## 3. The Temporal Contract

The world model is trained on `(context, target, Δt)` triples, so every event must carry a
signed offset from a per-subject origin. That origin is `t0`.

### `subject_timeline.json`

Written at Tier 2, propagated to Tier 3, one per subject:

```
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

| Field | Role | 
| ----- | ----- | 
| `t0_iso` | The subject's temporal origin. All filename offsets are measured from here. | 
| `t0_source` | Provenance of the anchor, so a synthetic placeholder is never mistaken for a real encounter date. | 
| `date_shift_note` | Records cohort-level date shifting (MIMIC and eICU both shift dates for de-identification). | 
| `modalities_present` | Merged across stages; what the subject actually contributes. | 
| `static_covariates` | Time-invariant attributes consumed by the conditioned decoders. | 
| `censoring` | Right-censoring fields consumed by `CensoredSurvivalHead`. | 

`t0` is resolved by *merge*, not by overwrite. When a later stage discovers an earlier
dated event, `upsert_subject_timeline` rebases `t0` and renames existing temporally
prefixed files to match. Germline-only subjects get a static placeholder anchor which the
first real dated event replaces.

### Filename convention

```
<YYYY-MM-DD[THHMM]>_d+<NNNNN>_<descriptor>.pt
         │              │          └─ series / stay / note identifier
         │              └─ zero-padded days from t0, so lexical sort == chronological sort
         └─ acquisition date; optional THHMM when the cohort has intra-day resolution

```

The `d+NNNNN` field is what makes a plain `sorted()` over a directory chronological. The
offset is also stored *inside* each payload as `days_from_t0`, so a renamed or relocated
file never silently loses its position in the timeline.

### Static vs episodic events

Genomics and baseline tabular records are time-invariant. They are written as
`static_<modality>.pt` and carry `"is_static": True` rather than a date prefix. The loader
treats them as available at every timepoint instead of assigning them a spurious date.

## 4. Tier-3 Payload Schema

Every Tier-3 `.pt` is a dict loadable with `weights_only=True`. Keys by modality:

### `im/<body_part>/<stamp>.pt`

| Key | Type | Notes | 
| ----- | ----- | ----- | 
| `volume` | `float16/32 [1, D, H, W]` | Foreground-normalized, resampled to the cohort's target shape. 2D radiographs are stored as `D=1`. | 
| `days_from_t0` | scalar | Offset from `t0`. | 
| `acq_date_iso` | `str` | Acquisition date. | 
| `body_part` | `str` | Canonical region; falls back to the directory name when absent. | 

### `ehr_tab/*.pt`

| Key | Type | Notes | 
| ----- | ----- | ----- | 
| `values` | `float [T_bins, F]` | Binned trajectory. | 
| `obs_mask` | `bool [T_bins, F]` | **Observed vs imputed.** Missingness in clinical data is informative; the mask is not optional. | 
| `feature_names` | `list[str]` | Column order, so a checkpoint can be audited against its schema. | 
| `days_from_t0`, `acq_date_iso` |  | As above. | 

### `ehr_txt/*.pt`

| Key | Type | Notes | 
| ----- | ----- | ----- | 
| `input_ids` | `long [L]` | Pre-tokenized at Tier 3; raw note text never reaches Tier 3. | 
| `attention_mask` | `long [L]` |  | 
| `days_from_t0`, `acq_date_iso` |  | As above. | 

### `gen/static_gen.pt`

Genomics uses a chromosome-partitioned Set-BPE representation that separates common
variants (tokenized against the fitted grammar) from rare ones (kept positionally):

| Key | Type | Notes | 
| ----- | ----- | ----- | 
| `is_static` | `bool` | Always `True`. | 
| `window_bp` | `int` | Genomic window width (50 kb default). | 
| `common_window_ids`, `common_positions`, `common_base_token_ids`, `common_dosages` |  | Grammar-tokenized common variants. | 
| `rare_window_ids`, `rare_positions`, `rare_dosages` |  | Rare variants, untokenized. | 
| `positions`, `dosages` | `[seq_len]` | Dense fallback view for models that do not consume the sparse form. | 

Decoding `common_base_token_ids` requires the cohort-level `gen_grammar_compiled.pt`. A
genomic tensor is **not** self-describing — it is meaningful only alongside the grammar it
was built against.

## 5. Fitted Artifacts and Split Integrity

Several Tier-2 and Tier-3 artifacts are *fitted across subjects*: the tabular scaler, the
tabular train statistics, and the Set-BPE genomic grammar. Each one is a channel through
which held-out information can reach the training set.

The guard is `preprocessing_fit_manifest.json`, written at the root of `3_tensor/`. It
records exactly which subjects contributed to each fitted artifact. `build_stratified_subject_splits`
reads it and **pins every listed subject to the train split**, raising if any of them would
otherwise land in validation or test. If pinning forces a departure from the requested
ratios, it warns rather than silently changing them.

```
preprocessing_fit_manifest.json   ──>  subjects that touched a fitted artifact
                                        │
                                        ▼
splits_seed<N>.json               ──>  those subjects forced into `train`

```

Splits themselves are deterministic and content-addressed: subjects are ordered by
`sha256(f"{seed}:{dataset}:{sid}")` and allocated per stratum by largest remainder, so the
same seed yields the same split regardless of filesystem ordering or subject count.
`splits_seed<N>.json` records the dataset, seed, and ratios it was generated under, and
loading refuses a file whose parameters disagree with the caller's — or one whose
assignments are empty.

**If you add a stage that fits anything across subjects, register its subjects in the fit
manifest.** That is the whole mechanism; nothing else detects the leak.

## 6. Cohort Matrix

Large unimodal corpora sharpen individual trunks; **multi-modality bridge cohorts** are what train
the `SharedLatentSpace` adapters and cross-modal translators. Counts and sizes are approximate and
vary with release version and selected derivatives.

### Access Level Key

| Icon | Level | Meaning | 
| ----- | ----- | ----- | 
| 🟢 | **Level 1** | **Open & automated.** Downloadable openly by anyone automatically — no login, training, or DUA required. | 
| 🟡 | **Level 2** | **Gated / credentialed.** Requires free registration, ethics/CITI training, or DUA approval from the custodian. | 
| 🟠 | **Level 3** | **High-cost / enclave-restricted.** Requires a substantial access fee and/or institutional cloud workbench rather than direct bulk download (e.g. UK Biobank). | 
| 🔴 | **Level 4** | **Closed / proprietary.** Not open-source or publicly available to external researchers (none currently in this repo). | 

**Modality legend** — ✅ available · — not present. Italics mark a partial or derived subset rather than the full modality.

### Integrated cohorts

These have working ETL in this repository.

| Access | Cohort | `gen` | `im` | `ehr_tab` | `ehr_txt` | `1_download.py` | Subjects | Raw size | Upstream access & notes | ETL | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| 🟢 L1 | [**1000 Genomes (30x GRCh38)**](https://www.internationalgenome.org/data-portal/data-collection/30x-grch38) | ✅ | — | — | — | Functional | 3,202 (2,504 unrelated + 698 trio) | 70–90 GB phased chr1–22 `.vcf.gz` | Anonymous S3 from `s3://1000genomes` ([AWS Open Data](https://registry.opendata.aws/1000-genomes/), [IGSR](https://www.internationalgenome.org/) / [EBI FTP](http://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/)). Phased WGS VCFs plus population panels. | [`1000_genomes/`](1000_genomes) | 
| 🟢 L1 | [**OpenNeuro (BIDS)**](https://openneuro.org/) | — | ✅ (`im/<body_part>/`) | — | — | Functional | 55,000+ across 1,000+ datasets | 5–100+ GB per collection | Open CC0 anonymous S3 from `s3://openneuro.org` — public BIDS datasets by accession (`dsXXXXXX`). See default 7-study pack in [`openneuro/README.md`](openneuro/README.md). | [`openneuro/`](openneuro) | 
| 🟢 L1 | [**IXI Dataset**](https://brain-development.org/ixi-dataset/) | — | ✅ (`im/brain/`) | — | — | Functional | 581 healthy adults across 3 sites | 12–27 GB multi-contrast `.tar` | Open CC BY-SA 3.0 HTTP tarballs (`T1`, `T2`, `PD`, `MRA`, `DTI`) + `IXI.xls` from [Imperial mirror](http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/). | [`ixi/`](ixi) | 
| 🟢 L1 | [**HGDP (30x GRCh38)**](https://www.internationalgenome.org/data-portal/data-collection/hgdp) | ✅ | — | — | — | Functional | 929 across 54 populations (7 regions) | \~390 GB full chr1–22,X,Y `.vcf.gz` | Open GRCh38 WGS VCFs + 54-population metadata from [Sanger FTP](ftp://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/) ([IGSR HGDP](https://www.internationalgenome.org/data-portal/data-collection/hgdp)), with gnomAD v3.1.2 GCS/S3 fallback. | [`hgdp/`](hgdp) | 
| 🟢 L1 / 🟡 L2 | [**ABIDE-I & ABIDE-II**](https://fcon_1000.projects.nitrc.org/indi/abide/) | — | ✅ (`im/brain/`) | ✅ *phenotypic* | — | Functional *(ABIDE I)* | 2,226 across 20+ sites | 35–60 GB structural T1w | 🟢 Anonymous S3 from `s3://fcp-indi` ([ABIDE Preprocessed](http://preprocessed-connectomes-project.org/abide/download.html)); 🟡 ABIDE II and raw BIDS via [INDI / NITRC](https://fcon_1000.projects.nitrc.org/indi/abide/databases.html) or [LONI IDA](https://ida.loni.usc.edu/), placed manually. | [`abide/`](abide) | 
| 🟢 L1 / 🟡 L2 | [**OASIS**](https://sites.wustl.edu/oasisbrains/) | — | ✅ (`im/brain/`) | ✅ *CDR only* | — | Functional | \~2,000+ (1,378 OASIS-3; 663 OASIS-4) | 150–400+ GB structural MRI | 🟢 Open OASIS-1 / OASIS-2 tarballs from [OASIS Brains](https://sites.wustl.edu/oasisbrains/); 🟡 credentialed OASIS-3 / OASIS-4 XNAT REST pulls via DUA from [NITRC-IR](https://www.nitrc.org/ir/). | [`oasis/`](oasis) | 
| 🟡 L2 | [**ADNI**](https://adni.loni.usc.edu/data-samples/access-data/) | ✅ | ✅ (`im/brain/`) | ✅ | ✅ | **Stub** *(empty — see §7)* | 2,500–3,000+ longitudinal (ADNI-1/GO/2/3/4) | 250–500+ GB (\~295 GB structural MRI) | [ADNI Overview](https://adni.loni.usc.edu/data-samples/adni-data/) via [USC LONI IDA](https://ida.loni.usc.edu/). Approved DUA plus interactive web-cart export into `1_raw/`. | [`adni/`](adni) | 
| 🟡 L2 | [**MIMIC-IV v3.1**](https://physionet.org/content/mimiciv/) **+ [CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/) + [Note](https://physionet.org/content/mimic-iv-note/) + [ECG](https://physionet.org/content/mimic-iv-ecg/)** | — | ✅ (`im/chest/`) | ✅ | ✅ | Functional | \~365k patients; 65,379 w/ CXR (377,110 images) | 8–12 GB tables + 550–600 GB CXR-JPG | Credentialed PhysioNet mirror via `~/.netrc` (requires CITI training + DUA). Bounds the 550 GB image pull with `--cxr-max-images`, `--cxr-max-subjects`, `--cxr-partitions`, or `--cxr-metadata-only`. [MIMIC-IV-Echo](https://physionet.org/content/mimic-iv-echo/) not yet wired in. | [`mimic_iv/`](mimic_iv) | 
| 🟡 L2 | [**eICU-CRD v2.0**](https://physionet.org/content/eicu-crd/) | — | — | ✅ | — | Functional | \~139k patients, 200k+ ICU stays, 208 hospitals | 2.5–3.5 GB `.csv.gz` | Credentialed PhysioNet CITI + DUA, or 🟢 `--demo` for the open [Demo v2.0.1](https://physionet.org/content/eicu-crd-demo/). | [`eicu/`](eicu) | 
| 🟡 L2 | [**HiRID v1.1.1**](https://physionet.org/content/hirid/) | — | — | ✅ | — | Functional | 33,905 ICU admissions (Bern / Inselspital) | 7–14 GB Parquet / CSV `.tar.gz` | Credentialed PhysioNet CITI + DUA (`reference_data.tar.gz` + `raw_stage/` Parquet or CSV archives) via `~/.netrc` or `secrets.env`. | [`hirid/`](hirid) | 

`mimic_iv` is the only cohort spanning three modalities, which makes it the one that
exercises cross-modal alignment end-to-end. Chest radiographs stay as `.jpg` at Tier 2
(with `.json` sidecars carrying view position and CheXpert labels) and become `[1, 1, H, W]`
volumes at Tier 3.

### Candidate cohorts

Targeted for future ETL. Roles are what each would contribute, not what is implemented.

| Access | Cohort | `gen` | `im` | `ehr_tab` | `ehr_txt` | Access details | Subjects | Raw size | Role in MulBio | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| 🟢 L1 | [**MIMIC-IV Clinical Database Demo**](https://physionet.org/content/mimic-iv-demo/) | — | — | ✅ | — | **Open ODC-By, no login** | 100 patients, 275 admissions | 15–25 MB | The one cohort with no access barrier — CI fixtures and shareable tutorials | 
| 🟢 L1 | [**SGDP**](https://www.internationalgenome.org/data-portal/data-collection/sgdp) | ✅ | — | — | — | Open (IGSR / EBI / Harvard) | 300 across 142 populations | 10–25 GB phased WGS | High-diversity global panel complementing 1000 Genomes & HGDP | 
| 🟢 L1 | [**HGSVC**](https://www.internationalgenome.org/data-portal/data-collection/hgsvc3) | ✅ | — | — | — | Open (IGSR / [hgsvc.org](https://www.hgsvc.org/resources)) | 65–70 haplotype-resolved samples | 5–20 GB phased SV/indel VCFs | Haplotype-resolved structural variants overlapping 1000 Genomes | 
| 🟢 L1 | [**ClinVar**](https://www.ncbi.nlm.nih.gov/clinvar/) | ✅ *(annotation)* | — | — | — | Open (NCBI FTP) | 2.5M+ variant records | \~200 MB | Pathogenicity labels for rare-variant perturbations | 
| 🟢 L1 | [**gnomAD v4**](https://gnomad.broadinstitute.org/downloads) | ✅ *(annotation)* | — | — | — | Open (Broad / GCS / AWS) | 807,162 individuals | 450–600 GB | Population allele frequencies for rare-variant filtering and perturbations | 
| 🟢 L1 | [**NIH ChestX-ray14**](https://nihcc.app.box.com/v/ChestXray-NIHCC) | — | ✅ | — | — | Open (NIH / Box) | 30,805 patients (112k CXRs) | \~42 GB | Large-scale open chest radiograph pretraining and linear-probe benchmarks | 
| 🟢 L1 / 🟡 L2 | [**TCGA**](https://portal.gdc.cancer.gov/) ([TCIA](https://www.cancerimagingarchive.net/)) | ✅ | ✅ | ✅ | ✅ *path reports* | Open clinical/imaging; controlled germline (NCI GDC / dbGaP) | 11,000+ patients (3,000+ w/ scans) | 50–200 GB clinical to multi-TB imaging | Oncology genomics ↔ imaging ↔ survival bridge | 
| 🟢 L1 / 🟡 L2 | [**CPTAC**](https://proteomics.cancer.gov/programs/cptac) ([TCIA](https://www.cancerimagingarchive.net/)) | ✅ | ✅ | ✅ | ✅ *path reports* | Open clinical/imaging; controlled germline (NCI GDC / dbGaP) | 1,500+ patients (1,000+ w/ scans) | 50–200 GB+ | Proteogenomics ↔ imaging ↔ survival bridge complementing TCGA | 
| 🟡 L2 | [**CheXpert Plus**](https://aimi.stanford.edu/datasets/chexpert-plus) | — | ✅ | — | ✅ *reports* | Academic DUA (Stanford AIMI) | 64,540 patients (223k CXRs) | 11–440 GB | Large-scale radiograph ↔ radiology report synthesis probing | 
| 🟡 L2 | [**PadChest**](https://bimcv.cipf.es/bimcv-projects/padchest/) | — | ✅ | — | ✅ *reports* | Academic DUA (BIMCV) | 67,000 patients (160k CXRs) | \~1 TB full-res | Multilingual radiograph ↔ report synthesis and cross-site generalization | 
| 🟡 L2 | [**ROSMAP / AMP-AD**](https://adknowledgeportal.synapse.org/) | ✅ | ✅ *subset MRI* | ✅ | — | Controlled DUA (Synapse) | 3,500+ enrolled, 1,200+ w/ WGS | 50–150 GB WGS + clinical | Paired WGS, cognitive trajectories, neuropathology outcomes | 
| 🟡 L2 | [**MIMIC-IV-ED**](https://physionet.org/content/mimic-iv-ed/) | — | — | ✅ *triage* | — | Credentialed (PhysioNet CITI + DUA) | \~205k patients, 425k ED stays | 500–700 MB `.csv.gz` | ED triage vitals linked to inpatient trajectories | 
| 🟡 L2 | [**AmsterdamUMCdb**](https://amsterdammedicaldatascience.nl/amsterdamumcdb/) | — | — | ✅ | — | Credentialed (EASY/DANS + DUA) | 20,109 patients, 23,106 ICU admissions | 7–12 GB `.csv.gz` | European ICU series complementing MIMIC-IV, eICU & HiRID | 
| 🟡 L2 | [**Human Connectome Project**](https://www.humanconnectome.org/study/hcp-young-adult) | — *(twin/SNP restricted)* | ✅ | — | — | Open w/ data use terms ([ConnectomeDB](https://balsa.wustl.edu/)) | 1,206 young adults (1,113 w/ 3T/7T) | 40–80 GB structural subset | High-resolution 3T/7T spatial representation learning | 
| 🟡 L2 | [**BraTS**](https://www.synapse.org/brats) | — | ✅ | — | — | Open competition / Synapse registration | 1,250–2,000+ patients | 15–35 GB | Neuro-oncology multi-modal MRI linear-probe benchmarks | 
| 🟡 L2 | [**RSNA Intracranial Hemorrhage**](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection) | — | ✅ | — | — | Competition terms (Kaggle) | 25,000+ head CT exams | \~180 GB | Acute head CT linear-probe benchmarks | 
| 🟠 L3 | [**UK Biobank**](https://www.ukbiobank.ac.uk/) | ✅ | ✅ | ✅ | ✅ | Institutional fee + RAP cloud workbench | 500k participants (100k imaging) | Petabyte-scale; 5–50+ GB per extract | Population-scale paired WGS + MRI + EHR trajectory modelling | 
| 🟠 L3 | [**All of Us**](https://www.researchallofus.org/) | ✅ | — | ✅ | — | Institutional DUA + Researcher Workbench enclave | 400k+ participants (245k+ WGS) | Cloud enclave; 5–50+ GB per extract | Diverse US population-scale paired WGS + longitudinal EHR modelling | 

## 7. Cohorts Requiring Manual Acquisition

A cohort cannot ship a working `1_download.py` when its upstream gates downloads behind
interactive browser workflows — web-cart query builders, DUA session portals, or single-use
signed bundle URLs — with no stable REST, S3, or HTTP mirror tree for unattended pulls.

**ADNI is currently the only such cohort.** `datasets/adni/1_download.py` exists but is an
empty stub: running it succeeds and does nothing. Acquire ADNI manually —

1. Sign in to [LONI IDA](https://ida.loni.usc.edu/) with an approved ADNI DUA.

2. Build your MRI / WGS / tabular collection in the web search builder and export the ZIPs.

3. Extract them into `datasets/adni/1_raw/`.

4. Continue from stage 2 as normal.

ABIDE is a partial case: ABIDE I is mirrored openly on S3 and is fetched automatically,
while ABIDE II and raw BIDS variants require an interactive NITRC or LONI login and must be
placed into `datasets/abide/1_raw/` by hand. `2_preprocess.py` accepts both routes.

## 8. Running a Cohort

Both invocation forms work from the repository root:

```
python3 datasets/oasis/1_download.py
python3 datasets/oasis/2_preprocess.py
python3 datasets/oasis/3_tensorize.py

# equivalently
python3 -m datasets.oasis.3_tensorize --help

```

Common flags. Not every stage accepts every one — check `--help` per script:

| Flag | Scope | Effect | 
| ----- | ----- | ----- | 
| `--min-free-gb` | Nearly universal | Abort before filling the disk. | 
| `--overwrite` | Nearly universal | Recompute subjects whose outputs already exist. | 
| `--max-subjects` | Nearly universal | Cap the subject count for a smoke run. | 
| `--dry-run` | Most stages | Report what would be written without writing. | 
| `--subjects` | Most stages | Restrict to named subject IDs. | 
| `--dtype` | Tensorize stages | Storage dtype (`float16`, `bfloat16`, `float32`). | 
| `--seed` | Where sampling occurs | Seeds subject sampling; keep consistent with your training config. | 
| `--target-shape` | ADNI / IXI tensorize | Imaging resample grid (`D H W`). | 
| `--grammar-from` | HGDP tensorize | Reuse another cohort's fitted `gen_haplotype_grammar.json` (e.g. `1000_genomes`) for aligned token IDs. | 
| `--demo` | eICU download | Pull the open-access demo instead of the credentialed full release. | 

Start with `--max-subjects 20 --dry-run` on a new cohort. Tier 1 is almost always the
expensive stage; Tier 3 is the one that will exhaust your disk.

### Inspecting outputs with `mulbio-view`

Installing `mulbio` (`pip install -e .`) provides the `mulbio-view` terminal viewer for
sanity-checking Tier 1–3 artifacts directly over SSH (no X11 required). It auto-detects
imaging vs. genomics targets, or accepts an explicit `im` / `gen` subcommand:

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

Pass `--summary` for non-interactive stdout metadata, or `mulbio-view im --help` /
`mulbio-view gen --help` for full keybindings and flags.

## 9. Adding a Cohort

1. Create `datasets/<cohort>/` with the three stage scripts and an empty `__init__.py`.

2. Write Tier-2 artifacts in the open formats of §2, and call `upsert_subject_timeline`
   for each subject and modality so `t0` resolution works.

3. Write Tier-3 payloads with the exact keys of §4. The model package reads those keys and
   nothing else — a new cohort needs no changes under `src/mulbio/`.

4. If any stage fits state across subjects, call `write_fit_manifest` with the contributing
   subject IDs (§5).

5. Name files with the `<YYYY-MM-DD[THHMM]>_d+<NNNNN>_<descriptor>` convention, using
   `format_temporal_filename`. This is enforced, not advisory: `3_tensorize.py` refuses a
   Tier-2 `ehr_txt/*.json`, `ehr_tab/*.csv` or radiograph whose name matches neither that
   convention nor a `<YYYY-MM-DD>_to_<YYYY-MM-DD>_<descriptor>` span, and names the file
   and the expected pattern when it does. `static_*` is exempt, since a germline set or a
   per-subject aggregate has no acquisition time to encode, and `.`/`.tmp_` files are
   skipped rather than refused so an interrupted write cannot fail the next run.

   The name is load-bearing: it carries the acquisition date and the offset from `t0`,
   which is what lets a re-run recognise an existing Tier-3 tensor as the same event
   rather than a stale one. A file outside the convention used to be accepted and then
   silently rebuilt on every run. NIfTI volumes are the exception — they may instead
   carry their timestamp in a `subject_timeline.json` event or a `mulbio_acq_date_iso`
   sidecar, and are checked against all three.

Shared helpers live in `src/mulbio/data/`: `utils.py` (tiers, timelines, fit manifests),
`genomics_utils.py` and `ehr_tab_utils.py` (tensorization engines), `splits.py` (split
construction), `preprocessed.py` (subject discovery).