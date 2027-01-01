# Training Datasets & Open-Source Cohort Checklist

MulBio models are trained on publicly accessible and DUA-credentialed academic cohorts. **No restricted patient data is redistributed in the GitHub repository, PyPI package, or Hugging Face checkpoints.**

The root `README.md` holds the full dataset tables, governance tiers and expansion checklists covering **1000 Genomes (30x GRCh38)**, **MIMIC-IV**, **eICU-CRD**, **HiRID**, **OASIS-3/4**, **ABIDE I & II**, **MIMIC-CXR**, **ADNI**, **IXI**, **OpenNeuro**, **HGDP** and **CPTAC/TCIA**. This page covers the contract every cohort obeys, which is what you need when adding one.

## The three tiers

Each cohort is built under `datasets/<cohort>/` in three stages, and each stage has exactly one job:

| Tier | Holds | Produced by | May be redistributed? |
| :--- | :--- | :--- | :--- |
| `1_raw/` | Byte-for-byte what the source distributed | `1_download.py` | No — never leaves the machine that downloaded it |
| `2_preprocessed/` | Harmonized, de-identified intermediates | `2_preprocess.py` | Only where the source licence allows |
| `3_tensor/` | Per-subject `.pt` tensors the loaders read | `3_tensorize.py` | No — derived from credentialed data |

The separation is what makes a cohort re-buildable: `2_preprocess.py` may be re-run against an unchanged `1_raw/`, and `3_tensorize.py` against an unchanged `2_preprocessed/`, without re-downloading anything.

## The filename contract

Tier-2 and Tier-3 files carry their own position in a subject's timeline, so that position survives a file being moved, copied or re-sorted:

```
YYYY-MM-DD[THHMM]_d±NNNNN_<descriptor><ext>
```

The `d±NNNNN` field is days from that subject's `t0`, zero-padded to at least five digits and always signed, so lexical order matches chronological order. Files describing something timeless — a germline variant set, a static feature block — are named `static_*` instead and are exempt.

Anything matching neither form is rejected rather than being silently assigned a default time, because a scan that silently lands at `t0` is indistinguishable from one that genuinely occurred there.

## What the trainer checks before reading a cohort

Tensors that were built under different conventions are usually not distinguishable once written — a byte-pair id and a raw UTF-8 byte id are both `long [L]`, and a feature id hashed against a 4,096-token vocabulary looks exactly like one hashed against 16,384. The trunk accepts either without error and converges on the mixture. So the trainer verifies provenance up front and refuses rather than training on it:

- **Text tokenizer** — one tokenizer across every `ehr_txt` payload. A cohort tensorized partly on a machine with `transformers` installed and partly on one without yields two incompatible id spaces.
- **Age prefix** — the prefix on or off consistently, never mixed.
- **Tabular vocabulary size** — every `ehr_tab` payload recording the same `ehr_tab_vocab_size`, matching the running build. Cohorts built before this field existed are refused with a message naming the fix, because their ids came from an unknown vocabulary.

Each check samples across subjects rather than reading one subject's files, so a cohort re-tensorized halfway is still caught.

## Adding a cohort

A new cohort needs the three scripts above under `datasets/<cohort>/`, writing into the tiers in the layout described here. The `3_tensorize.py` wrappers are deliberately byte-identical across every cohort — the per-cohort logic belongs in `2_preprocess.py`, and the shared tensorizer lives in [`mulbio.data.tensorize`](api/data.md).

Cohorts declaring `dataset: "auto"` in a config are discovered automatically, so a correctly built cohort needs no config change to be trained on.
