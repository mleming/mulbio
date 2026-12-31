# 1000 Genomes Project (`datasets/1000_genomes/`)

Open-access whole-genome phased variant callsets (`gen` only) pulled anonymously from `s3://1000genomes` (`us-east-1`, no AWS credentials required).

## Releases & Build Alignment
`1_download.py` defaults to `--release nygc_30x_grch38` (NYGC 30x high-coverage GRCh38 phased SNV+INDEL+SV, 3,202 samples) so coordinates align with GRCh38 CADD v1.7 tables and other GRCh38 cohorts. Two alternatives are supported:
* `nygc_30x_grch38_snv_indel`: 20201028 SNV+INDEL-only callset (3,202 samples).
* `phase3_grch37`: Legacy 20130502 Phase 3 integrated callset (2,504 unrelated samples, GRCh37 — pass `--genome-build GRCh37` if annotating with CADD).

## Quirks & Considerations
* **Related trios in the 30x release:** The default NYGC 30x callset includes 698 related offspring on top of the 2,504 unrelated founders. Pass `--unrelated-only` to `2_preprocess.py` to filter via the `.panel`/`.ped` file in `1_raw/` and avoid parent-offspring leakage across train/val/test splits.
* **Autosomes by default:** `1_download.py` pulls `chr1`-`chr22` (`--chroms autosomes`) to keep sex-chromosome ploidy uniform. Pass `--chroms all` to include `X`/`Y`, or `--chroms 22` for a quick smoke download.
* **Version ranking & BGZF checks:** Some S3 prefixes hold multiple draft VCFs per chromosome; `1_download.py` ranks `.v2.vcf.gz` / full-genotype files ahead of older drafts and validates exact byte size, BGZF framing, and manifest MD5s.
* **Transfer backend:** Uses `aws s3 cp --no-sign-request` when the AWS CLI is present, otherwise falls back to unauthenticated S3 ListObjectsV2 XML + HTTPS (`--backend https`).

## Cohort-Specific Examples
```bash
# Single-chromosome smoke download & unrelated-only preprocessing
python3 datasets/1000_genomes/1_download.py --chroms 22
python3 datasets/1000_genomes/2_preprocess.py --unrelated-only
python3 datasets/1000_genomes/3_tensorize.py --annotate-cadd auto:subset --genome-build GRCh38
```
