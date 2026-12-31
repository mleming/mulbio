# Human Genome Diversity Project (`datasets/hgdp/`)

Open-access 30x GRCh38 whole-genome sequencing across 54 global populations (`gen` only, 929 HGDP samples, no login required).

## Mirrors & Releases (`--release`)
* `auto` (default): Tries Sanger FTP/HTTP mirrors (`sanger_phased_grch38`, then `sanger_full_grch38`), and automatically falls back to `gnomad_v3_grch38` (gnomAD v3.1.2 HGDP+1KG subset on Google Cloud Public Data / AWS Open Data) if Sanger FTP is unreachable or throttled.
* All three releases are **GRCh38**, matching `1000_genomes` (`nygc_30x_grch38`) and GRCh38 CADD v1.7 tables.

## Quirks & Considerations
* **Automatic 1000 Genomes deduplication:** The gnomAD v3.1.2 fallback VCFs are joint HGDP+1KG callsets containing both HGDP (`HGDP*`) and 1000 Genomes (`HG0*`/`NA*`) samples. `2_preprocess.py` automatically strips non-HGDP samples so pooling `hgdp` and `1000_genomes` does not duplicate subjects across splits (override with `--allow-non-hgdp`).
* **Ancestry & geography covariates:** Parses `hgdp_wgs.20190516.metadata.txt` (or the gnomAD metadata TSV) into `subject_timeline.json` `static_covariates`: `population`, `region` (7 continental superpopulations: `AFR`, `AMR`, `CSA`, `EAS`, `EUR`, `MID`, `OCE`), `sex`, `latitude`, and `longitude`. You can subset during preprocessing with `--regions` or `--populations`.
* **BGZF integrity check:** `1_download.py` verifies the 28-byte BGZF EOF marker on every `.vcf.gz` (disable with `--no-verify-bgzf` if needed).

## Cohort-Specific Examples
```bash
# Pull chr22 from gnomAD GCS/S3 mirror and preprocess selected superpopulations
python3 datasets/hgdp/1_download.py --release gnomad_v3_grch38 --chroms 22
python3 datasets/hgdp/2_preprocess.py --regions AFR EUR EAS
python3 datasets/hgdp/3_tensorize.py --annotate-cadd auto:subset --genome-build GRCh38
```
