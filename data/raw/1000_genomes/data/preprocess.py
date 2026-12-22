"""
Splits 1000 Genomes panel VCFs in data/raw/1000_genomes/data/vcf_all/ by subject,
concatenates chromosomes, converts genotypes + positions into Zarr, and writes directly to:
    data/preprocessed/gen/1000_genomes/<subject_id>/whole_genome.zarr

Includes:
  - Optional rclone Drive backup & 0-KB uploaded chromosome repair
  - Offline local cache fallback if Google Drive hits rate limits
  - 25 GB free disk space guardrail

Usage (on GCP VM):
    python data/raw/1000_genomes/data/preprocess.py --num-samples 3
    python data/raw/1000_genomes/data/preprocess.py --batch-size 25 --alt-only
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import allel

MODALITY = "gen"
RAW_DATA_DIR = Path(__file__).resolve().parent                  # .../data/raw/1000_genomes/data
DATASET_NAME = RAW_DATA_DIR.parent.name                         # 1000_genomes
DATA_ROOT = RAW_DATA_DIR.parents[2]                             # .../data
PREPROCESSED_ROOT = DATA_ROOT / "preprocessed" / MODALITY / DATASET_NAME

VCF_ALL_DIR = RAW_DATA_DIR / "vcf_all"
SCRATCH_SUBJECT_DIR = RAW_DATA_DIR / "_scratch_per_subject"
CACHE_DIR = Path(os.environ.get("MULBIO_CACHE_DIR", str(RAW_DATA_DIR / "_drive_cache")))
RCLONE_REMOTE = os.environ.get(
    "MULBIO_RCLONE_REMOTE",
    "gdrive:colab_files/science_datasets/genetic_data/1000_genomes",
)

CHROMOSOMES = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
MIN_VCF_BYTES = 1024
MIN_TBI_BYTES = 64
MIN_LOCAL_FREE_GB = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))

RCLONE_FLAGS = (
    "--drive-chunk-size 128M --transfers 4 --checkers 8 --tpslimit 8 "
    "--retries 2 --low-level-retries 3 --retries-sleep 5s "
    "--stats 30s --stats-one-line --log-level NOTICE"
)

PER_CHR_VCF_RE = re.compile(
    r"^(?P<sid>[A-Za-z0-9]+)_(?P<chrom>chr(?:[1-9]|1\d|2[0-2]|X))\.vcf\.gz(?P<tbi>\.tbi)?$"
)


class DiskSpaceError(RuntimeError):
    """Raised when free disk space drops below MIN_LOCAL_FREE_GB."""


def panel_filename(chrom: str) -> str:
    if chrom == "chrX":
        return "1kGP_high_coverage_Illumina.chrX.filtered.SNV_INDEL_SV_phased_panel.v2.vcf.gz"
    return f"1kGP_high_coverage_Illumina.{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"


def ensure_local_space(extra_bytes: int = 0, target: Path | None = None, context: str = "") -> None:
    check_path = target or RAW_DATA_DIR
    check_path.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(check_path).free / (1024**3)
    needed_gb = (extra_bytes / (1024**3)) + MIN_LOCAL_FREE_GB
    if free_gb < needed_gb:
        prefix = f"[{context}] " if context else ""
        raise DiskSpaceError(
            f"{prefix}Stopping automatically to prevent filling disk '{check_path}'.\n"
            f"  Available: {free_gb:.2f} GB | Required (with {MIN_LOCAL_FREE_GB:.1f} GB buffer): {needed_gb:.2f} GB"
        )


def run(cmd: str) -> None:
    subprocess.run(cmd, shell=True, check=True)


def is_valid_vcf(path: Path) -> bool:
    tbi = Path(str(path) + ".tbi")
    return (
        path.is_file()
        and path.stat().st_size >= MIN_VCF_BYTES
        and tbi.is_file()
        and tbi.stat().st_size >= MIN_TBI_BYTES
    )


def subject_zarr_path(sid: str) -> Path:
    """Target path: data/preprocessed/gen/1000_genomes/<subject_id>/whole_genome.zarr"""
    return PREPROCESSED_ROOT / sid / "whole_genome.zarr"


def is_subject_preprocessed(sid: str) -> bool:
    zpath = subject_zarr_path(sid)
    return (zpath / "calldata" / "GT").exists() and (zpath / "variants" / "POS").exists()


def audit_and_purge_empty_drive_files(use_drive: bool) -> None:
    """Deletes 0-KB per-chromosome or whole-genome stubs on Google Drive."""
    if not use_drive:
        return
    target = f"{RCLONE_REMOTE.rstrip('/')}/per_subject"
    res = subprocess.run(
        ["rclone", "lsjson", "--files-only", "--tpslimit", "8", target],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return
    items = json.loads(res.stdout)
    empty = [
        it["Name"]
        for it in items
        if it["Name"].endswith(".tmp")
        or int(it.get("Size", 0)) < (MIN_TBI_BYTES if it["Name"].endswith(".tbi") else MIN_VCF_BYTES)
    ]
    if empty:
        print(f"[DRIVE AUDIT] Removing {len(empty)} empty (0-KB) / .tmp file(s) from Drive per_subject/...")
        for fname in empty:
            subprocess.run(
                ["rclone", "deletefile", "--tpslimit", "8", f"{target}/{fname}"],
                capture_output=True,
            )


def get_sample_ids(chroms: list[str]) -> list[str]:
    samples_file = RAW_DATA_DIR / "sample_ids.txt"
    if not samples_file.is_file() or samples_file.stat().st_size == 0:
        ref_vcf = VCF_ALL_DIR / panel_filename(chroms[0])
        if not ref_vcf.is_file():
            raise FileNotFoundError(
                f"Missing panel VCF {ref_vcf}. Run download.py first!"
            )
        run(f'bcftools query -l "{ref_vcf}" > "{samples_file}"')
    return [line.strip() for line in samples_file.read_text().splitlines() if line.strip()]


def split_chromosome(chrom: str, sample_ids: list[str], out_dir: Path, alt_only: bool) -> None:
    multi_vcf = VCF_ALL_DIR / panel_filename(chrom)
    if not multi_vcf.is_file():
        raise FileNotFoundError(f"Panel VCF missing: {multi_vcf}. Run download.py first.")

    per_subj_est = (20 if alt_only else 200) * (1024**2)
    ensure_local_space(extra_bytes=len(sample_ids) * per_subj_est, context=f"split {chrom}")

    temp_out = out_dir / f"temp_{chrom}"
    samples_txt = out_dir / f"batch_samples_{chrom}.txt"
    shutil.rmtree(temp_out, ignore_errors=True)
    temp_out.mkdir(parents=True, exist_ok=True)
    samples_txt.write_text("\n".join(sample_ids) + "\n")

    alt_flag = "-i 'GT=\"alt\"'" if alt_only else ""
    print(f"[SPLIT] {chrom} for {len(sample_ids)} subject(s)...")
    try:
        run(f'bcftools +split -O z -o "{temp_out}" -S "{samples_txt}" {alt_flag} "{multi_vcf}"')
        for sid in sample_ids:
            produced = temp_out / f"{sid}.vcf.gz"
            if not produced.is_file() or produced.stat().st_size < MIN_VCF_BYTES:
                raise RuntimeError(f"bcftools +split wrote empty output for {sid} {chrom}")
            final_chr = out_dir / f"{sid}_{chrom}.vcf.gz"
            produced.replace(final_chr)
            run(f'bcftools index -f -t "{final_chr}"')
    finally:
        shutil.rmtree(temp_out, ignore_errors=True)
        samples_txt.unlink(missing_ok=True)


def backup_zarr_tar_to_drive(sid: str, zarr_dir: Path, use_drive: bool) -> None:
    if not use_drive:
        return
    tar_path = SCRATCH_SUBJECT_DIR / f"{sid}_whole_genome.zarr.tar"
    ensure_local_space(extra_bytes=250 * (1024**2), context=f"tar {sid}")
    run(f'tar -cf "{tar_path}" -C "{zarr_dir.parent}" "{zarr_dir.name}"')
    dst = f"{RCLONE_REMOTE.rstrip('/')}/zarr/{sid}_whole_genome.zarr.tar"
    res = subprocess.run(f'rclone copyto "{tar_path}" "{dst}" {RCLONE_FLAGS}', shell=True)
    if res.returncode == 0:
        tar_path.unlink(missing_ok=True)
    else:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tar_path.replace(CACHE_DIR / tar_path.name)
        print(f"[DRIVE WARNING] Staged {tar_path.name} in {CACHE_DIR} (Drive rate-limited/offline).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess 1000 Genomes raw VCFs into per-subject Zarr stores.")
    parser.add_argument("--num-samples", type=int, default=3, help="Number of subjects (0 = all 3,202).")
    parser.add_argument("--batch-size", type=int, default=25, help="Subjects processed per scratch batch.")
    parser.add_argument("--chroms", nargs="*", default=CHROMOSOMES, help="Chromosomes to include.")
    parser.add_argument("--alt-only", action="store_true", help="Keep only ALT-carrying sites per subject.")
    parser.add_argument("--sync-drive", action="store_true", help="Audit Drive & back up .zarr.tar via rclone.")
    args = parser.parse_args()

    use_drive = args.sync_drive and (shutil.which("rclone") is not None)
    PREPROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    SCRATCH_SUBJECT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_local_space(context="startup")

    audit_and_purge_empty_drive_files(use_drive)

    all_sids = get_sample_ids(args.chroms)
    target_sids = all_sids[: args.num_samples] if args.num_samples > 0 else all_sids
    pending = [sid for sid in target_sids if not is_subject_preprocessed(sid)]
    print(
        f"[{MODALITY}/{DATASET_NAME}] {len(pending)}/{len(target_sids)} subjects need preprocessing "
        f"-> {PREPROCESSED_ROOT}/<subject_id>/whole_genome.zarr"
    )

    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        print(f"\n=== Batch {start + 1}-{start + len(batch)} of {len(pending)} ===")

        for chrom in args.chroms:
            missing = [
                sid
                for sid in batch
                if not is_valid_vcf(SCRATCH_SUBJECT_DIR / f"{sid}_{chrom}.vcf.gz")
                and not is_valid_vcf(SCRATCH_SUBJECT_DIR / f"{sid}_whole_genome.vcf.gz")
            ]
            if missing:
                split_chromosome(chrom, missing, SCRATCH_SUBJECT_DIR, alt_only=args.alt_only)

        for sid in batch:
            wg_vcf = SCRATCH_SUBJECT_DIR / f"{sid}_whole_genome.vcf.gz"
            chr_files = [SCRATCH_SUBJECT_DIR / f"{sid}_{chrom}.vcf.gz" for chrom in args.chroms]

            if not is_valid_vcf(wg_vcf):
                est_bytes = sum(f.stat().st_size for f in chr_files)
                ensure_local_space(extra_bytes=est_bytes, context=f"concat {sid}")
                joined = " ".join(f'"{f}"' for f in chr_files)
                run(f'bcftools concat {joined} -O z -o "{wg_vcf}"')
                run(f'bcftools index -f -t "{wg_vcf}"')

            # Convert directly into data/preprocessed/gen/1000_genomes/<sid>/whole_genome.zarr
            subj_dir = PREPROCESSED_ROOT / sid
            subj_dir.mkdir(parents=True, exist_ok=True)
            zarr_out = subject_zarr_path(sid)
            tmp_zarr = subj_dir / "whole_genome.zarr.tmp"
            shutil.rmtree(tmp_zarr, ignore_errors=True)

            ensure_local_space(extra_bytes=wg_vcf.stat().st_size, target=PREPROCESSED_ROOT, context=f"zarr {sid}")
            print(f"[ZARR] Converting {sid} -> {zarr_out}")
            allel.vcf_to_zarr(
                str(wg_vcf),
                str(tmp_zarr),
                fields=["calldata/GT", "variants/POS", "variants/CHROM"],
            )
            shutil.rmtree(zarr_out, ignore_errors=True)
            tmp_zarr.replace(zarr_out)

            backup_zarr_tar_to_drive(sid, zarr_out, use_drive=use_drive)

            # Free per-subject scratch VCFs immediately
            for f in chr_files + [wg_vcf]:
                f.unlink(missing_ok=True)
                Path(str(f) + ".tbi").unlink(missing_ok=True)

    print(f"[DONE] Preprocessed 1000 Genomes subjects written under {PREPROCESSED_ROOT}")


if __name__ == "__main__":
    try:
        main()
    except DiskSpaceError as err:
        print(f"\n[DISK SPACE GUARDRAIL]\n{err}", file=sys.stderr)
        sys.exit(2)
