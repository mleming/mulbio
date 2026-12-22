"""
1000 Genomes high-coverage pipeline (rclone-backed, 0-byte Drive audit/repair,
fault-tolerant local cache, and disk space guardrails).

Runs on a GCP VM:
  - Startup audit scans Google Drive (`vcf_all`, `per_subject`, `zarr`) & CACHE_DIR
    for 0-byte / truncated files, deletes broken 0 KB stubs, and re-extracts any
    0 KB per-chromosome `{sid}_chr*.vcf.gz` uploads automatically.
  - Active scratch work happens in LOCAL_DIR.
  - Completed outputs push to Google Drive via rclone (RCLONE_REMOTE).
  - If Google Drive fails, files stage in CACHE_DIR without crashing the script.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict

import allel
import torch
import zarr
from torch.utils.data import Dataset, DataLoader

# =============================================================================
# Settings: edit these
# =============================================================================
RCLONE_REMOTE = os.environ.get(
    "MULBIO_RCLONE_REMOTE", "gdrive:colab_files/science_datasets/genetic_data/1000_genomes"
)
LOCAL_DIR = os.environ.get("MULBIO_LOCAL_DIR", "/home/matthew_j_leming/data/1000_genomes")
CACHE_DIR = os.environ.get("MULBIO_CACHE_DIR", "/home/matthew_j_leming/data/1000_genomes_drive_cache")

VCF_DIR_NAME = "vcf_all"
SUBJECT_DIR_NAME = "per_subject"
ZARR_DIR_NAME = "zarr"

NUM_SAMPLES = 3
BATCH_SIZE = 50
ALT_ONLY = False

AUDIT_AND_REPAIR_EMPTY = True
REPAIR_UPLOADED_CHR_FILES = True

MIN_VCF_BYTES = 1024
MIN_TBI_BYTES = 64
MIN_TAR_BYTES = 1024

MIN_LOCAL_FREE_GB = 25.0
MIN_REMOTE_FREE_GB = 20.0

RCLONE_FLAGS = (
    "--drive-chunk-size 128M "
    "--transfers 4 "
    "--checkers 8 "
    "--tpslimit 8 "
    "--retries 2 "
    "--low-level-retries 3 "
    "--retries-sleep 5s "
    "--stats 30s "
    "--stats-one-line "
    "--log-level NOTICE"
)

BASE_URL = (
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/"
    "1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV"
)
CHROMOSOMES = [f"chr{i}" for i in range(1, 23)] + ["chrX"]

PER_CHR_VCF_RE = re.compile(
    r"^(?P<sid>[A-Za-z0-9]+)_(?P<chrom>chr(?:[1-9]|1\d|2[0-2]|X))\.vcf\.gz(?P<tbi>\.tbi)?$"
)
WHOLE_GENOME_VCF_RE = re.compile(
    r"^(?P<sid>[A-Za-z0-9]+)_whole_genome\.vcf\.gz(?P<tbi>\.tbi)?$"
)


class DiskSpaceError(RuntimeError):
    """Raised when local, cache, or remote storage is about to run out of space."""


def local_path(*parts):
    return os.path.join(LOCAL_DIR, *parts)


def cache_path(*parts):
    return os.path.join(CACHE_DIR, *parts)


def remote_path(*parts):
    clean_parts = [p.strip("/") for p in parts if p]
    if not clean_parts:
        return RCLONE_REMOTE.rstrip("/")
    return RCLONE_REMOTE.rstrip("/") + "/" + "/".join(clean_parts)


def min_valid_size(filename):
    if filename.endswith(".tbi"):
        return MIN_TBI_BYTES
    if filename.endswith(".vcf.gz"):
        return MIN_VCF_BYTES
    if filename.endswith(".tar"):
        return MIN_TAR_BYTES
    return 1


def get_dir_size(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.exists(fp):
                total += os.path.getsize(fp)
    return total


def _existing_parent(path):
    cur = os.path.abspath(path)
    while not os.path.exists(cur):
        parent = os.path.dirname(cur)
        if parent == cur:
            return "/"
        cur = parent
    return cur


def ensure_local_space(extra_needed_bytes=0, target_dir=None, context=""):
    check_dir = _existing_parent(target_dir or LOCAL_DIR)
    usage = shutil.disk_usage(check_dir)
    free_gb = usage.free / (1024 ** 3)
    needed_gb = (extra_needed_bytes / (1024 ** 3)) + MIN_LOCAL_FREE_GB

    if free_gb < needed_gb:
        prefix = f"[{context}] " if context else ""
        cached_gb = get_dir_size(CACHE_DIR) / (1024 ** 3) if os.path.exists(CACHE_DIR) else 0.0
        raise DiskSpaceError(
            f"{prefix}Stopping automatically to prevent filling up disk '{check_dir}'.\n"
            f"  Available free space : {free_gb:.2f} GB\n"
            f"  Required (incl. {MIN_LOCAL_FREE_GB:.1f} GB safety buffer): {needed_gb:.2f} GB\n"
            f"  Currently staged in CACHE_DIR ({CACHE_DIR}): {cached_gb:.2f} GB"
        )


def ensure_remote_space(extra_needed_bytes=0, context=""):
    remote_root = RCLONE_REMOTE.split(":")[0] + ":"
    try:
        res = subprocess.run(
            ["rclone", "about", "--json", remote_root],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception:
        return
    if res.returncode != 0:
        return
    try:
        info = json.loads(res.stdout)
    except json.JSONDecodeError:
        return
    free_bytes = info.get("free")
    if free_bytes is None:
        return
    free_gb = free_bytes / (1024 ** 3)
    needed_gb = (extra_needed_bytes / (1024 ** 3)) + MIN_REMOTE_FREE_GB
    if free_gb < needed_gb:
        prefix = f"[{context}] " if context else ""
        raise DiskSpaceError(
            f"{prefix}Google Drive '{remote_root}' is nearly full ({free_gb:.2f} GB free, {needed_gb:.2f} GB needed)."
        )


def run(cmd):
    subprocess.run(cmd, shell=True, check=True)


def check_rclone():
    remote_root = RCLONE_REMOTE.split(":")[0] + ":"
    try:
        res = subprocess.run(["rclone", "listremotes"], capture_output=True, text=True, check=True)
        remotes = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        if remote_root not in remotes:
            print(f"[WARNING] rclone remote '{remote_root}' not found in {remotes}. Using {CACHE_DIR} fallback.")
    except Exception as e:
        print(f"[WARNING] Could not verify rclone ({e}). Using {CACHE_DIR} fallback.")


def list_cached_files(*dir_parts):
    folder = cache_path(*dir_parts)
    if not os.path.isdir(folder):
        return {}
    return {
        name: os.path.getsize(os.path.join(folder, name))
        for name in os.listdir(folder)
        if not name.endswith(".tmp") and os.path.isfile(os.path.join(folder, name))
    }


def list_drive_only_files(*dir_parts):
    target = remote_path(*dir_parts)
    try:
        res = subprocess.run(
            ["rclone", "lsjson", "--files-only", "--tpslimit", "8", target],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if res.returncode == 0:
            items = json.loads(res.stdout)
            drive_map = {}
            for item in items:
                name, size = item["Name"], item.get("Size", 0)
                drive_map[name] = max(drive_map.get(name, size), size)
            return drive_map, True
        err_text = res.stderr.strip()
        if "directory not found" in err_text.lower():
            return {}, True
    except Exception as e:
        print(f"[DRIVE WARNING] Error listing '{target}' ({e}).")
    return {}, False


def list_remote_files(*dir_parts):
    combined = list_cached_files(*dir_parts)
    drive_files, ok = list_drive_only_files(*dir_parts)
    if ok:
        for name, size in drive_files.items():
            combined[name] = max(combined.get(name, 0), size)
    return combined


def delete_remote_file(*parts):
    target = remote_path(*parts)
    print(f"[DELETING BROKEN DRIVE FILE] {'/'.join(parts)}")
    res = subprocess.run(["rclone", "deletefile", "--tpslimit", "8", target], capture_output=True, text=True)
    return res.returncode == 0


def purge_invalid_local_and_cached(*dir_parts):
    removed = 0
    for base_fn in (local_path, cache_path):
        folder = base_fn(*dir_parts)
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            if name.endswith(".tmp") or name.endswith(".part"):
                continue
            fp = os.path.join(folder, name)
            if os.path.isfile(fp) and os.path.getsize(fp) < min_valid_size(name):
                os.remove(fp)
                removed += 1
                if os.path.exists(fp + ".tbi"):
                    os.remove(fp + ".tbi")
    return removed


def stage_to_cache(src, *parts, move_source=False):
    c_dst = cache_path(*parts)
    os.makedirs(os.path.dirname(c_dst), exist_ok=True)
    if os.path.abspath(src) == os.path.abspath(c_dst):
        return c_dst
    if os.path.isfile(c_dst) and os.path.getsize(c_dst) == os.path.getsize(src):
        if move_source and os.path.exists(src):
            os.remove(src)
        return c_dst
    same_fs = (
        os.stat(os.path.dirname(os.path.abspath(src))).st_dev
        == os.stat(os.path.dirname(os.path.abspath(c_dst))).st_dev
    )
    if move_source and same_fs:
        os.replace(src, c_dst)
    else:
        ensure_local_space(extra_needed_bytes=os.path.getsize(src), target_dir=CACHE_DIR)
        tmp_c = c_dst + ".tmp"
        shutil.copyfile(src, tmp_c)
        os.replace(tmp_c, c_dst)
        if move_source and os.path.exists(src):
            os.remove(src)
    return c_dst


def push(*parts, delete_source=False):
    src = local_path(*parts)
    c_src = cache_path(*parts)
    active_src = src if os.path.isfile(src) else c_src
    if not os.path.isfile(active_src):
        raise FileNotFoundError(f"Cannot push missing file: {src}")
    filename = parts[-1]
    file_size = os.path.getsize(active_src)
    if file_size < min_valid_size(filename):
        raise RuntimeError(f"Refusing to upload empty/truncated file '{active_src}' ({file_size} bytes).")
    label = "/".join(parts)
    ensure_remote_space(extra_needed_bytes=file_size, context=f"push {label}")
    dst = remote_path(*parts)
    print(f"[PUSHING TO DRIVE] {label} ({file_size / (1024**2):.2f} MB)")
    res = subprocess.run(f'rclone copyto "{active_src}" "{dst}" {RCLONE_FLAGS}', shell=True)
    if res.returncode == 0:
        if os.path.isfile(c_src):
            os.remove(c_src)
        if delete_source and os.path.isfile(src):
            os.remove(src)
        return True
    stage_to_cache(active_src, *parts, move_source=delete_source)
    return False


def flush_pending_pushes():
    if not os.path.isdir(CACHE_DIR):
        return
    pending = []
    for root, _, files in os.walk(CACHE_DIR):
        for f in files:
            if f.endswith(".tmp"):
                continue
            full_p = os.path.join(root, f)
            if os.path.getsize(full_p) < min_valid_size(f):
                os.remove(full_p)
                continue
            pending.append(os.path.relpath(full_p, CACHE_DIR))
    if not pending:
        return
    pending.sort(key=lambda p: (1 if p.endswith(".tbi") else 0, p))
    for rel_p in pending:
        c_file = os.path.join(CACHE_DIR, rel_p)
        parts = rel_p.split(os.sep)
        ensure_remote_space(extra_needed_bytes=os.path.getsize(c_file), context=f"flush {rel_p}")
        res = subprocess.run(f'rclone copyto "{c_file}" "{remote_path(*parts)}" {RCLONE_FLAGS}', shell=True)
        if res.returncode == 0:
            os.remove(c_file)
        else:
            break


def pull(*parts, expected_bytes=0):
    filename = parts[-1]
    min_bytes = min_valid_size(filename)
    dst = local_path(*parts)
    if os.path.isfile(dst):
        if os.path.getsize(dst) >= min_bytes:
            return True
        os.remove(dst)
    c_src = cache_path(*parts)
    if os.path.isfile(c_src) and os.path.getsize(c_src) >= min_bytes:
        ensure_local_space(extra_needed_bytes=os.path.getsize(c_src))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp_dst = dst + ".tmp"
        shutil.copyfile(c_src, tmp_dst)
        os.replace(tmp_dst, dst)
        return True
    ensure_local_space(extra_needed_bytes=expected_bytes)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp_dst = dst + ".tmp"
    res = subprocess.run(f'rclone copyto "{remote_path(*parts)}" "{tmp_dst}" {RCLONE_FLAGS}', shell=True)
    if res.returncode == 0 and os.path.isfile(tmp_dst) and os.path.getsize(tmp_dst) >= min_bytes:
        os.replace(tmp_dst, dst)
        return True
    if os.path.exists(tmp_dst):
        os.remove(tmp_dst)
    return False


def is_local_complete(vcf_path):
    tbi_path = vcf_path + ".tbi"
    return (
        os.path.isfile(vcf_path)
        and os.path.getsize(vcf_path) >= MIN_VCF_BYTES
        and os.path.isfile(tbi_path)
        and os.path.getsize(tbi_path) >= MIN_TBI_BYTES
    )


def is_remote_or_cached_complete(vcf_filename, available_files_dict):
    return (
        available_files_dict.get(vcf_filename, 0) >= MIN_VCF_BYTES
        and available_files_dict.get(f"{vcf_filename}.tbi", 0) >= MIN_TBI_BYTES
    )


def panel_filename(chrom):
    if chrom == "chrX":
        return "1kGP_high_coverage_Illumina.chrX.filtered.SNV_INDEL_SV_phased_panel.v2.vcf.gz"
    return f"1kGP_high_coverage_Illumina.{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"


def download_file(url, dest):
    part_file = dest + ".part"
    ensure_local_space(context=f"download {os.path.basename(dest)}")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    run(f'wget -c -q --show-progress "{url}" -O "{part_file}"')
    if not os.path.isfile(part_file) or os.path.getsize(part_file) < min_valid_size(os.path.basename(dest)):
        raise RuntimeError(f"Downloaded file '{part_file}' is empty or truncated!")
    os.replace(part_file, dest)


def ensure_single_panel_vcf(chrom, available_vcfs=None):
    if available_vcfs is None:
        available_vcfs = list_remote_files(VCF_DIR_NAME)
    for filename in [panel_filename(chrom), panel_filename(chrom) + ".tbi"]:
        local_file = local_path(VCF_DIR_NAME, filename)
        min_bytes = min_valid_size(filename)
        if os.path.isfile(local_file) and os.path.getsize(local_file) >= min_bytes:
            continue
        if os.path.isfile(local_file):
            os.remove(local_file)
        remote_size = available_vcfs.get(filename, 0)
        if remote_size >= min_bytes and pull(VCF_DIR_NAME, filename, expected_bytes=remote_size):
            continue
        download_file(f"{BASE_URL}/{filename}", local_file)
        push(VCF_DIR_NAME, filename, delete_source=False)


def split_chromosome(chrom, sample_ids, out_dir):
    multi_vcf = local_path(VCF_DIR_NAME, panel_filename(chrom))
    per_subj_est = (20 if ALT_ONLY else 200) * (1024 ** 2)
    ensure_local_space(extra_needed_bytes=len(sample_ids) * per_subj_est)
    temp_out = os.path.join(out_dir, f"temp_{chrom}")
    samples_list_path = os.path.join(out_dir, f"batch_samples_{chrom}.txt")
    shutil.rmtree(temp_out, ignore_errors=True)
    os.makedirs(temp_out)
    with open(samples_list_path, "w") as f:
        f.write("\n".join(sample_ids) + "\n")
    alt_filter = "-i 'GT=\"alt\"'" if ALT_ONLY else ""
    try:
        run(f'bcftools +split -O z -o "{temp_out}" -S "{samples_list_path}" {alt_filter} "{multi_vcf}"')
        for sid in sample_ids:
            produced_vcf = os.path.join(temp_out, f"{sid}.vcf.gz")
            if not os.path.isfile(produced_vcf) or os.path.getsize(produced_vcf) < MIN_VCF_BYTES:
                raise RuntimeError(f"Empty split output for {sid} {chrom}!")
            final_chr_vcf = os.path.join(out_dir, f"{sid}_{chrom}.vcf.gz")
            os.replace(produced_vcf, final_chr_vcf)
            run(f'bcftools index -f -t "{final_chr_vcf}"')
    finally:
        shutil.rmtree(temp_out, ignore_errors=True)
        if os.path.exists(samples_list_path):
            os.remove(samples_list_path)


def audit_and_repair_uploaded_files():
    for folder in (VCF_DIR_NAME, SUBJECT_DIR_NAME, ZARR_DIR_NAME):
        purge_invalid_local_and_cached(folder)
    drive_panels, ok_panels = list_drive_only_files(VCF_DIR_NAME)
    if ok_panels:
        for f in [k for k, sz in drive_panels.items() if sz < min_valid_size(k)]:
            delete_remote_file(VCF_DIR_NAME, f)
            drive_panels.pop(f, None)
    drive_zarrs, ok_zarrs = list_drive_only_files(ZARR_DIR_NAME)
    if ok_zarrs:
        for f in [k for k, sz in drive_zarrs.items() if sz < min_valid_size(k)]:
            delete_remote_file(ZARR_DIR_NAME, f)
    drive_subjects, ok_subjects = list_drive_only_files(SUBJECT_DIR_NAME)
    if not ok_subjects:
        return
    empty_files = [f for f, sz in drive_subjects.items() if f.endswith(".tmp") or sz < min_valid_size(f)]
    if not empty_files:
        return
    completed_wg = {
        WHOLE_GENOME_VCF_RE.match(f).group("sid")
        for f in drive_subjects
        if WHOLE_GENOME_VCF_RE.match(f)
        and not WHOLE_GENOME_VCF_RE.match(f).group("tbi")
        and is_remote_or_cached_complete(f, drive_subjects)
    }
    chrom_repairs = defaultdict(set)
    for fname in empty_files:
        delete_remote_file(SUBJECT_DIR_NAME, fname)
        m_chr = PER_CHR_VCF_RE.match(fname)
        if m_chr and m_chr.group("sid") not in completed_wg and not m_chr.group("tbi"):
            chrom_repairs[m_chr.group("chrom")].add(m_chr.group("sid"))
    if REPAIR_UPLOADED_CHR_FILES and chrom_repairs:
        out_dir = local_path(SUBJECT_DIR_NAME)
        os.makedirs(out_dir, exist_ok=True)
        for chrom in CHROMOSOMES:
            if chrom not in chrom_repairs:
                continue
            sids = sorted(chrom_repairs[chrom])
            ensure_single_panel_vcf(chrom, available_vcfs=drive_panels if ok_panels else None)
            for start in range(0, len(sids), BATCH_SIZE):
                sub = sids[start : start + BATCH_SIZE]
                split_chromosome(chrom, sub, out_dir)
                for sid in sub:
                    cname = f"{sid}_{chrom}.vcf.gz"
                    push(SUBJECT_DIR_NAME, cname, delete_source=True)
                    push(SUBJECT_DIR_NAME, cname + ".tbi", delete_source=True)
        flush_pending_pushes()


if __name__ == "__main__":
    print("Run inside your GCP VM with bcftools, wget, rclone, and zarr installed.")
    check_rclone()
    os.makedirs(LOCAL_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    if AUDIT_AND_REPAIR_EMPTY:
        audit_and_repair_uploaded_files()
