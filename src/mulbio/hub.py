"""Hugging Face Hub registry and pretrained checkpoint loader for MulBio JEPA models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from mulbio.models.ehr_jepa import EHRJEPA
from mulbio.models.genomic_jepa import GenomicJEPA
from mulbio.models.heads import CensoredSurvivalHead
from mulbio.models.imaging_jepa import ImagingJEPA
from mulbio.models.latent_space import SharedLatentSpace

ModelID = Literal[
    "mulbio-genomic-jepa-base",
    "mulbio-imaging-jepa-base",
    "mulbio-ehr-jepa-base",
    "mulbio-shared-latent-v1",
    "mulbio-survival-head-v1",
    "mulbio-imaging-decoder-v1",
    "mulbio-ehr-tab-decoder-v1",
    "mulbio-ehr-txt-decoder-v1",
    "mulbio-genomic-decoder-v1",
]


@dataclass(frozen=True)
class PretrainedSpec:
    """Specification mapping a MulBio identifier to a Hugging Face Hub repository.

    Attributes:
        repo_id: Hugging Face Hub repository slug (`<namespace>/<repo>`).
        modality: Modality branch or shared latent/readout head category.
        embed_dim: Internal encoder representation dimension.
        shared_dim: Common patient latent space dimension (`Z`).
        filename: Checkpoint filename stored inside the Hugging Face repo.
        training_datasets: Summary of open/credentialed cohorts used in pretraining.
    """

    repo_id: str
    modality: Literal[
        "genomics",
        "imaging",
        "ehr",
        "latent_space",
        "survival_head",
        "imaging_decoder",
        "tabular_decoder",
        "text_decoder",
        "genomic_decoder",
    ]
    # Literal on purpose: a spec describes the width a published checkpoint was
    # actually trained at. Tying it to DEFAULT_LATENT_DIM would make a spec that
    # omits the field misdescribe a real artifact the moment the default moved.
    embed_dim: int = 256
    shared_dim: int = 256
    filename: str = "model.safetensors"
    training_datasets: tuple[str, ...] = ()


MODEL_REGISTRY: dict[ModelID, PretrainedSpec] = {
    "mulbio-genomic-jepa-base": PretrainedSpec(
        repo_id="mulbio/genomic-jepa-base",
        modality="genomics",
        embed_dim=256,
        shared_dim=256,
        training_datasets=("1000 Genomes 30x High-Coverage GRCh38",),
    ),
    "mulbio-imaging-jepa-base": PretrainedSpec(
        repo_id="mulbio/imaging-jepa-base",
        modality="imaging",
        embed_dim=256,
        shared_dim=256,
        training_datasets=("OASIS-3", "ABIDE I & II"),
    ),
    "mulbio-ehr-jepa-base": PretrainedSpec(
        repo_id="mulbio/ehr-jepa-base",
        modality="ehr",
        embed_dim=256,
        shared_dim=256,
        training_datasets=("MIMIC-IV", "eICU-CRD"),
    ),
    "mulbio-shared-latent-v1": PretrainedSpec(
        repo_id="mulbio/shared-latent-v1",
        modality="latent_space",
        embed_dim=256,
        shared_dim=256,
        training_datasets=("Cross-modal paired bridge alignment",),
    ),
    "mulbio-survival-head-v1": PretrainedSpec(
        repo_id="mulbio/survival-head-v1",
        modality="survival_head",
        embed_dim=256,
        shared_dim=256,
        training_datasets=("MIMIC-IV", "OASIS-3"),
    ),
    # Conditioned decoders: without these, nothing can be synthesised from Z.
    "mulbio-imaging-decoder-v1": PretrainedSpec(
        repo_id="mulbio/imaging-decoder-v1",
        modality="imaging_decoder",
        training_datasets=("OASIS-3", "ADNI", "ABIDE I & II"),
    ),
    "mulbio-ehr-tab-decoder-v1": PretrainedSpec(
        repo_id="mulbio/ehr-tab-decoder-v1",
        modality="tabular_decoder",
        training_datasets=("MIMIC-IV", "eICU-CRD"),
    ),
    "mulbio-ehr-txt-decoder-v1": PretrainedSpec(
        repo_id="mulbio/ehr-txt-decoder-v1",
        modality="text_decoder",
        training_datasets=("MIMIC-IV-Note",),
    ),
    "mulbio-genomic-decoder-v1": PretrainedSpec(
        repo_id="mulbio/genomic-decoder-v1",
        modality="genomic_decoder",
        training_datasets=("1000 Genomes 30x High-Coverage GRCh38",),
    ),
}


def list_models() -> list[PretrainedSpec]:
    """Return metadata specifications for all registered MulBio models.

    Returns:
        List of `PretrainedSpec` entries registered in `MODEL_REGISTRY`.
    """
    return list(MODEL_REGISTRY.values())


def instantiate_architecture(model_id: ModelID) -> nn.Module:
    """Instantiate an uninitialized MulBio PyTorch module matching `model_id`.

    Args:
        model_id: Registered MulBio model identifier.

    Returns:
        Uninitialized `torch.nn.Module` corresponding to `model_id`.

    Raises:
        ValueError: If `model_id` is not present in `MODEL_REGISTRY`.
    """
    if model_id not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_id '{model_id}'. Valid options: {list(MODEL_REGISTRY)}"
        )

    spec = MODEL_REGISTRY[model_id]
    if spec.modality == "genomics":
        return GenomicJEPA(embed_dim=spec.embed_dim)
    if spec.modality == "imaging":
        return ImagingJEPA(embed_dim=spec.embed_dim)
    if spec.modality == "ehr":
        return EHRJEPA(embed_dim=spec.embed_dim)
    if spec.modality.endswith("_decoder"):
        raise ValueError(
            f"'{model_id}' is a conditioned decoder; build it through "
            "`mulbio.pipeline.load_models(decoders=...)`, which knows its output shape."
        )
    if spec.modality == "latent_space":
        return SharedLatentSpace(
            genomic_dim=spec.embed_dim,
            imaging_dim=spec.embed_dim,
            ehr_dim=spec.embed_dim,
            shared_dim=spec.shared_dim,
        )
    return CensoredSurvivalHead(latent_dim=spec.shared_dim)


def download_weights(
    model_id: ModelID,
    revision: str = "main",
    cache_dir: Path | str | None = None,
    token: str | None = None,
) -> Path:
    """Download pretrained `.safetensors` weights for `model_id` from Hugging Face Hub.

    Args:
        model_id: Registered MulBio model identifier.
        revision: Git branch, tag, or commit hash on Hugging Face Hub.
        cache_dir: Optional directory path where weights should be cached locally.
        token: Optional Hugging Face token for private/gated model repositories.

    Returns:
        Local `Path` pointing to the downloaded `.safetensors` checkpoint.

    Raises:
        ValueError: If `model_id` is not registered in `MODEL_REGISTRY`.
    """
    if model_id not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_id '{model_id}'. Valid options: {list(MODEL_REGISTRY)}"
        )

    spec = MODEL_REGISTRY[model_id]
    downloaded = hf_hub_download(
        repo_id=spec.repo_id,
        filename=spec.filename,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        token=token,
    )
    return Path(downloaded)


def load_pretrained(
    model_id: ModelID,
    device: str | torch.device = "cpu",
    revision: str = "main",
    cache_dir: Path | str | None = None,
    strict: bool = True,
) -> nn.Module:
    """Download weights from Hugging Face Hub and return an initialized MulBio model.

    Args:
        model_id: Registered MulBio model identifier.
        device: Target PyTorch device (`"cpu"`, `"cuda"`, or `"mps"`).
        revision: Hugging Face Hub branch, tag, or commit SHA.
        cache_dir: Optional local cache directory override.
        strict: Enforce exact state-dict parameter key matching.

    Returns:
        Initialized PyTorch module moved to `device` and set to `.eval()` mode.
    """
    model = instantiate_architecture(model_id)
    ckpt_path = download_weights(
        model_id=model_id, revision=revision, cache_dir=cache_dir
    )
    state_dict = load_file(str(ckpt_path), device=str(device))
    model.load_state_dict(state_dict, strict=strict)
    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Hugging Face Hub CADD lookup table mirror (download & upload)
# ---------------------------------------------------------------------------

DEFAULT_CADD_HF_REPO = "mulbio/cadd-grch38-v1.7"
DEFAULT_CADD_HF_FILENAME = "cached_lookup_SNVs.tsv.gz"


def parse_cadd_hf_spec(spec: str) -> tuple[str, str]:
    """Parse `'hf'`, `'hf:<org>/<repo>'`, or `'hf:<org>/<repo>:<filename>'` into `(repo_id, filename)`.

    The bare `'hf'` form resolves against `MULBIO_CADD_HF_REPO` and
    `MULBIO_CADD_HF_FILENAME` when those are set, falling back to
    `DEFAULT_CADD_HF_REPO` and `DEFAULT_CADD_HF_FILENAME`. That is how a site
    points the pipeline at an internal mirror without editing code or configs.

    Args:
        spec: The specification string. Case-insensitive in its `hf` prefix, and
            surrounding whitespace in the repo and filename parts is stripped.

    Returns:
        A `(repo_id, filename)` pair.

    Raises:
        ValueError: If `spec` is not an `hf` specification. Callers that accept
            several source kinds should test with `is_cadd_auto_spec` first
            rather than relying on this to classify for them.
    """
    import os

    s = spec.strip()
    if s.lower() == "hf":
        repo = os.environ.get("MULBIO_CADD_HF_REPO", "").strip() or DEFAULT_CADD_HF_REPO
        fname = os.environ.get("MULBIO_CADD_HF_FILENAME", "").strip() or DEFAULT_CADD_HF_FILENAME
        return repo, fname
    if not s.lower().startswith("hf:"):
        raise ValueError(f"Not a Hugging Face CADD spec: {spec!r}")
    rest = s[3:].strip()
    if ":" in rest:
        repo_part, fname_part = rest.split(":", 1)
        return repo_part.strip(), fname_part.strip() or DEFAULT_CADD_HF_FILENAME
    return rest, os.environ.get("MULBIO_CADD_HF_FILENAME", "").strip() or DEFAULT_CADD_HF_FILENAME


def download_cadd_from_hf(
    spec: str = "hf",
    *,
    revision: str = "main",
    cache_dir: Path | str | None = None,
    token: str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Download and cache a CADD lookup TSV from Hugging Face Hub (tries dataset repo, then model repo).

    A pre-cached table avoids the ~81.5 GB whole-genome download that the
    upstream CADD release requires, which is the usual reason to go through the
    Hub at all.

    Args:
        spec: An `hf` specification as accepted by `parse_cadd_hf_spec`.
        revision: Git revision in the repository -- a branch, tag or commit.
            Pin this to a commit for a reproducible build; `main` can move
            underneath a cohort that was annotated earlier.
        cache_dir: Where to cache the download. None uses the Hub's own cache.
            Point this off the home partition when the table is large.
        token: Hub access token for a private repository. None uses the ambient
            credentials, so a logged-in environment needs nothing here.
        local_files_only: When True, resolve only from the local cache and never
            reach the network. Use this for an offline or air-gapped run; it
            raises rather than silently returning a stale file if the cache
            misses.

    Returns:
        Path to the cached TSV on local disk.

    Raises:
        RuntimeError: If the file could not be fetched as either a dataset or a
            model repository. The message carries the last underlying error,
            which is what distinguishes a missing file from an auth failure or,
            under `local_files_only`, a cache miss.
    """
    repo_id, filename = parse_cadd_hf_spec(spec)
    last_err: Exception | None = None
    for repo_type in ("dataset", "model"):
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type=repo_type,
                revision=revision,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
                token=token,
                local_files_only=local_files_only,
            )
            return Path(downloaded)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(
        f"Failed to fetch CADD table {filename!r} from Hugging Face repo {repo_id!r}: {last_err}"
    ) from last_err


def _norm_cadd_chrom(chrom: str | int) -> str:
    if isinstance(chrom, int):
        if chrom == 23:
            return "X"
        if chrom == 24:
            return "Y"
        return str(chrom)
    c = str(chrom).strip()
    return c[3:] if c.lower().startswith("chr") else c


def download_cadd_chrom_from_hf(
    chrom: str | int,
    spec: str = "hf",
    *,
    revision: str = "main",
    cache_dir: Path | str | None = None,
    token: str | None = None,
    local_files_only: bool = False,
) -> tuple[Path, Path | None]:
    """Download and cache a single chromosome CADD shard (`bgzip/chr<C>.tsv.gz` + optional `.tbi`).

 Args:
     chrom: Chromosome identifier (`1`–`22`, `23`/`X`, `24`/`Y`, with or without `chr` prefix).
     spec: An `hf` specification as accepted by `parse_cadd_hf_spec`.
     revision: Git revision in the repository (branch, tag, or commit).
     cache_dir: Optional local cache directory; defaults to the Hub cache.
     token: Optional Hub access token for a private repository.
     local_files_only: When True, resolve only from the local cache without network access.

 Returns:
     A `(tsv_gz_path, tbi_path)` pair on local disk (`tbi_path` is `None` if no index exists).

 Raises:
     RuntimeError: If the chromosome shard cannot be fetched from either a dataset or model repo.
 """
    from mulbio.data.cadd_hf import get_cadd_cache_dir

    target_dir = (
        Path(cache_dir).expanduser() if cache_dir is not None else get_cadd_cache_dir()
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    repo_id, _ = parse_cadd_hf_spec(spec)
    c = _norm_cadd_chrom(chrom)
    gz_rel = f"bgzip/chr{c}.tsv.gz"
    tbi_rel = f"bgzip/chr{c}.tsv.gz.tbi"
    cache_str = str(cache_dir) if cache_dir is not None else None

    last_err: Exception | None = None
    for repo_type in ("dataset", "model"):
        try:
            gz_local = Path(
                hf_hub_download(local_dir=str(target_dir), 
                    repo_id=repo_id,
                    filename=gz_rel,
                    repo_type=repo_type,
                    revision=revision,
                    cache_dir=cache_str,
                    token=token,
                    local_files_only=local_files_only,
                )
            )
            tbi_local: Path | None = None
            try:
                tbi_local = Path(
                    hf_hub_download(local_dir=str(target_dir), 
                        repo_id=repo_id,
                        filename=tbi_rel,
                        repo_type=repo_type,
                        revision=revision,
                        cache_dir=cache_str,
                        token=token,
                        local_files_only=local_files_only,
                    )
                )
            except Exception:  # noqa: BLE001
                tbi_local = None
            return gz_local, tbi_local
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(
        f"Failed to fetch CADD shard {gz_rel!r} from Hugging Face repo {repo_id!r}: {last_err}"
    ) from last_err


def upload_cadd_to_hf(
    local_path: Path | str,
    repo_id: str | None = None,
    *,
    filename: str | None = None,
    repo_type: str = "dataset",
    private: bool = True,
    token: str | None = None,
) -> str:
    """Upload a local CADD lookup TSV (and optional `.tbi` index) to Hugging Face Hub.

    The companion to `download_cadd_from_hf`: this is how a cohort-scoped subset,
    built once, is shared so collaborators do not each rebuild it. A sibling
    `.tbi` index is uploaded alongside the table when one exists next to it, since
    the table is of little use for range queries without it.

    Args:
        local_path: The TSV to upload. Its sibling `<name>.tbi` is included when
            present.
        repo_id: Destination repository as `<org>/<name>`. None falls back to the
            configured default, as `parse_cadd_hf_spec` resolves it.
        filename: Name to store the table under. None keeps the local filename,
            which is what `download_cadd_from_hf` will later look for -- rename
            only if the consuming spec names the new filename too.
        repo_type: `dataset` or `model`. A lookup table is data, so the default
            is `dataset`; the download path tries dataset first for that reason.
        private: Whether to create the repository private. Left True by default
            because CADD's own licence restricts redistribution -- make a
            repository public only if the licence for its contents allows it.
        token: Hub access token with write permission. None uses the ambient
            credentials.

    Returns:
        An `hf:<repo>:<filename>` specification naming what was uploaded. This is
        the exact string to hand back to `download_cadd_from_hf` or
        `ensure_cadd_table`, so it can be pasted straight into a config -- it is
        not a browser URL.
    """
    import os

    from huggingface_hub import HfApi

    src = Path(local_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Local CADD file not found: {src}")

    target_repo = (
        (repo_id or os.environ.get("MULBIO_CADD_HF_REPO", "")).strip()
        or DEFAULT_CADD_HF_REPO
    )
    target_name = (filename or src.name).strip()
    api = HfApi(token=token)
    api.create_repo(repo_id=target_repo, repo_type=repo_type, private=private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(src),
        path_in_repo=target_name,
        repo_id=target_repo,
        repo_type=repo_type,
        commit_message=f"Upload CADD lookup table {target_name}",
    )
    tbi = Path(f"{src}.tbi")
    if tbi.is_file():
        api.upload_file(
            path_or_fileobj=str(tbi),
            path_in_repo=f"{target_name}.tbi",
            repo_id=target_repo,
            repo_type=repo_type,
            commit_message=f"Upload CADD tabix index {target_name}.tbi",
        )
    return f"hf:{target_repo}:{target_name}"
