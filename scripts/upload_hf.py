#!/usr/bin/env python3
"""
scripts/upload_hf.py

Interactive in-shell Curses TUI & CLI publisher for uploading trained MulBio
checkpoints to Hugging Face Hub (`mulbio/*` or custom `<namespace>/*`) with:

  1. Auto-Discovery & `MODEL_REGISTRY` Slot Matching:
     Scans `checkpoints/` for Stage-1 JEPA trunks (`jepa_*.safetensors`, `model_best.*`),
     Stage-2 fusion bundles (`fusion_predictor.pt`), Stage-3A/3B spatial autoencoders &
     rectified-flow decoders (`spatial_ae_*.safetensors`, `rectified_flow_*.safetensors`),
     and Stage-3 CVAE decoders (`cvae_*.pt`, `decoders_stage3.pt`).
  2. Live Tensor X-Ray & Sparkline Inspector:
     Computes parameter counts, dtype breakdown, per-layer L2 RMS weight sparklines
     (` ▁▂▃▄▅▆▇█`), NaN/Inf/dead-layer diagnostics, and architecture round-trip checks
     against `mulbio.hub` / `mulbio.pipeline`.
  3. DUA & UK Biobank Pre-Flight Governance Guard:
     - Converts `.pt` checkpoints (and unpacks `fusion_predictor.pt` / `cvae_*.pt`) into
       zero-pickle `model.safetensors` with provenance headers.
     - Never uploads `splits_seed*.json` or raw subject identifiers; strips local VM
       paths and 7-digit UKB-like EID patterns from exported `config.json`.
     - Flags generative decoders trained on UK Biobank cohorts and enforces private
       staging unless explicitly overridden.
  4. Auto-Generated Hugging Face Model Cards (`README.md`) & Audit Log:
     Generates YAML-frontmatter model cards with `mulbio` Python & CLI snippets,
     inferred architecture specs, Stage-4 benchmark summaries (when present), and
     synthetic/DUA governance disclosures. Logs uploads to `logs/hf_uploads.jsonl`.

Interactive Controls:
  - Up / Down (or k / j)      : Move cursor across discovered checkpoints
  - Space                     : Toggle selection `[x]` for batch staging / upload
  - a / n                     : Select all non-blocked / Select none
  - Tab (or 1 / 2 / 3)        : Switch Inspector tab (1=X-Ray, 2=Governance, 3=Model Card)
  - [ / ]                     : Scroll right-hand inspector pane up / down
  - o                         : Set Hugging Face namespace / org (e.g. `mulbio` or username)
  - r                         : Override target repo slug for highlighted checkpoint
  - v                         : Toggle repository visibility (`PRIVATE` vs `PUBLIC`)
  - p                         : Toggle `create_pr` mode (open HF Pull Request vs direct push)
  - b                         : Edit target branch / revision (default: `main`)
  - m                         : Edit commit message
  - e                         : Toggle showing intermediate `model_epoch_*` snapshots
  - t                         : Enter / update Hugging Face token (masked, optional 0600 save)
  - d                         : Dry-run stage selected bundles to `dist/hf_staging/`
  - u (or Enter)              : Upload selected models to Hugging Face Hub
  - R                         : Rescan `checkpoints/` directory
  - q / Esc                   : Quit

Usage:
    python3 scripts/upload_hf.py
    python3 scripts/upload_hf.py --list
    python3 scripts/upload_hf.py --stage-only --namespace mleming
    python3 scripts/upload_hf.py --push --private --namespace mulbio
"""
from __future__ import annotations

import argparse
import curses
import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _p in (SRC_DIR, REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mulbio._env import install_hint  # noqa: E402

try:
    from mulbio.hub import MODEL_REGISTRY, PretrainedSpec  # noqa: E402
    from mulbio.pipeline import infer_architecture  # noqa: E402
except ImportError:
    MODEL_REGISTRY = {}  # type: ignore[assignment]
    PretrainedSpec = Any  # type: ignore[assignment,misc]

    def _count_layers_fb(sd: dict[str, torch.Tensor], prefix: str) -> int | None:
        idx = {
            int(k[len(prefix) + 8 :].split(".", 1)[0])
            for k in sd
            if k.startswith(prefix + ".layers.")
            and k[len(prefix) + 8 :].split(".", 1)[0].isdigit()
        }
        return max(idx) + 1 if idx else None

    def infer_architecture(model_id: str, sd: dict[str, torch.Tensor]) -> dict[str, Any]:  # type: ignore[misc]
        kw: dict[str, Any] = {}
        if "context_encoder.token_embedder.token_embed.weight" in sd:
            emb = sd["context_encoder.token_embedder.token_embed.weight"]
            kw["vocab_size"], kw["embed_dim"] = int(emb.shape[0]), int(emb.shape[1])
            d = _count_layers_fb(sd, "context_encoder.trunk")
            if d:
                kw["depth"] = d
            pd = _count_layers_fb(sd, "predictor.blocks")
            if pd:
                kw["predictor_depth"] = pd
        elif "context_encoder.patch_proj.weight" in sd:
            proj = sd["context_encoder.patch_proj.weight"]
            kw["embed_dim"] = int(proj.shape[0])
            kw["patch_size"] = max(1, round(float(int(proj.shape[1])) ** (1.0 / 3.0)))
            d = _count_layers_fb(sd, "context_encoder.encoder")
            if d:
                kw["depth"] = d
        elif "context_encoder.code_embed.weight" in sd:
            emb = sd["context_encoder.code_embed.weight"]
            kw["vocab_size"], kw["embed_dim"] = int(emb.shape[0]), int(emb.shape[1])
            d = _count_layers_fb(sd, "context_encoder.encoder")
            if d:
                kw["depth"] = d
        elif "manifold_mean" in sd:
            d = int(sd["manifold_mean"].shape[0])
            kw.update(genomic_dim=d, imaging_dim=d, ehr_dim=d, shared_dim=d)
        return kw


DEFAULT_CKPT_DIR = REPO_ROOT / "checkpoints"
DEFAULT_STAGING_DIR = REPO_ROOT / "dist" / "hf_staging"
DEFAULT_EVAL_DIR = REPO_ROOT / "results"
UPLOAD_LOG_PATH = REPO_ROOT / "logs" / "hf_uploads.jsonl"
SECRETS_ENV_PATH = Path.home() / ".config" / "mulbio" / "secrets.env"

SPARK_CHARS = " ▁▂▃▄▅▆▇█"
EPOCH_CKPT_RE = re.compile(r"^model_epoch_\d+\.(safetensors|pt)$")
SEVEN_DIGIT_EID_RE = re.compile(r"(?<![0-9A-Za-z_])[1-9][0-9]{6}(?![0-9A-Za-z_])")
SUBJECT_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{3}_S_\d{4}\b"),  # ADNI PTID (e.g. 002_S_0413)
    re.compile(r"\bOAS\d{1,2}_?\d{4,}\b"),  # OASIS ID
    re.compile(
        r"\b(?:HG|NA)\d{5}\b"
    ),  # 1000 Genomes sample ID (flagged if leaked in splits)
)
UKB_COHORT_TOKENS = {"ukb", "uk_biobank", "ukbiobank", "uk-biobank"}
GENERATIVE_CATEGORIES = {
    "imaging_decoder",
    "tabular_decoder",
    "text_decoder",
    "genomic_decoder",
    "spatial_ae",
    "rectified_flow",
}

_TORCH_TO_ST_DTYPE: dict[torch.dtype, str] = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float64: "F64",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}
_ST_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    v: k for k, v in _TORCH_TO_ST_DTYPE.items()
}


# ---------------------------------------------------------------------------
# Safetensors I/O (native `safetensors` wheel with spec-compliant pure fallback)
# ---------------------------------------------------------------------------
def _format_hf_error(exc: BaseException) -> str:
    """Format a Hugging Face Hub exception into a single informative line,
    prioritizing the HTTP status and server message over the leading Request ID."""
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    raw = str(exc) or exc.__class__.__name__

    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    useful = [
        ln
        for ln in lines
        if not ln.startswith(("(Request ID:", "For more information check:", "Cannot access content at:"))
    ]
    msg = " — ".join(useful[:2]) if useful else " ".join(lines)
    if status is not None and str(status) not in msg:
        msg = f"HTTP {status}: {msg}"
    return msg


def save_safetensors_file(
    tensors: dict[str, torch.Tensor],
    out_path: Path,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write `tensors` as a `.safetensors` file using `safetensors` or pure-Python spec writer."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    clean_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}

    try:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        save_file(clean_tensors, str(out_path), metadata=clean_meta or None)
        return out_path
    except ImportError:
        pass

    # Spec-compliant pure-Python writer: [uint64_le header_size][UTF-8 JSON header][raw tensor bytes]
    header: dict[str, Any] = {}
    if clean_meta:
        header["__metadata__"] = clean_meta

    chunks: list[bytes] = []
    offset = 0
    for name in sorted(clean_tensors.keys()):
        t = clean_tensors[name]
        if t.dtype not in _TORCH_TO_ST_DTYPE:
            t = t.float()
        st_dtype = _TORCH_TO_ST_DTYPE[t.dtype]
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.int16).numpy().tobytes()
        else:
            raw = t.numpy().tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(t.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (8 - (len(header_bytes) % 8)) % 8
    if pad_len:
        header_bytes += b" " * pad_len

    with open(out_path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)
    return out_path


def load_safetensors_file(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Read `(state_dict, metadata)` from a `.safetensors` file."""
    try:
        from safetensors import safe_open  # type: ignore[import-not-found]

        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        return tensors, meta
    except ImportError:
        pass

    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"Corrupt safetensors file (too short): {path}")
    (header_len,) = struct.unpack("<Q", data[:8])
    header_end = 8 + header_len
    if header_end > len(data):
        raise ValueError(f"Corrupt safetensors header length in {path}")
    header = json.loads(data[8:header_end].decode("utf-8"))
    meta = {str(k): str(v) for k, v in (header.pop("__metadata__", None) or {}).items()}
    body = memoryview(data)[header_end:]

    import numpy as np

    np_dtype_map = {
        "F32": np.float32,
        "F16": np.float16,
        "F64": np.float64,
        "I64": np.int64,
        "I32": np.int32,
        "I16": np.int16,
        "I8": np.int8,
        "U8": np.uint8,
        "BOOL": np.bool_,
    }
    tensors = {}
    for name, info in header.items():
        st_dt = info["dtype"]
        shape = tuple(int(s) for s in info["shape"])
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        buf = bytes(body[start:end])
        if st_dt == "BF16":
            arr_u16 = np.frombuffer(buf, dtype=np.int16).copy()
            t = torch.from_numpy(arr_u16).view(torch.bfloat16).reshape(shape)
        else:
            arr: np.ndarray[Any, Any] = np.frombuffer(buf, dtype=np_dtype_map[st_dt]).copy()
            t = torch.from_numpy(arr).to(_ST_TO_TORCH_DTYPE[st_dt]).reshape(shape)
        tensors[name] = t
    return tensors, meta


# ---------------------------------------------------------------------------
# Credentials & Git / Environment Metadata
# ---------------------------------------------------------------------------
def _git_info() -> tuple[str, bool]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        ).stdout.strip()
        dirty_out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        ).stdout.strip()
        return (sha or "unknown", bool(dirty_out))
    except Exception:
        return ("unknown", False)


def _mulbio_version() -> str:
    try:
        import mulbio

        return str(getattr(mulbio, "__version__", "0.1.6"))
    except Exception:
        return "0.1.6"


def load_hf_token(explicit_token: str | None = None) -> tuple[str | None, str]:
    """Resolve HF token from CLI arg, env vars, `~/.config/mulbio/secrets.env` (0600), or HF cache."""
    if explicit_token and explicit_token.strip():
        return explicit_token.strip(), "cli"

    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val, f"env:{env_key}"

    if SECRETS_ENV_PATH.is_file():
        mode = stat.S_IMODE(SECRETS_ENV_PATH.stat().st_mode)
        if (mode & 0o077) == 0:
            for raw_line in SECRETS_ENV_PATH.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                k, v = line.split("=", 1)
                if k.strip() in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                    tok = v.strip().strip('"').strip("'")
                    if tok:
                        return tok, "secrets.env"

    try:
        from huggingface_hub import get_token  # type: ignore[import-not-found]

        cached = get_token()
        if cached:
            return str(cached).strip(), "hf_cache"
    except Exception:
        pass

    fallback_cache = Path.home() / ".cache" / "huggingface" / "token"
    if fallback_cache.is_file():
        tok = fallback_cache.read_text(encoding="utf-8").strip()
        if tok:
            return tok, "hf_cache"

    return None, "none"


def save_hf_token_to_secrets(token: str) -> Path:
    """Persist `HF_TOKEN` into `~/.config/mulbio/secrets.env` with strict `0600` permissions."""
    SECRETS_ENV_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if SECRETS_ENV_PATH.is_file():
        for raw in SECRETS_ENV_PATH.read_text(encoding="utf-8").splitlines():
            stripped = raw.strip()
            key_part = (
                stripped[7:].strip() if stripped.startswith("export ") else stripped
            )
            if key_part.startswith(("HF_TOKEN=", "HUGGING_FACE_HUB_TOKEN=")):
                continue
            lines.append(raw)
    lines.append(f'HF_TOKEN="{token.strip()}"')
    SECRETS_ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(SECRETS_ENV_PATH, 0o600)
    return SECRETS_ENV_PATH


def probe_hf_whoami(token: str | None) -> tuple[str | None, list[str], str | None]:
    """Query Hugging Face `whoami` when token & network are available. Never raises."""
    if not token:
        return None, [], "No HF token configured"
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        info = HfApi(token=token).whoami()
        user = str(info.get("name") or info.get("user") or "authenticated")
        orgs = [
            str(o.get("name"))
            for o in (info.get("orgs") or [])
            if isinstance(o, dict) and o.get("name")
        ]
        return user, orgs, None
    except ImportError:
        return None, [], "huggingface_hub not installed"
    except Exception as exc:
        return None, [], f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Checkpoint Inspection, Architecture Inference & Governance Pre-Flight
# ---------------------------------------------------------------------------
@dataclass
class AuditFinding:
    level: str  # "PASS", "WARN", "BLOCK"
    code: str
    message: str


@dataclass
class PublishCandidate:
    cand_id: str
    source_path: Path
    subkey: str | None
    display_name: str
    stage_label: str
    category: str
    arch_class: str
    registry_model_id: str | None
    default_repo_slug: str
    custom_repo_slug: str | None = None
    state_dict: dict[str, torch.Tensor] = field(default_factory=dict, repr=False)
    extra_safetensors: dict[str, dict[str, torch.Tensor]] = field(
        default_factory=dict, repr=False
    )
    inferred_hparams: dict[str, Any] = field(default_factory=dict)
    cohorts: list[str] = field(default_factory=list)
    split_counts: dict[str, int] = field(default_factory=dict)
    training_metrics: dict[str, float] = field(default_factory=dict)
    sanitized_config: dict[str, Any] = field(default_factory=dict)
    param_count: int = 0
    tensor_count: int = 0
    disk_bytes: int = 0
    dtypes_summary: str = ""
    layer_rms: list[tuple[str, float]] = field(default_factory=list)
    sparkline: str = ""
    nan_tensors: int = 0
    inf_tensors: int = 0
    zero_tensors: int = 0
    roundtrip_ok: bool | None = None
    roundtrip_note: str = ""
    findings: list[AuditFinding] = field(default_factory=list)
    is_epoch_snapshot: bool = False
    selected: bool = False
    #: What the weights were trained on, carried from the source checkpoint. Without
    #: this a published model cannot say whether it saw patients or planted factors,
    #: and a downloader has no way to tell -- the weights look identical either way.
    data_provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def repo_slug(self) -> str:
        return self.custom_repo_slug or self.default_repo_slug

    def repo_id(self, namespace: str) -> str:
        slug = self.repo_slug
        if "/" in slug:
            return slug
        return f"{namespace}/{slug}"

    @property
    def verdict(self) -> str:
        levels = {f.level for f in self.findings}
        if "BLOCK" in levels:
            return "BLOCK"
        if "WARN" in levels:
            return "WARN"
        return "PASS"

    @property
    def requires_private_ukb(self) -> bool:
        has_ukb = any(c.lower() in UKB_COHORT_TOKENS for c in self.cohorts)
        return has_ukb and (self.category in GENERATIVE_CATEGORIES)


def _is_tensor_state_dict(obj: Any) -> bool:
    return (
        isinstance(obj, dict)
        and bool(obj)
        and all(isinstance(v, torch.Tensor) for v in obj.values())
    )


def _build_sparkline(values: list[float], width: int = 28) -> str:
    if not values:
        return ""
    if len(values) > width:
        step = len(values) / float(width)
        binned = [values[min(len(values) - 1, int(i * step))] for i in range(width)]
    else:
        binned = list(values)
    positives = [math.log10(max(v, 1e-8)) for v in binned]
    lo, hi = min(positives), max(positives)
    span = max(hi - lo, 1e-6)
    chars: list[str] = []
    for val, raw in zip(positives, binned, strict=True):
        if raw <= 1e-12:
            chars.append(SPARK_CHARS[0])
        else:
            idx = 1 + int(round(((val - lo) / span) * (len(SPARK_CHARS) - 2)))
            chars.append(SPARK_CHARS[max(1, min(len(SPARK_CHARS) - 1, idx))])
    return "".join(chars)


def _classify_state_dict(
    sd: dict[str, torch.Tensor],
    hint_name: str = "",
) -> tuple[str, str, str | None, str, str, dict[str, Any]]:
    """Return `(stage_label, category, registry_model_id, repo_slug, arch_class, hparams)`."""
    keys = set(sd.keys())
    low_hint = hint_name.lower()

    if any(k.startswith("velocity_net.") for k in keys) and any(
        k.startswith("spatial_ae.") for k in keys
    ):
        w0 = sd.get("spatial_ae.encoder.0.weight")
        s_dims = (w0.dim() - 2) if isinstance(w0, torch.Tensor) else 3
        anat = "chest-2d" if (s_dims == 2 or "chest" in low_hint) else "brain-3d"
        cond_w = sd.get("velocity_net.cond_mlp.0.weight")
        jepa_dim = int(cond_w.shape[1]) if isinstance(cond_w, torch.Tensor) else 256
        lat_ch = (
            int(sd["velocity_net.in_conv.weight"].shape[1])
            if "velocity_net.in_conv.weight" in sd
            else 4
        )
        return (
            "Stage 3B",
            "rectified_flow",
            None,
            f"imaging-rectified-flow-{anat}",
            "SpatialLatentRectifiedFlow",
            {"spatial_dims": s_dims, "latent_channels": lat_ch, "jepa_dim": jepa_dim},
        )

    if (
        any(k.startswith("encoder.0.") for k in keys)
        and any(k.startswith("decoder.0.") for k in keys)
        and "fc_mu.weight" not in keys
    ):
        w0 = sd["encoder.0.weight"]
        s_dims = w0.dim() - 2
        base_ch = int(w0.shape[0])
        lat_ch = int(sd["decoder.0.weight"].shape[1])
        strides = [
            k
            for k, t in sd.items()
            if k.startswith("encoder.")
            and k.endswith(".weight")
            and t.dim() >= 4
            and int(t.shape[-1]) == 4
        ]
        down = 2 ** len(strides)
        anat = "chest-2d" if (s_dims == 2 or "chest" in low_hint) else "brain-3d"
        return (
            "Stage 3A",
            "spatial_ae",
            None,
            f"spatial-ae-{anat}",
            "ImagingSpatialAutoencoder",
            {
                "spatial_dims": s_dims,
                "base_ch": base_ch,
                "latent_channels": lat_ch,
                "downsample_factor": down,
            },
        )

    if "context_encoder.token_embedder.token_embed.weight" in keys:
        hp = infer_architecture("mulbio-genomic-jepa-base", sd)
        return (
            "Stage 1",
            "genomics",
            "mulbio-genomic-jepa-base",
            "genomic-jepa-base",
            "GenomicJEPA",
            hp,
        )

    if "context_encoder.patch_proj.weight" in keys:
        hp = infer_architecture("mulbio-imaging-jepa-base", sd)
        slug = "imaging-jepa-chest" if "chest" in low_hint else "imaging-jepa-base"
        reg_id = None if "chest" in low_hint else "mulbio-imaging-jepa-base"
        return ("Stage 1", "imaging", reg_id, slug, "ImagingJEPA", hp)

    if "context_encoder.code_embed.weight" in keys:
        hp = infer_architecture("mulbio-ehr-jepa-base", sd)
        has_bert = any(k.startswith("text_embedder.") for k in keys)
        if has_bert or "txt" in low_hint:
            hp["pretrained_text_trunk"] = has_bert
        slug = "ehr-txt-jepa-base" if "txt" in low_hint else "ehr-jepa-base"
        reg_id = "mulbio-ehr-jepa-base" if slug == "ehr-jepa-base" else None
        return ("Stage 1", "ehr", reg_id, slug, "EHRJEPA", hp)

    if "manifold_mean" in keys or any(k.startswith("world_dynamics.") for k in keys):
        hp = infer_architecture("mulbio-shared-latent-v1", sd)
        return (
            "Stage 2",
            "latent_space",
            "mulbio-shared-latent-v1",
            "shared-latent-v1",
            "SharedLatentSpace",
            hp,
        )

    if any(k.startswith("dec_conv.") for k in keys) and "dec_fc.weight" in keys:
        hp = infer_architecture("mulbio-imaging-decoder-v1", sd)
        return (
            "Stage 3",
            "imaging_decoder",
            "mulbio-imaging-decoder-v1",
            "imaging-decoder-v1",
            "ImagingLatentCVAE",
            hp,
        )

    if "val_head.weight" in keys and "mask_logit_head.weight" in keys:
        hp = infer_architecture("mulbio-ehr-tab-decoder-v1", sd)
        return (
            "Stage 3",
            "tabular_decoder",
            "mulbio-ehr-tab-decoder-v1",
            "ehr-tab-decoder-v1",
            "TabularLatentCVAE",
            hp,
        )

    if "macro_logit_head.weight" in keys and "dosage_head.weight" in keys:
        hp = infer_architecture("mulbio-genomic-decoder-v1", sd)
        return (
            "Stage 3",
            "genomic_decoder",
            "mulbio-genomic-decoder-v1",
            "genomic-decoder-v1",
            "GenomicWindowLatentCVAE",
            hp,
        )

    if "tok_emb.weight" in keys and "latent_proj.1.weight" in keys:
        hp = infer_architecture("mulbio-ehr-txt-decoder-v1", sd)
        return (
            "Stage 3",
            "text_decoder",
            "mulbio-ehr-txt-decoder-v1",
            "ehr-txt-decoder-v1",
            "LatentTextDecoder",
            hp,
        )

    if any("hazard" in k or "bin_edges" in k for k in keys) or "survival" in low_hint:
        w = next((t for t in sd.values() if t.dim() == 2), None)
        hp = {"latent_dim": int(w.shape[1])} if isinstance(w, torch.Tensor) else {}
        return (
            "Stage 2/4",
            "survival_head",
            "mulbio-survival-head-v1",
            "survival-head-v1",
            "CensoredSurvivalHead",
            hp,
        )

    stem = re.sub(r"[^a-z0-9._-]+", "-", low_hint).strip("-") or "custom-model"
    return ("Custom", "custom", None, stem, "PyTorchModule", {})


def _sanitize_config_dict(raw_cfg: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Strip local filesystem paths, raw split lists, and subject IDs from config JSON."""
    dropped_notes: list[str] = []
    path_keys = {
        "split_file",
        "tier_root",
        "preprocessed_root",
        "output_dir",
        "tracking_uri",
        "pages_out",
        "fusion_checkpoint",
        "encoder_checkpoint",
        "encoder_checkpoints",
        "loaded_sources",
    }

    def _clean(obj: Any, key_name: str = "") -> Any:
        if isinstance(obj, dict):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                if k in path_keys:
                    dropped_notes.append(f"scrubbed local path key `{k}`")
                    continue
                if k in (
                    "splits",
                    "train_subjects",
                    "val_subjects",
                    "test_subjects",
                    "subject_ids",
                ):
                    dropped_notes.append(f"scrubbed subject list `{k}`")
                    continue
                out[k] = _clean(v, k)
            return out
        if isinstance(obj, list):
            return [_clean(item, key_name) for item in obj]
        if isinstance(obj, str):
            # Redact absolute host paths (/home/..., /Users/..., /tmp/...)
            if obj.startswith(
                ("/home/", "/Users/", "/tmp/", "/var/", "/mnt/", "/opt/")
            ):
                dropped_notes.append(f"redacted absolute path in `{key_name}`")
                return Path(obj).name
        return obj

    cleaned = _clean(raw_cfg)
    return cleaned, sorted(set(dropped_notes))


_SAFE_NUMERIC_AUDIT_KEYS: frozenset[str] = frozenset(
    {
        "num_parameters",
        "total_parameters",
        "trainable_parameters",
        "param_count",
        "parameter_count",
        "n_params",
        "num_params",
        "file_size",
        "file_size_bytes",
        "size_bytes",
        "num_bytes",
        "checkpoint_bytes",
        "vocab_size",
        "num_tokens",
        "num_samples",
        "global_step",
        "step",
        "seed",
    }
)


def _strip_safe_numeric_json_fields(text: str) -> str:
    """Return a copy of JSON `text` with safe integer/float metadata fields redacted
    before running the 7-digit UKB EID regex scanner (prevents false positives on
    parameter counts and byte sizes while still auditing all strings/paths/IDs)."""
    try:
        obj = json.loads(text)
    except Exception:  # noqa: BLE001
        return text

    def _scrub(node: object) -> object:
        if isinstance(node, dict):
            out: dict[object, object] = {}
            for k, v in node.items():
                ks = str(k).strip().lower()
                if (
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and (
                        ks in _SAFE_NUMERIC_AUDIT_KEYS
                        or ks.endswith(("_params", "_parameters", "_bytes", "_size_bytes", "_param_count"))
                    )
                ):
                    continue
                if ks == "git_commit" and isinstance(v, str) and re.fullmatch(r"[0-9a-fA-F]{7,40}(\+dirty)?", v):
                    continue
                if ks == "sha256" and isinstance(v, dict) and all(
                    isinstance(h, str) and re.fullmatch(r"[0-9a-fA-F]{64}", h) for h in v.values()
                ):
                    continue
                out[k] = _scrub(v)
            return out
        if isinstance(node, list):
            return [_scrub(x) for x in node]
        return node

    try:
        return json.dumps(_scrub(obj))
    except Exception:  # noqa: BLE001
        return text


def _scan_text_for_id_leaks(text: str) -> list[str]:
    if isinstance(text, str) and text.lstrip().startswith(('{', '[')):
        text = _strip_safe_numeric_json_fields(text)
    hits: list[str] = []
    eids = SEVEN_DIGIT_EID_RE.findall(text)
    if eids:
        hits.append(f"7-digit UKB-like identifier pattern (e.g. {eids[0]})")
    for pat in SUBJECT_ID_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(f"subject accession pattern `{m.group(0)}`")
    return hits


def _verify_module_roundtrip(
    reg_id: str | None,
    category: str,
    hparams: dict[str, Any],
    sd: dict[str, torch.Tensor],
) -> tuple[bool | None, str]:
    """Instantiate the target MulBio PyTorch module on CPU and test strict `load_state_dict`."""
    try:
        module: nn.Module | None = None
        if category == "genomics":
            from mulbio.models.genomic_jepa import GenomicJEPA

            module = GenomicJEPA(**hparams)
        elif category == "imaging":
            from mulbio.models.imaging_jepa import ImagingJEPA

            module = ImagingJEPA(**hparams)
        elif category == "ehr":
            if hparams.get("pretrained_text_trunk"):
                return (
                    True,
                    "EHRJEPA + frozen HF text_embedder (verified tensor prefixes)",
                )
            from mulbio.models.ehr_jepa import EHRJEPA

            clean_hp = {
                k: v
                for k, v in hparams.items()
                if k in ("vocab_size", "embed_dim", "depth")
            }
            module = EHRJEPA(**clean_hp)
        elif category == "latent_space":
            from mulbio.models.latent_space import SharedLatentSpace

            dim = int(hparams.get("shared_dim", 256))
            module = SharedLatentSpace(
                genomic_dim=int(hparams.get("genomic_dim", dim)),
                imaging_dim=int(hparams.get("imaging_dim", dim)),
                ehr_dim=int(hparams.get("ehr_dim", dim)),
                shared_dim=dim,
            )
        elif category == "spatial_ae":
            from mulbio.models.spatial_autoencoder import (
                infer_spatial_autoencoder_from_state_dict,
            )

            module = infer_spatial_autoencoder_from_state_dict(sd)
        elif category == "imaging_decoder":
            from mulbio.models.cvae_decoders import ImagingLatentCVAE

            fc_w = sd.get("dec_fc.weight")
            dec_ch_w = sd.get("dec_conv.0.weight")
            if isinstance(fc_w, torch.Tensor) and isinstance(dec_ch_w, torch.Tensor):
                s_dims = dec_ch_w.dim() - 2
                dec_ch = int(dec_ch_w.shape[0])
                base_ch = dec_ch // 4
                cells = int(fc_w.shape[0]) // max(1, dec_ch)
                b_grid = round(cells ** (1.0 / s_dims)) * 16
                nuis = int(sd["fc_mu.weight"].shape[0])
                jepa = int(fc_w.shape[1]) - nuis
                module = ImagingLatentCVAE(
                    spatial_dims=s_dims,  # type: ignore[arg-type]
                    base_grid=b_grid,
                    jepa_dim=jepa,
                    nuisance_dim=nuis,
                    base_ch=base_ch,
                )
        elif category == "tabular_decoder":
            from mulbio.models.cvae_decoders import TabularLatentCVAE

            n_feat = int(sd["val_head.weight"].shape[0])
            nuis = int(sd["fc_mu.weight"].shape[0])
            hid = int(sd["decoder.0.weight"].shape[0])
            jepa = int(sd["decoder.0.weight"].shape[1]) - nuis
            module = TabularLatentCVAE(
                num_features=n_feat, jepa_dim=jepa, nuisance_dim=nuis, hidden_dim=hid
            )

        if module is None:
            if (
                reg_id
                and reg_id in MODEL_REGISTRY
                and not category.endswith("_decoder")
            ):
                from mulbio.hub import instantiate_architecture

                module = instantiate_architecture(reg_id)  # type: ignore[arg-type]
            else:
                return None, "Custom/composite architecture (state_dict schema valid)"

        missing, unexpected = module.load_state_dict(sd, strict=False)
        if missing:
            return False, f"Missing {len(missing)} key(s), e.g. {missing[:2]}"
        if unexpected:
            return (
                True,
                f"Loaded cleanly ({len(unexpected)} extra buffer/projector key(s))",
            )
        return True, f"Exact strict=True match on {type(module).__name__}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _populate_audit_and_xray(cand: PublishCandidate) -> None:
    sd = cand.state_dict
    cand.tensor_count = len(sd)
    cand.param_count = sum(int(t.numel()) for t in sd.values())

    dtype_counts: dict[str, int] = {}
    rms_rows: list[tuple[str, float]] = []
    nan_c = inf_c = zero_c = 0

    for name, t in sd.items():
        dt_lbl = str(t.dtype).replace("torch.", "")
        dtype_counts[dt_lbl] = dtype_counts.get(dt_lbl, 0) + int(t.numel())
        tf = t.detach().float()
        if not bool(torch.isfinite(tf).all()):
            if bool(torch.isnan(tf).any()):
                nan_c += 1
            if bool(torch.isinf(tf).any()):
                inf_c += 1
            rms = 0.0
        else:
            rms = float(torch.sqrt(tf.pow(2).mean()).item()) if tf.numel() > 0 else 0.0
            if tf.numel() >= 4 and float(tf.abs().max().item()) == 0.0:
                zero_c += 1
        if t.dim() >= 2 or name.endswith(".weight"):
            rms_rows.append((name, rms))

    if not rms_rows:
        rms_rows = [
            (k, float(v.detach().float().abs().mean().item()))
            for k, v in list(sd.items())[:16]
        ]

    total_el = max(1, cand.param_count)
    cand.dtypes_summary = ", ".join(
        f"{dt} ({cnt * 100.0 / total_el:.0f}%)"
        for dt, cnt in sorted(dtype_counts.items(), key=lambda kv: -kv[1])
    )
    cand.layer_rms = rms_rows
    cand.sparkline = _build_sparkline([r for _, r in rms_rows], width=28)
    cand.nan_tensors = nan_c
    cand.inf_tensors = inf_c
    cand.zero_tensors = zero_c

    findings: list[AuditFinding] = []

    if cand.tensor_count == 0 or cand.param_count == 0:
        findings.append(
            AuditFinding(
                "BLOCK", "EMPTY_WEIGHTS", "State dict contains zero parameters."
            )
        )
    if nan_c > 0 or inf_c > 0:
        findings.append(
            AuditFinding(
                "BLOCK",
                "NON_FINITE",
                f"Found {nan_c} NaN and {inf_c} Inf tensor(s) in weights.",
            )
        )
    else:
        findings.append(
            AuditFinding(
                "PASS", "FINITE_WEIGHTS", "All tensors are finite (0 NaN, 0 Inf)."
            )
        )

    # Untrained / all-zero check (note: AdaGN/residual out_conv zero-inits a handful of layers legitimately)
    if cand.tensor_count >= 4 and zero_c >= cand.tensor_count - 1:
        findings.append(
            AuditFinding(
                "BLOCK",
                "ALL_ZERO",
                "Nearly all tensors are identically zero (untrained checkpoint).",
            )
        )

    if cand.source_path.suffix == ".safetensors":
        findings.append(
            AuditFinding(
                "PASS",
                "SAFETENSORS_NATIVE",
                "Source is already zero-pickle `.safetensors`.",
            )
        )
    else:
        findings.append(
            AuditFinding(
                "PASS",
                "SAFETENSORS_CONVERT",
                f"Will convert `{cand.source_path.name}` -> zero-pickle `model.safetensors` before upload.",
            )
        )

    # Check sanitized config JSON for any accidental subject IDs or 7-digit EIDs
    cfg_json_str = json.dumps(cand.sanitized_config, sort_keys=True)
    leaks = _scan_text_for_id_leaks(cfg_json_str)
    if leaks:
        findings.append(
            AuditFinding(
                "BLOCK",
                "ID_LEAK",
                f"Config metadata contains potential ID leak: {', '.join(leaks)}",
            )
        )
    else:
        findings.append(
            AuditFinding(
                "PASS",
                "NO_SUBJECT_IDS",
                "Zero subject IDs or 7-digit EID patterns in exported metadata (`splits_seed*.json` excluded).",
            )
        )

    if cand.requires_private_ukb:
        findings.append(
            AuditFinding(
                "WARN",
                "UKB_GENERATIVE_POLICY",
                "Generative decoder lists UK Biobank in cohorts: verify UKB third-party weights exemption & keep PRIVATE.",
            )
        )

    ok_rt, note_rt = _verify_module_roundtrip(
        cand.registry_model_id, cand.category, cand.inferred_hparams, sd
    )
    cand.roundtrip_ok = ok_rt
    cand.roundtrip_note = note_rt
    if ok_rt is False:
        findings.append(
            AuditFinding(
                "WARN", "ARCH_MISMATCH", f"Module round-trip warning: {note_rt}"
            )
        )
    elif ok_rt is True:
        findings.append(AuditFinding("PASS", "ARCH_ROUNDTRIP", note_rt))

    cand.findings = findings


def _read_sibling_context(
    ckpt_path: Path,
) -> tuple[list[str], dict[str, int], dict[str, Any]]:
    """Extract cohort names, split COUNTS ONLY (never IDs!), and sanitized config from sibling JSONs."""
    parent = ckpt_path.parent
    cohorts: list[str] = []
    split_counts: dict[str, int] = {}
    sanitized_cfg: dict[str, Any] = {}

    cfg_p = parent / "config_resolved.json"
    if cfg_p.is_file():
        try:
            raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            if isinstance(raw_cfg, dict):
                sanitized_cfg, _ = _sanitize_config_dict(raw_cfg)
                ds = (raw_cfg.get("data") or {}).get("dataset") or (
                    raw_cfg.get("data") or {}
                ).get("datasets")
                if isinstance(ds, str):
                    cohorts.extend([c.strip() for c in ds.split(",") if c.strip()])
                elif isinstance(ds, list):
                    cohorts.extend([str(c).strip() for c in ds if str(c).strip()])
        except Exception:
            pass

    for sp_file in sorted(parent.glob("splits_seed*.json")):
        try:
            sp_obj = json.loads(sp_file.read_text(encoding="utf-8"))
            if isinstance(sp_obj, dict):
                ds_lbl = sp_obj.get("dataset")
                if isinstance(ds_lbl, str) and ds_lbl:
                    for part in ds_lbl.split("+"):
                        if part.strip():
                            cohorts.append(part.strip())
                splits_map = sp_obj.get("splits")
                if isinstance(splits_map, dict):
                    for fold in ("train", "val", "test"):
                        if isinstance(splits_map.get(fold), list):
                            split_counts[fold] = len(splits_map[fold])
        except Exception:
            pass

    return sorted(set(cohorts)), split_counts, sanitized_cfg


def _read_source_provenance(path: Path) -> dict[str, Any]:
    """The `data_provenance` block a checkpoint carries, in either storage format.

    safetensors keeps it in string metadata and `.pt` in the top-level dict; both are
    written by `trainer.save_checkpoint`. Returns `{}` when the file records none, which
    is how every checkpoint written before stamping existed will read.
    """
    try:
        if path.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(path), framework="pt") as handle:
                meta = handle.metadata() or {}
            raw = meta.get("data_provenance")
            return dict(json.loads(raw)) if raw else {}
        obj = torch.load(path, map_location="cpu", weights_only=False)
        block = obj.get("data_provenance") if isinstance(obj, dict) else None
        return dict(block) if isinstance(block, dict) else {}
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError):
        return {}


def discover_publish_candidates(
    ckpt_root: Path = DEFAULT_CKPT_DIR,
) -> list[PublishCandidate]:
    """Scan `ckpt_root` for `.safetensors` and `.pt` files and build audited `PublishCandidate` items."""
    if not ckpt_root.is_dir():
        return []

    all_files = sorted(
        [
            p
            for p in ckpt_root.rglob("*")
            if p.is_file() and p.suffix in (".safetensors", ".pt")
        ],
        key=lambda p: (
            p.parent.as_posix(),
            0 if p.suffix == ".safetensors" else 1,
            p.name,
        ),
    )

    # Deduplicate same-stem `.safetensors` + `.pt` in the same directory, and skip `model_final`
    # when an identical `jepa_<head>` already exists in the same folder.
    seen_stems: set[tuple[Path, str]] = set()
    by_dir_names: dict[Path, set[str]] = {}
    for p in all_files:
        by_dir_names.setdefault(p.parent, set()).add(p.stem)

    candidates: list[PublishCandidate] = []
    for fpath in all_files:
        if fpath.name.startswith("splits_seed"):
            continue
        dir_stems = by_dir_names.get(fpath.parent, set())
        if fpath.stem == "model_final" and any(
            s.startswith("jepa_") for s in dir_stems
        ):
            continue
        key_stem = (fpath.parent, fpath.stem)
        if key_stem in seen_stems:
            continue
        seen_stems.add(key_stem)

        is_epoch = bool(EPOCH_CKPT_RE.match(fpath.name))
        disk_bytes = fpath.stat().st_size
        rel_hint = f"{fpath.parent.name}/{fpath.stem}"
        sib_cohorts, sib_splits, sib_cfg = _read_sibling_context(fpath)

        try:
            if fpath.suffix == ".safetensors":
                sd, st_meta = load_safetensors_file(fpath)
                stage_lbl, cat, reg_id, slug, arch_cls, hp = _classify_state_dict(
                    sd, rel_hint
                )
                cand = PublishCandidate(
                    cand_id=str(fpath.relative_to(ckpt_root)),
                    source_path=fpath,
                    subkey=None,
                    display_name=str(fpath.relative_to(ckpt_root)),
                    stage_label=stage_lbl,
                    category=cat,
                    arch_class=arch_cls,
                    registry_model_id=reg_id,
                    default_repo_slug=slug,
                    state_dict=sd,
                    inferred_hparams=hp,
                    cohorts=sib_cohorts,
                    split_counts=sib_splits,
                    sanitized_config=sib_cfg
                    or ({"safetensors_metadata": st_meta} if st_meta else {}),
                    disk_bytes=disk_bytes,
                    is_epoch_snapshot=is_epoch,
                )
                _populate_audit_and_xray(cand)
                candidates.append(cand)
                continue

            # `.pt` checkpoint or multi-component Stage 2 / Stage 3 bundle
            raw_obj = torch.load(fpath, map_location="cpu", weights_only=False)
        except Exception as exc:
            err_cand = PublishCandidate(
                cand_id=str(fpath.relative_to(ckpt_root)),
                source_path=fpath,
                subkey=None,
                display_name=str(fpath.relative_to(ckpt_root)),
                stage_label="Unreadable",
                category="error",
                arch_class="CorruptCheckpoint",
                registry_model_id=None,
                default_repo_slug=fpath.stem,
                disk_bytes=disk_bytes,
                is_epoch_snapshot=is_epoch,
                findings=[
                    AuditFinding("BLOCK", "LOAD_ERROR", f"{type(exc).__name__}: {exc}")
                ],
            )
            candidates.append(err_cand)
            continue

        # Case A: Stage 2 `fusion_predictor.pt` bundle
        if (
            isinstance(raw_obj, dict)
            and "latent_space" in raw_obj
            and "fusion" in raw_obj
        ):
            ls_sd = raw_obj["latent_space"]
            extra_sd: dict[str, torch.Tensor] = {}
            for k, v in (raw_obj.get("fusion") or {}).items():
                if isinstance(v, torch.Tensor):
                    extra_sd[f"fusion.{k}"] = v
            for k, v in (raw_obj.get("adapters") or {}).items():
                if isinstance(v, torch.Tensor):
                    extra_sd[f"adapters.{k}"] = v

            coh_map = raw_obj.get("cohort_subjects") or {}
            cohs = sorted(set(sib_cohorts) | set(coh_map.keys()))
            metrics: dict[str, float] = {}
            if isinstance(raw_obj.get("final_loss"), (int, float)):
                metrics["stage2_final_loss"] = float(raw_obj["final_loss"])

            meta_cfg, _ = _sanitize_config_dict(
                {
                    "stage": raw_obj.get("stage", "stage2_fusion_predictor"),
                    "modalities": raw_obj.get("modalities", []),
                    "latent_dim": raw_obj.get("latent_dim", 256),
                    "head_specs": raw_obj.get("head_specs", {}),
                    "cohort_subject_counts": coh_map,
                }
            )
            stage_lbl, cat, reg_id, slug, arch_cls, hp = _classify_state_dict(
                ls_sd, rel_hint
            )
            cand = PublishCandidate(
                cand_id=f"{fpath.relative_to(ckpt_root)}#latent_space",
                source_path=fpath,
                subkey="latent_space",
                display_name=f"{fpath.relative_to(ckpt_root)} [SharedLatent + Fusion]",
                stage_label="Stage 2",
                category=cat,
                arch_class=arch_cls,
                registry_model_id=reg_id,
                default_repo_slug=slug,
                state_dict=ls_sd,
                extra_safetensors=(
                    {"stage2_fusion_adapters.safetensors": extra_sd} if extra_sd else {}
                ),
                inferred_hparams=hp,
                cohorts=cohs,
                split_counts=sib_splits,
                training_metrics=metrics,
                sanitized_config=meta_cfg,
                disk_bytes=disk_bytes,
                is_epoch_snapshot=is_epoch,
            )
            _populate_audit_and_xray(cand)
            candidates.append(cand)
            continue

        # Case B: Stage 3 multi-decoder bundle `decoders_stage3.pt`
        if isinstance(raw_obj, dict) and isinstance(raw_obj.get("decoders"), dict):
            coh_map = raw_obj.get("cohort_subjects") or {}
            cohs = sorted(set(sib_cohorts) | set(coh_map.keys()))
            elbos = raw_obj.get("elbo_losses") or {}
            age0s = raw_obj.get("age_plus_0_identity_mse") or {}
            for mod_key, dec_sd in raw_obj["decoders"].items():
                # Skip if sibling `cvae_<mod_key>.pt` is already in the same directory
                if (fpath.parent / f"cvae_{mod_key}.pt").is_file():
                    continue
                if not _is_tensor_state_dict(dec_sd):
                    continue
                stage_lbl, cat, reg_id, slug, arch_cls, hp = _classify_state_dict(
                    dec_sd, f"cvae_{mod_key}"
                )
                m_metrics: dict[str, float] = {}
                if isinstance(elbos.get(mod_key), (int, float)):
                    m_metrics["elbo_loss"] = float(elbos[mod_key])
                if isinstance(age0s.get(mod_key), (int, float)):
                    m_metrics["age_plus_0_identity_mse"] = float(age0s[mod_key])
                cand = PublishCandidate(
                    cand_id=f"{fpath.relative_to(ckpt_root)}#decoders.{mod_key}",
                    source_path=fpath,
                    subkey=f"decoders.{mod_key}",
                    display_name=f"{fpath.relative_to(ckpt_root)} [decoder:{mod_key}]",
                    stage_label=stage_lbl,
                    category=cat,
                    arch_class=arch_cls,
                    registry_model_id=reg_id,
                    default_repo_slug=slug,
                    state_dict=dec_sd,
                    inferred_hparams=hp,
                    cohorts=cohs,
                    training_metrics=m_metrics,
                    sanitized_config={
                        "modality": mod_key,
                        "latent_dim": raw_obj.get("latent_dim", 256),
                    },
                    disk_bytes=disk_bytes,
                )
                _populate_audit_and_xray(cand)
                candidates.append(cand)
            continue

        # Case C: Single-model `.pt` (raw state_dict or wrapper dict with `state_dict` / `model_state_dict`)
        sd_extracted: dict[str, torch.Tensor] | None = None
        metrics_c: dict[str, float] = {}
        extra_cfg = dict(sib_cfg)
        if _is_tensor_state_dict(raw_obj):
            sd_extracted = raw_obj
        elif isinstance(raw_obj, dict):
            for k_cand in ("state_dict", "model_state_dict", "model"):
                if _is_tensor_state_dict(raw_obj.get(k_cand)):
                    sd_extracted = raw_obj[k_cand]
                    break
            for mk in ("elbo_loss", "age_plus_0_identity_mse", "best_loss", "val_loss"):
                if isinstance(raw_obj.get(mk), (int, float)):
                    metrics_c[mk] = float(raw_obj[mk])
            wrapper_meta = {
                k: v
                for k, v in raw_obj.items()
                if k not in ("state_dict", "model_state_dict", "model")
                and not isinstance(v, torch.Tensor)
            }
            if wrapper_meta:
                cleaned_w, _ = _sanitize_config_dict(wrapper_meta)
                extra_cfg.update(cleaned_w)

        if sd_extracted is None:
            candidates.append(
                PublishCandidate(
                    cand_id=str(fpath.relative_to(ckpt_root)),
                    source_path=fpath,
                    subkey=None,
                    display_name=str(fpath.relative_to(ckpt_root)),
                    stage_label="Unknown",
                    category="unknown",
                    arch_class="UnrecognizedDict",
                    registry_model_id=None,
                    default_repo_slug=fpath.stem,
                    disk_bytes=disk_bytes,
                    is_epoch_snapshot=is_epoch,
                    findings=[
                        AuditFinding(
                            "BLOCK",
                            "NO_STATE_DICT",
                            "Could not locate a tensor state_dict in `.pt` file.",
                        )
                    ],
                )
            )
            continue

        stage_lbl, cat, reg_id, slug, arch_cls, hp = _classify_state_dict(
            sd_extracted, rel_hint
        )
        cand = PublishCandidate(
            cand_id=str(fpath.relative_to(ckpt_root)),
            source_path=fpath,
            subkey=None,
            display_name=str(fpath.relative_to(ckpt_root)),
            stage_label=stage_lbl,
            category=cat,
            arch_class=arch_cls,
            registry_model_id=reg_id,
            default_repo_slug=slug,
            state_dict=sd_extracted,
            inferred_hparams=hp,
            cohorts=sib_cohorts,
            split_counts=sib_splits,
            training_metrics=metrics_c,
            sanitized_config=extra_cfg,
            disk_bytes=disk_bytes,
            is_epoch_snapshot=is_epoch,
        )
        _populate_audit_and_xray(cand)
        candidates.append(cand)

    # Pre-select the primary non-epoch, non-blocked `jepa_*` / `shared-latent` / `spatial_ae` / `rectified_flow` / `cvae_*`
    seen_slugs: set[str] = set()
    for c in candidates:
        if c.is_epoch_snapshot or c.verdict == "BLOCK":
            continue
        if c.source_path.stem.startswith("model_best") and any(
            o.source_path.parent == c.source_path.parent
            and o.source_path.stem.startswith("jepa_")
            for o in candidates
        ):
            continue
        if c.default_repo_slug not in seen_slugs:
            c.selected = True
            seen_slugs.add(c.default_repo_slug)

    # Read the training-data provenance off each source checkpoint once, here, rather
    # than at the six places a candidate is constructed. A checkpoint written before
    # stamping existed reports `unknown`, which is allowed but visible.
    for c in candidates:
        try:
            c.data_provenance = _read_source_provenance(c.source_path)
        except Exception:  # noqa: BLE001 - provenance must never block discovery
            c.data_provenance = {}

    return candidates


# ---------------------------------------------------------------------------
# Model Card (`README.md`) Generator & Local Bundle Stager
# ---------------------------------------------------------------------------
def _pipeline_tag_for_category(category: str) -> str:
    if category in ("genomics", "imaging", "ehr", "latent_space"):
        return "feature-extraction"
    if category in ("imaging_decoder", "spatial_ae", "rectified_flow"):
        return "unconditional-image-generation"
    if category == "survival_head":
        return "tabular-classification"
    return "other"


def generate_model_card(cand: PublishCandidate, namespace: str) -> str:
    """Build a complete Hugging Face Model Card (`README.md`) with YAML frontmatter."""
    repo_id = cand.repo_id(namespace)
    git_sha, git_dirty = _git_info()
    ver = _mulbio_version()
    p_tag = _pipeline_tag_for_category(cand.category)

    reg_spec: PretrainedSpec | None = (
        MODEL_REGISTRY.get(cand.registry_model_id)  # type: ignore[arg-type]
        if cand.registry_model_id in MODEL_REGISTRY
        else None
    )
    cohorts_display = (
        ", ".join(cand.cohorts)
        if cand.cohorts
        else (
            ", ".join(reg_spec.training_datasets)
            if reg_spec and reg_spec.training_datasets
            else "Multi-cohort MulBio Tier-3"
        )
    )

    tags = [
        "mulbio",
        "jepa",
        "pytorch",
        "safetensors",
        "biomedical-world-model",
        cand.category.replace("_", "-"),
    ]
    tags_yaml = "\n".join(f"  - {t}" for t in dict.fromkeys(tags))

    hparams_rows = [
        f"| **Architecture** | `{cand.arch_class}` |",
        f"| **Pipeline Stage** | {cand.stage_label} (`{cand.category}`) |",
        f"| **Parameters** | {cand.param_count:,} ({cand.tensor_count:,} tensors) |",
        f"| **Tensor Dtypes** | {cand.dtypes_summary or 'float32'} |",
        f"| **Training Cohorts** | {cohorts_display} |",
        f"| **MulBio Version** | `{ver}` (commit `{git_sha}{'+dirty' if git_dirty else ''}`) |",
    ]
    for hk, hv in sorted(cand.inferred_hparams.items()):
        hparams_rows.append(f"| **`{hk}`** | `{hv}` |")
    if cand.split_counts:
        sp_str = ", ".join(f"{k}={v:,}" for k, v in cand.split_counts.items())
        hparams_rows.append(f"| **Subject Split Counts** | {sp_str} |")
    for mk, mv in sorted(cand.training_metrics.items()):
        hparams_rows.append(f"| **`{mk}`** | `{mv:.6g}` |")

    if cand.registry_model_id and not cand.category.endswith("_decoder"):
        usage_py = (
            "```python\n"
            "from mulbio.hub import load_pretrained\n\n"
            f'model = load_pretrained("{cand.registry_model_id}", device="cpu")\n'
            "```"
        )
    else:
        usage_py = (
            "```python\n"
            "from huggingface_hub import hf_hub_download\n"
            "from safetensors.torch import load_file\n\n"
            f'ckpt = hf_hub_download(repo_id="{repo_id}", filename="model.safetensors")\n'
            "state_dict = load_file(ckpt)\n"
            "```"
        )

    extra_files_note = ""
    if cand.extra_safetensors:
        extra_names = ", ".join(f"`{n}`" for n in sorted(cand.extra_safetensors))
        extra_files_note = (
            f"\n### Companion Artifacts\n\n"
            f"This repository also ships {extra_names} containing the zero-pickle Stage-2 "
            f"`ModalityFusionBlock` and per-modality residual adapter weights.\n"
        )

    return (
        f"---\n"
        f"license: apache-2.0\n"
        f"library_name: mulbio\n"
        f"pipeline_tag: {p_tag}\n"
        f"tags:\n"
        f"{tags_yaml}\n"
        f"---\n\n"
        f"# {repo_id}\n\n"
        f"Pretrained **{cand.arch_class}** checkpoint for [`mulbio`](https://github.com/mleming/mulbio), "
        f"an open-source multimodal biomedical world model mapping 3D/2D medical imaging, whole-genome "
        f"sequencing, structured longitudinal EHR, and clinical notes onto a continuous-time shared patient manifold.\n\n"
        f"## Model Specification\n\n"
        f"| Property | Value |\n"
        f"| :--- | :--- |\n" + "\n".join(hparams_rows) + "\n\n"
        f"## Quick Start\n\n"
        f"{usage_py}\n"
        f"{extra_files_note}\n"
        f"## Data Governance & Privacy Disclosure\n\n"
        f"* **Zero participant data:** This repository contains learned neural network weights (`model.safetensors`) "
        f"and sanitized architecture configuration metadata only. No raw, preprocessed, or pseudonymized "
        f"participant-level clinical, imaging, or genomic records (and no subject identifier lists) are included.\n"
        f"* **Zero-pickle serialization:** All weights are distributed strictly in `.safetensors` format.\n"
        f"* **Intended use:** Research and methodological benchmarking only; not cleared for clinical diagnosis.\n"
    )


def stage_candidate_bundle(
    cand: PublishCandidate,
    namespace: str,
    staging_root: Path = DEFAULT_STAGING_DIR,
) -> Path:
    """Export an upload-ready folder (`model.safetensors`, `config.json`, `README.md`) to disk."""
    if cand.verdict == "BLOCK":
        reasons = "; ".join(f.message for f in cand.findings if f.level == "BLOCK")
        raise ValueError(
            f"Refusing to stage blocked checkpoint '{cand.display_name}': {reasons}"
        )

    repo_id = cand.repo_id(namespace)
    safe_dir_name = repo_id.replace("/", "__")
    bundle_dir = staging_root / safe_dir_name
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    git_sha, git_dirty = _git_info()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    st_meta = {
        "format": "pt",
        "mulbio_version": _mulbio_version(),
        "git_commit": f"{git_sha}{'+dirty' if git_dirty else ''}",
        "arch_class": cand.arch_class,
        "category": cand.category,
        "registry_model_id": cand.registry_model_id or "",
        "exported_at_utc": now_iso,
    }
    # Staging writes fresh metadata, which would otherwise drop the training-data
    # provenance the trainer stamped and leave a published model unable to say whether
    # it saw patients. `data_source` is lifted out so a reader need not parse JSON to
    # answer the only question that gates use.
    if cand.data_provenance:
        st_meta["data_provenance"] = json.dumps(cand.data_provenance, sort_keys=True)
        st_meta["data_source"] = str(cand.data_provenance.get("source", "unknown"))

    weights_path = save_safetensors_file(
        cand.state_dict, bundle_dir / "model.safetensors", metadata=st_meta
    )
    sha256_hex = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    extra_hashes: dict[str, str] = {}
    for fname, extra_sd in sorted(cand.extra_safetensors.items()):
        ep = save_safetensors_file(extra_sd, bundle_dir / fname, metadata=st_meta)
        extra_hashes[fname] = hashlib.sha256(ep.read_bytes()).hexdigest()

    config_payload = {
        "repo_id": repo_id,
        "registry_model_id": cand.registry_model_id,
        "architectures": [cand.arch_class],
        "stage": cand.stage_label,
        "category": cand.category,
        "inferred_hparams": cand.inferred_hparams,
        "param_count": cand.param_count,
        "tensor_count": cand.tensor_count,
        "cohorts": cand.cohorts,
        "split_subject_counts": cand.split_counts,
        "training_metrics": cand.training_metrics,
        "sha256": {"model.safetensors": sha256_hex, **extra_hashes},
        "provenance": st_meta,
        "training_config": cand.sanitized_config,
    }
    cfg_text = json.dumps(config_payload, indent=2, sort_keys=True) + "\n"
    leaks = _scan_text_for_id_leaks(cfg_text)
    if leaks:
        shutil.rmtree(bundle_dir, ignore_errors=True)
        raise ValueError(
            f"Aborted staging `{repo_id}`: ID leak detected in config.json ({', '.join(leaks)})"
        )

    (bundle_dir / "config.json").write_text(cfg_text, encoding="utf-8")
    (bundle_dir / "README.md").write_text(
        generate_model_card(cand, namespace), encoding="utf-8"
    )
    return bundle_dir


def upload_candidate_to_hub(
    cand: PublishCandidate,
    *,
    namespace: str,
    token: str | None,
    private: bool,
    revision: str = "main",
    create_pr: bool = False,
    commit_message: str | None = None,
    staging_root: Path = DEFAULT_STAGING_DIR,
    api_client: Any | None = None,
    allow_public_ukb: bool = False,
) -> dict[str, Any]:
    """Stage `cand` and push it to Hugging Face Hub via `HfApi`, recording a receipt."""
    if cand.requires_private_ukb and not private and not allow_public_ukb:
        raise PermissionError(
            f"Refusing PUBLIC upload of `{cand.display_name}`: generative decoder lists UK Biobank "
            "in training cohorts. Switch visibility to PRIVATE (`v` in TUI / `--private`) or pass "
            "`--allow-public-ukb` only if you hold an explicit UK Biobank exemption."
        )

    bundle_dir = stage_candidate_bundle(
        cand, namespace=namespace, staging_root=staging_root
    )
    repo_id = cand.repo_id(namespace)

    if api_client is None:
        try:
            from huggingface_hub import HfApi  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Uploading to Hugging Face Hub requires `huggingface-hub`.\n"
                + install_hint("huggingface-hub", rerun="python3 scripts/upload_hf.py")
            ) from exc
        if not token:
            raise RuntimeError(
                "No Hugging Face write token found. Press `t` in the TUI, export `HF_TOKEN`, "
                "or store `HF_TOKEN=...` in `~/.config/mulbio/secrets.env` (chmod 600)."
            )
        api_client = HfApi(token=token)

    api_client.create_repo(
        repo_id=repo_id, repo_type="model", private=bool(private), exist_ok=True
    )
    msg = (
        commit_message
        or f"Upload {cand.arch_class} ({cand.param_count:,} params) via MulBio"
    )
    commit_info = api_client.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(bundle_dir),
        revision=revision,
        commit_message=msg,
        create_pr=bool(create_pr),
    )

    url = str(
        getattr(commit_info, "commit_url", "")
        or getattr(commit_info, "pr_url", "")
        or f"https://huggingface.co/{repo_id}"
    )
    receipt = {
        "uploaded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_id": repo_id,
        "private": bool(private),
        "revision": revision,
        "create_pr": bool(create_pr),
        "source_checkpoint": str(cand.source_path),
        "arch_class": cand.arch_class,
        "param_count": cand.param_count,
        "staged_bundle": str(bundle_dir),
        "url": url,
    }
    UPLOAD_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(UPLOAD_LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(receipt) + "\n")
    return receipt


# ---------------------------------------------------------------------------
# Interactive Split-Pane Curses TUI
# ---------------------------------------------------------------------------
@dataclass
class UploaderTUIState:
    ckpt_root: Path
    staging_root: Path
    all_candidates: list[PublishCandidate]
    namespace: str = "mulbio"
    private: bool = True
    create_pr: bool = False
    revision: str = "main"
    commit_message: str = ""
    show_epochs: bool = False
    cursor: int = 0
    left_scroll: int = 0
    right_tab: int = 1  # 1=X-Ray, 2=Governance, 3=Model Card
    right_scroll: int = 0
    token: str | None = None
    token_source: str = "none"
    hf_user: str | None = None
    hf_orgs: list[str] = field(default_factory=list)
    hf_auth_note: str | None = None
    status_line: str = (
        "Ready. Space toggles models, Tab switches inspector, d stages locally, u uploads."
    )

    @property
    def visible_candidates(self) -> list[PublishCandidate]:
        if self.show_epochs:
            return self.all_candidates
        non_ep = [c for c in self.all_candidates if not c.is_epoch_snapshot]
        return non_ep if non_ep else self.all_candidates

    @property
    def current(self) -> PublishCandidate | None:
        vis = self.visible_candidates
        if not vis:
            return None
        self.cursor = max(0, min(self.cursor, len(vis) - 1))
        return vis[self.cursor]

    @property
    def selected_candidates(self) -> list[PublishCandidate]:
        return [
            c for c in self.visible_candidates if c.selected and c.verdict != "BLOCK"
        ]


def _safe_addnstr(
    win: curses.window, y: int, x: int, text: str, max_chars: int, attr: int = 0
) -> None:
    if max_chars <= 0:
        return
    h, w = win.getmaxyx()
    if y < 0 or y >= h or x < 0 or x >= w:
        return
    limit = min(max_chars, w - x - (1 if y == h - 1 else 0))
    if limit <= 0:
        return
    try:
        win.addnstr(y, x, text, limit, attr)
    except curses.error:
        pass


def _prompt_bottom(
    stdscr: curses.window,
    prompt: str,
    default: str = "",
    secret: bool = False,
) -> str | None:
    """Inline bottom-bar editor supporting Backspace, Esc cancel, and masked secret entry."""
    h, w = stdscr.getmaxyx()
    buf = list(default)
    try:
        curses.curs_set(1)
    except curses.error:
        pass

    while True:
        shown = ("*" * len(buf)) if secret else "".join(buf)
        line = f" {prompt} {shown}"
        _safe_addnstr(
            stdscr,
            h - 1,
            0,
            line.ljust(max(1, w - 1)),
            w - 1,
            curses.A_REVERSE | curses.A_BOLD,
        )
        cur_x = min(w - 2, len(f" {prompt} ") + len(shown))
        try:
            stdscr.move(h - 1, max(0, cur_x))
        except curses.error:
            pass
        stdscr.refresh()

        ch = stdscr.getch()
        if ch == 27:  # Esc
            res = None
            break
        if ch in (10, 13, curses.KEY_ENTER):
            res = "".join(buf).strip()
            break
        if ch in (curses.KEY_BACKSPACE, 127, 8):
            if buf:
                buf.pop()
        elif ch == 21:  # Ctrl+U clears buffer
            buf.clear()
        elif 32 <= ch <= 126:
            buf.append(chr(ch))

    try:
        curses.curs_set(0)
    except curses.error:
        pass
    return res


def _confirm_modal(
    stdscr: curses.window, title: str, lines: list[str], c_cyan: int, c_yel: int
) -> bool:
    h, w = stdscr.getmaxyx()
    box_w = min(
        max(52, max((len(s) for s in [title, *lines]), default=40) + 8), max(20, w - 4)
    )
    box_h = min(len(lines) + 6, max(8, h - 2))
    y0 = max(1, (h - box_h) // 2)
    x0 = max(2, (w - box_w) // 2)

    while True:
        for dy in range(box_h):
            border = (
                "+" + "-" * max(0, box_w - 2) + "+"
                if dy in (0, box_h - 1)
                else "|" + " " * max(0, box_w - 2) + "|"
            )
            _safe_addnstr(stdscr, y0 + dy, x0, border, box_w, c_cyan | curses.A_BOLD)
        _safe_addnstr(stdscr, y0 + 1, x0 + 2, title, box_w - 4, c_cyan | curses.A_BOLD)
        for i, ln in enumerate(lines[: max(1, box_h - 5)]):
            _safe_addnstr(stdscr, y0 + 2 + i, x0 + 2, ln, box_w - 4, curses.A_NORMAL)
        _safe_addnstr(
            stdscr,
            y0 + box_h - 2,
            x0 + 2,
            "Press [y / Enter] to confirm, or [n / Esc] to cancel.",
            box_w - 4,
            c_yel | curses.A_BOLD,
        )
        stdscr.refresh()
        k = stdscr.getch()
        if k in (ord("y"), ord("Y"), 10, 13, curses.KEY_ENTER):
            return True
        if k in (ord("n"), ord("N"), ord("q"), 27):
            return False


def _render_right_pane_lines(
    cand: PublishCandidate,
    state: UploaderTUIState,
    pane_w: int,
) -> list[tuple[str, str]]:
    """Return `(text, style_tag)` rows for the active right-pane inspector tab."""
    rows: list[tuple[str, str]] = []
    repo_id = cand.repo_id(state.namespace)
    size_mb = cand.disk_bytes / (1024 * 1024)

    rows.append((f"Target Repo : https://huggingface.co/{repo_id}", "cyan_bold"))
    rows.append((f"Source File : {cand.display_name} ({size_mb:.2f} MB)", "normal"))
    rows.append(
        (
            f"Arch / Slot : {cand.arch_class}  |  Registry: {cand.registry_model_id or 'custom'}",
            "normal",
        )
    )
    rows.append(("-" * max(8, pane_w - 2), "dim"))

    if state.right_tab == 1:
        rows.append(
            (
                f"Parameters  : {cand.param_count:,} across {cand.tensor_count:,} tensor(s)",
                "bold",
            )
        )
        rows.append((f"Dtypes      : {cand.dtypes_summary or 'n/a'}", "normal"))
        rows.append(
            (
                f"Health      : NaN={cand.nan_tensors}  Inf={cand.inf_tensors}  Zero-Layers={cand.zero_tensors}",
                "red_bold" if (cand.nan_tensors or cand.inf_tensors) else "green",
            )
        )
        rows.append(
            (f"Layer RMS   : [{cand.sparkline}] (log10 L2 RMS across depth)", "cyan")
        )
        if cand.inferred_hparams:
            hp_inline = ", ".join(
                f"{k}={v}" for k, v in sorted(cand.inferred_hparams.items())
            )
            rows.append((f"Inferred HP : {hp_inline}", "yellow"))
        if cand.cohorts:
            rows.append((f"Cohorts     : {', '.join(cand.cohorts)}", "normal"))
        if cand.split_counts:
            sp_inline = ", ".join(f"{k}={v:,}" for k, v in cand.split_counts.items())
            rows.append((f"Split Sizes : {sp_inline} (subject IDs stripped)", "normal"))
        if cand.extra_safetensors:
            rows.append(
                (
                    f"Companion   : {', '.join(sorted(cand.extra_safetensors))} (zero-pickle adapters)",
                    "green",
                )
            )
        rows.append(("", "normal"))
        rows.append(("Per-Layer Weight RMS Sample:", "bold"))
        for lname, rms_v in cand.layer_rms[:24]:
            short_n = (
                lname
                if len(lname) <= pane_w - 18
                else ("..." + lname[-(pane_w - 21) :])
            )
            rows.append(
                (f"  {short_n:<{max(12, pane_w - 16)}} {rms_v:>9.4f}", "normal")
            )
        if len(cand.layer_rms) > 24:
            rows.append(
                (
                    f"  ... ({len(cand.layer_rms) - 24} more layers; use [/] to scroll)",
                    "dim",
                )
            )

    elif state.right_tab == 2:
        rows.append(
            (f"Overall Pre-Flight Verdict: [{cand.verdict}]", "verdict:" + cand.verdict)
        )
        rows.append(("", "normal"))
        for f in cand.findings:
            icon = {"PASS": "[PASS]", "WARN": "[WARN]", "BLOCK": "[BLOCK]"}.get(
                f.level, "[INFO]"
            )
            style = {"PASS": "green", "WARN": "yellow_bold", "BLOCK": "red_bold"}.get(
                f.level, "normal"
            )
            rows.append((f"{icon:<7} {f.code}", style))
            # Wrap finding message cleanly to pane width
            words = f.message.split()
            cur = "        "
            for word in words:
                if len(cur) + len(word) + 1 > max(24, pane_w - 2):
                    rows.append((cur, "normal"))
                    cur = "        " + word
                else:
                    cur = cur + (" " if cur.strip() else "") + word
            if cur.strip():
                rows.append((cur, "normal"))
            rows.append(("", "normal"))

        rows.append(("Bundle Files Written on Stage / Upload:", "bold"))
        rows.append(
            (
                "  1. model.safetensors          (zero-pickle weights + provenance header)",
                "cyan",
            )
        )
        for idx_e, ename in enumerate(sorted(cand.extra_safetensors), start=2):
            rows.append(
                (f"  {idx_e}. {ename:<26} (Stage-2 fusion & modality adapters)", "cyan")
            )
        rows.append(
            (
                "  *. config.json                (sanitized hparams, SHA-256, split counts)",
                "cyan",
            )
        )
        rows.append(
            (
                "  *. README.md                  (HF Model Card + UKB/DUA disclosure)",
                "cyan",
            )
        )

    else:
        card = generate_model_card(cand, state.namespace)
        for line in card.splitlines():
            style = (
                "cyan"
                if line.startswith(
                    ("#", "---", "license:", "library_name:", "pipeline_tag:")
                )
                else "normal"
            )
            rows.append((line, style))

    return rows


def run_uploader_tui(state: UploaderTUIState) -> int:
    def _curses_main(stdscr: curses.window) -> int:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        stdscr.keypad(True)

        c_cyan = c_sel = c_yel = c_grn = c_red = c_mag = 0
        if curses.has_colors():
            curses.start_color()
            try:
                curses.use_default_colors()
                curses.init_pair(1, curses.COLOR_CYAN, -1)
                curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_CYAN)
                curses.init_pair(3, curses.COLOR_YELLOW, -1)
                curses.init_pair(4, curses.COLOR_GREEN, -1)
                curses.init_pair(5, curses.COLOR_RED, -1)
                curses.init_pair(6, curses.COLOR_MAGENTA, -1)
                c_cyan = curses.color_pair(1)
                c_sel = curses.color_pair(2) | curses.A_BOLD
                c_yel = curses.color_pair(3)
                c_grn = curses.color_pair(4)
                c_red = curses.color_pair(5)
                c_mag = curses.color_pair(6)
            except curses.error:
                c_sel = curses.A_REVERSE

        style_map = {
            "normal": curses.A_NORMAL,
            "bold": curses.A_BOLD,
            "dim": curses.A_DIM,
            "cyan": c_cyan,
            "cyan_bold": c_cyan | curses.A_BOLD,
            "yellow": c_yel,
            "yellow_bold": c_yel | curses.A_BOLD,
            "green": c_grn | curses.A_BOLD,
            "red_bold": c_red | curses.A_BOLD,
            "verdict:PASS": c_grn | curses.A_BOLD,
            "verdict:WARN": c_yel | curses.A_BOLD,
            "verdict:BLOCK": c_red | curses.A_BOLD,
        }

        while True:
            stdscr.erase()
            h, w = stdscr.getmaxyx()
            vis = state.visible_candidates
            cur = state.current

            # Top header bar
            auth_badge = (
                f"HF: @{state.hf_user} ({state.token_source})"
                if state.hf_user
                else (
                    f"HF: token loaded ({state.token_source})"
                    if state.token
                    else "HF: NO TOKEN [press t]"
                )
            )
            vis_badge = "PRIVATE" if state.private else "PUBLIC"
            pr_badge = "PR" if state.create_pr else f"push->{state.revision}"
            hdr = f" MulBio Hugging Face Hub Publisher  |  Namespace: {state.namespace}/*  |  {vis_badge} ({pr_badge})  |  {auth_badge} "
            _safe_addnstr(
                stdscr,
                0,
                0,
                hdr.ljust(max(1, w - 1)),
                w - 1,
                c_sel if c_sel else curses.A_REVERSE,
            )

            n_sel = len(state.selected_candidates)
            total_mb = sum(c.disk_bytes for c in state.selected_candidates) / (
                1024 * 1024
            )
            sub = (
                f" Checkpoints: {state.ckpt_root.relative_to(REPO_ROOT) if state.ckpt_root.is_relative_to(REPO_ROOT) else state.ckpt_root} "
                f"({len(vis)} shown, {n_sel} selected = {total_mb:.1f} MB)  |  "
                f"Epochs: {'shown' if state.show_epochs else 'hidden'} [e]  |  "
                f"Staging: {state.staging_root.relative_to(REPO_ROOT) if state.staging_root.is_relative_to(REPO_ROOT) else state.staging_root}"
            )
            _safe_addnstr(stdscr, 1, 0, sub, w - 1, c_yel)
            _safe_addnstr(stdscr, 2, 0, "-" * max(1, w - 1), w - 1, curses.A_DIM)

            body_top = 3
            body_bot = max(body_top + 2, h - 3)
            body_rows = max(1, body_bot - body_top)

            left_w = max(34, min(56, int(w * 0.44))) if w >= 84 else max(20, w - 2)
            show_right = w >= 84
            right_x = left_w + 2
            right_w = max(20, w - right_x - 1)

            # Left pane header
            _safe_addnstr(
                stdscr,
                body_top,
                1,
                "DISCOVERED CHECKPOINTS (Space=toggle, a=all, n=none)",
                left_w - 1,
                c_cyan | curses.A_BOLD,
            )

            list_top = body_top + 1
            list_avail = max(1, body_rows - 1)
            if not vis:
                _safe_addnstr(
                    stdscr,
                    list_top + 1,
                    2,
                    "No .safetensors or .pt files in checkpoints/.",
                    left_w - 2,
                    c_yel,
                )
                _safe_addnstr(
                    stdscr,
                    list_top + 2,
                    2,
                    "Train Stage 1-3 first or pass --ckpt-dir.",
                    left_w - 2,
                    curses.A_DIM,
                )
            else:
                if state.cursor < state.left_scroll:
                    state.left_scroll = state.cursor
                elif state.cursor >= state.left_scroll + list_avail:
                    state.left_scroll = state.cursor - list_avail + 1

                for r_off, item in enumerate(
                    vis[state.left_scroll : state.left_scroll + list_avail]
                ):
                    idx_real = state.left_scroll + r_off
                    y = list_top + r_off
                    chk = "[x]" if item.selected else "[ ]"
                    if item.verdict == "BLOCK":
                        chk = "[!]"
                    v_tag = {"PASS": "OK ", "WARN": "WRN", "BLOCK": "BLK"}.get(
                        item.verdict, "???"
                    )
                    slug_lbl = item.repo_slug
                    row_txt = f"{'>' if idx_real == state.cursor else ' '}{chk} {v_tag} {item.stage_label:<8} {slug_lbl}"
                    if idx_real == state.cursor:
                        attr = c_sel if c_sel else curses.A_REVERSE
                    elif item.verdict == "BLOCK":
                        attr = c_red | curses.A_BOLD
                    elif item.verdict == "WARN":
                        attr = c_yel
                    elif item.selected:
                        attr = c_grn | curses.A_BOLD
                    else:
                        attr = curses.A_NORMAL
                    _safe_addnstr(
                        stdscr, y, 1, row_txt.ljust(left_w - 1), left_w - 1, attr
                    )

            # Vertical divider + Right inspector pane
            if show_right:
                for y_div in range(body_top, body_bot):
                    _safe_addnstr(stdscr, y_div, left_w, "|", 1, curses.A_DIM)

                t1 = "[1:Tensor X-Ray]" if state.right_tab == 1 else " 1:Tensor X-Ray "
                t2 = (
                    "[2:DUA/UKB Audit]" if state.right_tab == 2 else " 2:DUA/UKB Audit "
                )
                t3 = "[3:Model Card]" if state.right_tab == 3 else " 3:Model Card "
                tab_hdr = f"{t1} {t2} {t3}  (Tab / [/] scroll)"
                _safe_addnstr(
                    stdscr, body_top, right_x, tab_hdr, right_w, c_mag | curses.A_BOLD
                )

                if cur is not None:
                    r_lines = _render_right_pane_lines(cur, state, right_w)
                    max_scroll = max(0, len(r_lines) - list_avail)
                    state.right_scroll = max(0, min(state.right_scroll, max_scroll))
                    for r_off, (txt, st_name) in enumerate(
                        r_lines[state.right_scroll : state.right_scroll + list_avail]
                    ):
                        _safe_addnstr(
                            stdscr,
                            list_top + r_off,
                            right_x,
                            txt,
                            right_w,
                            style_map.get(st_name, curses.A_NORMAL),
                        )

            # Bottom status & shortcut bars
            _safe_addnstr(stdscr, h - 3, 0, "-" * max(1, w - 1), w - 1, curses.A_DIM)
            _safe_addnstr(stdscr, h - 2, 1, state.status_line, w - 2, c_yel)
            footer = " ↑/↓:Move  Space:Select  Tab:Pane  o:Org  r:Slug  v:Vis  p:PR  t:Token  d:DryStage  u:Upload  q:Quit "
            _safe_addnstr(
                stdscr, h - 1, 0, footer.ljust(max(1, w - 1)), w - 1, curses.A_REVERSE
            )

            stdscr.refresh()
            key = stdscr.getch()

            if key in (ord("q"), ord("Q"), 27):
                return 0
            if key in (curses.KEY_UP, ord("k")):
                if vis:
                    state.cursor = (state.cursor - 1) % len(vis)
                    state.right_scroll = 0
            elif key in (curses.KEY_DOWN, ord("j")):
                if vis:
                    state.cursor = (state.cursor + 1) % len(vis)
                    state.right_scroll = 0
            elif key == ord(" ") and cur is not None:
                if cur.verdict == "BLOCK":
                    state.status_line = f"Cannot select `{cur.display_name}`: fix BLOCK finding(s) in Tab 2 first."
                else:
                    cur.selected = not cur.selected
                    state.status_line = f"{'Selected' if cur.selected else 'Unselected'} {cur.repo_id(state.namespace)}"
            elif key == ord("a"):
                for c in vis:
                    if c.verdict != "BLOCK":
                        c.selected = True
                state.status_line = f"Selected {len(state.selected_candidates)} publishable checkpoint(s)."
            elif key == ord("n"):
                for c in vis:
                    c.selected = False
                state.status_line = "Cleared selection."
            elif key == 9:  # Tab
                state.right_tab = (state.right_tab % 3) + 1
                state.right_scroll = 0
            elif key in (ord("1"), ord("2"), ord("3")):
                state.right_tab = int(chr(key))
                state.right_scroll = 0
            elif key == ord("["):
                state.right_scroll = max(0, state.right_scroll - 5)
            elif key == ord("]"):
                state.right_scroll += 5
            elif key in (ord("v"), ord("V")):
                state.private = not state.private
                state.status_line = f"Repository visibility set to {'PRIVATE' if state.private else 'PUBLIC'}."
            elif key in (ord("p"), ord("P")):
                state.create_pr = not state.create_pr
                state.status_line = f"Pull-Request mode: {'ON (opens PR on Hub)' if state.create_pr else 'OFF (direct commit)'}."
            elif key in (ord("e"), ord("E")):
                state.show_epochs = not state.show_epochs
                state.cursor = 0
                state.status_line = f"Intermediate epoch checkpoints: {'shown' if state.show_epochs else 'hidden'}."
            elif key in (ord("o"), ord("O")):
                hint_orgs = (
                    f" (orgs: {', '.join([state.hf_user or '', *state.hf_orgs])})"
                    if state.hf_user
                    else ""
                )
                ans = _prompt_bottom(
                    stdscr, f"HF Namespace/Org{hint_orgs}:", default=state.namespace
                )
                if ans:
                    state.namespace = ans.strip().strip("/")
                    state.status_line = (
                        f"Target namespace updated to `{state.namespace}/*`."
                    )
            elif key == ord("r") and cur is not None:
                ans = _prompt_bottom(
                    stdscr,
                    f"Custom repo slug for {cur.source_path.name}:",
                    default=cur.repo_slug,
                )
                if ans:
                    cur.custom_repo_slug = ans.strip().strip("/")
                    state.status_line = f"Mapped `{cur.source_path.name}` -> `{cur.repo_id(state.namespace)}`."
            elif key in (ord("b"), ord("B")):
                ans = _prompt_bottom(
                    stdscr, "Target branch / revision:", default=state.revision
                )
                if ans:
                    state.revision = ans
                    state.status_line = f"Target revision set to `{state.revision}`."
            elif key in (ord("m"), ord("M")):
                ans = _prompt_bottom(
                    stdscr,
                    "Custom commit message (blank=auto):",
                    default=state.commit_message,
                )
                if ans is not None:
                    state.commit_message = ans
                    state.status_line = "Updated commit message."
            elif key in (ord("t"), ord("T")):
                tok = _prompt_bottom(
                    stdscr,
                    "Enter Hugging Face Write Token (hf_...):",
                    default="",
                    secret=True,
                )
                if tok:
                    state.token = tok
                    state.token_source = "session"
                    user, orgs, err = probe_hf_whoami(tok)
                    state.hf_user, state.hf_orgs, state.hf_auth_note = user, orgs, err
                    if user and state.namespace == "mulbio" and "mulbio" not in orgs:
                        # Keep mulbio unless user wants their handle, but mention handle in status
                        pass
                    save_ans = _prompt_bottom(
                        stdscr,
                        f"Save token to {SECRETS_ENV_PATH} (chmod 0600)? [y/N]:",
                        default="n",
                    )
                    if save_ans and save_ans.lower().startswith("y"):
                        save_hf_token_to_secrets(tok)
                        state.token_source = "secrets.env"
                    who = f"authenticated as @{user}" if user else (err or "token set")
                    state.status_line = f"HF token updated ({who})."
            elif key == ord("R"):
                state.all_candidates = discover_publish_candidates(state.ckpt_root)
                state.cursor = 0
                state.status_line = f"Rescanned {state.ckpt_root}: {len(state.all_candidates)} checkpoint(s)."
            elif key in (ord("d"), ord("D")):
                targets = state.selected_candidates or (
                    [cur] if cur and cur.verdict != "BLOCK" else []
                )
                if not targets:
                    state.status_line = "Nothing publishable selected to stage."
                    continue
                staged_ok = 0
                last_err = ""
                for idx_t, item in enumerate(targets, start=1):
                    state.status_line = f"[{idx_t}/{len(targets)}] Staging {item.repo_id(state.namespace)}..."
                    stdscr.refresh()
                    try:
                        stage_candidate_bundle(
                            item,
                            namespace=state.namespace,
                            staging_root=state.staging_root,
                        )
                        staged_ok += 1
                    except Exception as exc:
                        last_err = str(exc)
                if last_err:
                    state.status_line = (
                        f"Staged {staged_ok}/{len(targets)} (last error: {last_err})"
                    )
                else:
                    state.status_line = (
                        f"Staged {staged_ok} clean bundle(s) -> {state.staging_root}"
                    )
            elif key in (ord("u"), ord("U"), 10, 13, curses.KEY_ENTER):
                targets = state.selected_candidates or (
                    [cur] if cur and cur.verdict != "BLOCK" else []
                )
                if not targets:
                    state.status_line = (
                        "Select at least one non-blocked checkpoint first (Space)."
                    )
                    continue
                summary_lines = [
                    f"Visibility : {'PRIVATE' if state.private else 'PUBLIC'}  |  Mode: {'Create PR' if state.create_pr else 'Direct Push'} ({state.revision})",
                    f"Models ({len(targets)}):",
                    *[
                        f"  - {t.repo_id(state.namespace)}  ({t.arch_class}, {t.param_count:,} params)"
                        for t in targets[:8]
                    ],
                ]
                if len(targets) > 8:
                    summary_lines.append(f"  ... and {len(targets) - 8} more")
                if not _confirm_modal(
                    stdscr,
                    f"Confirm Upload to Hugging Face Hub ({len(targets)} repository/ies)",
                    summary_lines,
                    c_cyan,
                    c_yel,
                ):
                    state.status_line = "Upload cancelled."
                    continue

                pushed = 0
                upload_exc: BaseException | None = None
                for idx_t, item in enumerate(targets, start=1):
                    bar_w = 20
                    filled = int(round(((idx_t - 1) / len(targets)) * bar_w))
                    bar = "#" * filled + "-" * (bar_w - filled)
                    state.status_line = f"[{bar}] ({idx_t}/{len(targets)}) Uploading {item.repo_id(state.namespace)}..."
                    _safe_addnstr(
                        stdscr,
                        h - 2,
                        1,
                        state.status_line.ljust(max(1, w - 2)),
                        w - 2,
                        c_cyan | curses.A_BOLD,
                    )
                    stdscr.refresh()
                    try:
                        upload_candidate_to_hub(
                            item,
                            namespace=state.namespace,
                            token=state.token,
                            private=state.private,
                            revision=state.revision,
                            create_pr=state.create_pr,
                            commit_message=state.commit_message or None,
                            staging_root=state.staging_root,
                        )
                        pushed += 1
                    except Exception as exc:
                        # Keep the exception itself: _format_hf_error reads .response
                        # for the HTTP status, which a flattened string cannot carry.
                        upload_exc = exc
                        break

                if upload_exc is not None:
                    state.status_line = (
                        f"Uploaded {pushed}/{len(targets)} | Error: {_format_hf_error(upload_exc)}"
                    )
                else:
                    state.status_line = f"Uploaded {pushed}/{len(targets)} model(s) to {state.namespace}/* (logged to logs/hf_uploads.jsonl)."
                    time.sleep(0.2)

    return curses.wrapper(_curses_main)


# ---------------------------------------------------------------------------
# Non-Interactive CLI Entrypoints (`--list`, `--stage-only`, `--push`)
# ---------------------------------------------------------------------------
def print_candidates_table(
    candidates: list[PublishCandidate], namespace: str, show_epochs: bool = False
) -> None:
    vis = (
        candidates
        if show_epochs
        else [c for c in candidates if not c.is_epoch_snapshot]
    )
    print("=" * 108)
    print(
        f" MulBio Hugging Face Hub Publishable Checkpoints (namespace={namespace}/*, found={len(vis)})"
    )
    print("=" * 108)
    if not vis:
        print(
            "  (No checkpoints discovered. Train Stage 1-3 first or pass --ckpt-dir PATH.)"
        )
        print("=" * 108)
        return
    hdr = f"  {'Sel':<4} {'Audit':<6} {'Stage':<9} {'Target Repo':<34} {'Architecture':<26} {'Params':>11}  {'RMS Sparkline'}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for c in vis:
        sel = "[x]" if c.selected else "[ ]"
        print(
            f"  {sel:<4} {c.verdict:<6} {c.stage_label:<9} {c.repo_id(namespace):<34} "
            f"{c.arch_class:<26} {c.param_count:>11,}  {c.sparkline[:16]}"
        )
    print("=" * 108)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="upload_hf.py",
        description="Interactive Curses TUI & CLI publisher for MulBio Hugging Face Hub checkpoints.",
    )
    p.add_argument(
        "--ckpt-dir",
        type=Path,
        default=DEFAULT_CKPT_DIR,
        help="Directory to scan for trained checkpoints.",
    )
    p.add_argument(
        "--staging-dir",
        type=Path,
        default=DEFAULT_STAGING_DIR,
        help="Directory for staged upload bundles.",
    )
    p.add_argument(
        "--namespace",
        type=str,
        default="mulbio",
        help="Hugging Face org or username (default: mulbio).",
    )
    p.add_argument(
        "--token",
        type=str,
        default=None,
        help="Optional HF write token (default: env / secrets.env / cache).",
    )
    vis_grp = p.add_mutually_exclusive_group()
    vis_grp.add_argument(
        "--private",
        dest="private",
        action="store_true",
        default=True,
        help="Create/keep repos private (default).",
    )
    vis_grp.add_argument(
        "--public", dest="private", action="store_false", help="Publish repos publicly."
    )
    p.add_argument(
        "--create-pr",
        action="store_true",
        help="Open a Hub Pull Request instead of pushing directly.",
    )
    p.add_argument(
        "--revision",
        type=str,
        default="main",
        help="Target git branch on Hugging Face Hub.",
    )
    p.add_argument(
        "--commit-message", type=str, default="", help="Custom commit message."
    )
    p.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Filter to specific repo slugs or checkpoint substrings.",
    )
    p.add_argument(
        "--show-epochs",
        action="store_true",
        help="Include intermediate model_epoch_* snapshots.",
    )
    p.add_argument(
        "--allow-public-ukb",
        action="store_true",
        help="Override block on public UKB generative weights (requires UKB exemption).",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="Print discovered checkpoints + audit verdicts and exit.",
    )
    p.add_argument(
        "--stage-only",
        action="store_true",
        help="Stage zero-pickle bundles locally to --staging-dir and exit.",
    )
    p.add_argument(
        "--push",
        action="store_true",
        help="Non-interactively stage and upload selected checkpoints.",
    )
    return p


def main(
    argv: list[str] | None = None,
    api_factory: Callable[[str | None], Any] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    token, tok_src = load_hf_token(args.token)
    cands = discover_publish_candidates(args.ckpt_dir)

    if args.only:
        needles = [n.lower() for n in args.only]
        for c in cands:
            matched = any(
                nd in c.repo_slug.lower()
                or nd in c.display_name.lower()
                or nd in (c.registry_model_id or "").lower()
                for nd in needles
            )
            c.selected = matched and (c.verdict != "BLOCK")

    if args.list:
        print_candidates_table(
            cands, namespace=args.namespace, show_epochs=args.show_epochs
        )
        return 0

    if args.stage_only:
        targets = [c for c in cands if c.selected and c.verdict != "BLOCK"]
        if not targets:
            print(
                "[UPLOAD-HF] No publishable checkpoints selected to stage.",
                file=sys.stderr,
            )
            return 1
        for c in targets:
            out_b = stage_candidate_bundle(
                c, namespace=args.namespace, staging_root=args.staging_dir
            )
            print(f"[STAGED] {c.repo_id(args.namespace)} -> {out_b}")
        return 0

    if args.push:
        targets = [c for c in cands if c.selected and c.verdict != "BLOCK"]
        if not targets:
            print(
                "[UPLOAD-HF] No publishable checkpoints selected to push.",
                file=sys.stderr,
            )
            return 1
        client = api_factory(token) if api_factory is not None else None
        for c in targets:
            rec = upload_candidate_to_hub(
                c,
                namespace=args.namespace,
                token=token,
                private=bool(args.private),
                revision=args.revision,
                create_pr=bool(args.create_pr),
                commit_message=args.commit_message or None,
                staging_root=args.staging_dir,
                api_client=client,
                allow_public_ukb=bool(args.allow_public_ukb),
            )
            print(
                f"[UPLOADED] {rec['repo_id']} ({'private' if rec['private'] else 'public'}) -> {rec['url']}"
            )
        return 0

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print_candidates_table(
            cands, namespace=args.namespace, show_epochs=args.show_epochs
        )
        return 0

    user, orgs, note = probe_hf_whoami(token)
    state = UploaderTUIState(
        ckpt_root=args.ckpt_dir,
        staging_root=args.staging_dir,
        all_candidates=cands,
        namespace=args.namespace,
        private=bool(args.private),
        create_pr=bool(args.create_pr),
        revision=args.revision,
        commit_message=args.commit_message,
        show_epochs=bool(args.show_epochs),
        token=token,
        token_source=tok_src,
        hf_user=user,
        hf_orgs=orgs,
        hf_auth_note=note,
    )
    return run_uploader_tui(state)


if __name__ == "__main__":
    raise SystemExit(main())
