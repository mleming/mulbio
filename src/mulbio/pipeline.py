"""Assemble a runnable `MulbioPipeline` from pretrained or locally supplied weights.

`api.build_pipeline` is a dependency-injection facade: it wires whatever components the
caller hands it and raises on the rest. Nothing in the CLI injected anything, so every
inference path raised `RuntimeError: ... requires ...`. This module is the missing piece —
it resolves weights (Hugging Face Hub with on-disk cache, or a local directory), builds the
encoders, shared latent space and conditioned decoders, and reports exactly which parts are
backed by real weights.

The provenance distinction matters more here than it usually would. A volume decoded from
randomly initialised weights is noise in the shape of an MRI, and nothing about the file
says so. `WeightStatus` keeps that visible, the CLI refuses to run untrained by default,
and when it is allowed every output carries the fact in its metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from mulbio.api import MulbioConfig
from mulbio.dims import DEFAULT_LATENT_DIM
from mulbio.hub import (
    MODEL_REGISTRY,
    ModelID,
    PretrainedSpec,
    download_weights,
    instantiate_architecture,
)
from mulbio.models.cvae_decoders import (
    GenomicWindowLatentCVAE,
    ImagingLatentCVAE,
    TabularLatentCVAE,
)
from mulbio.models.ehr_jepa import EHRJEPA
from mulbio.models.genomic_jepa import GenomicJEPA
from mulbio.models.imaging_jepa import ImagingJEPA
from mulbio.models.latent_space import SharedLatentSpace
from mulbio.models.procrustes_align import ProcrustesPreAlign
from mulbio.models.text_decoder import LatentTextDecoder, detokenize

Modality = Literal["im", "gen", "ehr_tab", "ehr_txt"]
MODALITIES: tuple[Modality, ...] = ("im", "gen", "ehr_tab", "ehr_txt")

#: `MODEL_REGISTRY` is keyed by a Literal, so a lookup with a runtime string is an
#: overload error. This view keeps the registry authoritative while allowing str keys.
REGISTRY_BY_NAME: dict[str, PretrainedSpec] = {
    str(k): v for k, v in MODEL_REGISTRY.items()
}

#: Decoder identifier per target modality. Registered in `hub.MODEL_REGISTRY`.
DECODER_IDS: dict[str, str] = {
    "im": "mulbio-imaging-decoder-v1",
    "gen": "mulbio-genomic-decoder-v1",
    "ehr_tab": "mulbio-ehr-tab-decoder-v1",
    "ehr_txt": "mulbio-ehr-txt-decoder-v1",
}
ENCODER_IDS: dict[str, str] = {
    "im": "mulbio-imaging-jepa-base",
    "gen": "mulbio-genomic-jepa-base",
    "ehr_tab": "mulbio-ehr-jepa-base",
    "ehr_txt": "mulbio-ehr-jepa-base",
}


@dataclass
class WeightStatus:
    """Where each component's weights came from."""

    loaded: dict[str, str] = field(default_factory=dict)
    untrained: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def fully_pretrained(self) -> bool:
        return not self.untrained and not self.errors

    def summary(self) -> str:
        parts = [f"{len(self.loaded)} component(s) loaded"]
        if self.untrained:
            parts.append(
                f"{len(self.untrained)} randomly initialised: {', '.join(sorted(self.untrained))}"
            )
        return "; ".join(parts)

    def as_dict(self) -> dict[str, Any]:
        return {
            "fully_pretrained": self.fully_pretrained,
            "loaded": dict(self.loaded),
            "untrained": sorted(self.untrained),
            "errors": dict(self.errors),
        }


def _load_state_dict(path: Path, device: str) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device=device)
    obj = torch.load(path, map_location=device, weights_only=False)
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(obj, dict) and key in obj and isinstance(obj[key], dict):
            return obj[key]
    return obj


def _resolve_weights(
    model_id: str,
    weights_dir: Path | None,
    cache_dir: Path | None,
    offline: bool,
) -> tuple[Path | None, str | None]:
    """Find weights locally first, then the Hub. Returns `(path, error)`."""
    if weights_dir is not None:
        for suffix in (".safetensors", ".pt"):
            candidate = Path(weights_dir) / f"{model_id}{suffix}"
            if candidate.is_file():
                return candidate, None
        return None, f"no {model_id}.safetensors or .pt in {weights_dir}"
    if offline:
        return None, "offline mode and no local --weights directory"
    if model_id not in REGISTRY_BY_NAME:
        return None, f"{model_id} is not in MODEL_REGISTRY"
    try:
        return (
            download_weights(model_id=cast(ModelID, model_id), cache_dir=cache_dir),
            None,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced to the caller verbatim
        return None, f"{type(exc).__name__}: {exc}"


def _count_layers(sd: dict[str, torch.Tensor], prefix: str) -> int | None:
    """Highest `<prefix>.layers.N.` index + 1, so depth matches the checkpoint."""
    idx = {
        int(k[len(prefix) + 8 :].split(".", 1)[0])
        for k in sd
        if k.startswith(prefix + ".layers.")
        and k[len(prefix) + 8 :].split(".", 1)[0].isdigit()
    }
    return max(idx) + 1 if idx else None


def infer_architecture(model_id: str, sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Recover shape-determining hyperparameters from a checkpoint's own tensors.

    `PretrainedSpec` records only `embed_dim` and `shared_dim`, which is not enough to
    rebuild a trunk trained with a non-default vocabulary, patch size or depth. Loading
    such a checkpoint into a default-shaped module fails on size mismatch, and anything
    that only differs in depth would silently load with layers missing. Reading the shapes
    back out of the file avoids both.
    """
    spec = REGISTRY_BY_NAME.get(model_id)
    modality = spec.modality if spec else ""
    kw: dict[str, Any] = {}

    if modality == "genomics":
        emb = sd.get("context_encoder.token_embedder.token_embed.weight")
        if emb is not None:
            kw["vocab_size"], kw["embed_dim"] = int(emb.shape[0]), int(emb.shape[1])
        ntv3 = sd.get("context_encoder.token_embedder.ntv3_proj.0.weight")
        if ntv3 is not None:
            kw["ntv3_dim"] = int(ntv3.shape[0] if ntv3.ndim == 1 else ntv3.shape[1])
        d = _count_layers(sd, "context_encoder.trunk")
        if d:
            kw["depth"] = d
        pd = _count_layers(sd, "predictor.blocks")
        if pd:
            kw["predictor_depth"] = pd
        for key, name in (
            ("context_encoder.window_pooler.window_set_queries", "num_window_set_queries"),
            ("context_encoder.window_set_queries", "num_window_set_queries"),
            ("context_encoder.global_set_tokens", "num_global_set_tokens"),
        ):
            tensor = sd.get(key)
            if tensor is not None and tensor.ndim >= 2:
                kw[name] = int(tensor.shape[-2])
    elif modality == "imaging":
        proj = sd.get("context_encoder.patch_proj.weight")
        if proj is not None:
            kw["embed_dim"] = int(proj.shape[0])
            kw["patch_size"] = max(1, round(float(int(proj.shape[1])) ** (1.0 / 3.0)))
        d = _count_layers(sd, "context_encoder.encoder")
        if d:
            kw["depth"] = d
    elif modality == "ehr":
        emb = sd.get("context_encoder.code_embed.weight")
        if emb is not None:
            kw["vocab_size"], kw["embed_dim"] = int(emb.shape[0]), int(emb.shape[1])
        d = _count_layers(sd, "context_encoder.encoder")
        if d:
            kw["depth"] = d
    elif modality == "latent_space":
        mean = sd.get("manifold_mean")
        if mean is not None:
            dim = int(mean.shape[0])
            kw.update(genomic_dim=dim, imaging_dim=dim, ehr_dim=dim, shared_dim=dim)
    elif modality == "text_decoder":
        tok = sd.get("tok_emb.weight")
        if tok is not None:
            kw["vocab_size"], kw["embed_dim"] = int(tok.shape[0]), int(tok.shape[1])
        lp = sd.get("latent_proj.1.weight")
        if lp is not None:
            kw["latent_dim"] = int(lp.shape[1])
        pos = sd.get("pos_emb")
        if pos is not None and pos.ndim >= 2:
            kw["max_len"] = int(pos.shape[1])
        d = _count_layers(sd, "blocks")
        if d:
            kw["depth"] = d
    elif modality == "tabular_decoder":
        head = sd.get("val_head.weight")
        if head is not None:
            kw["num_features"] = int(head.shape[0])

    if modality.endswith("_decoder"):
        # Every CVAE decoder takes [z_jepa | u] as its first decoder input, so the two
        # widths fall out of fc_mu and the first decoder layer.
        mu = sd.get("fc_mu.weight")
        if mu is not None:
            kw["nuisance_dim"] = int(mu.shape[0])
        first = sd.get("decoder.0.weight")
        if first is not None and "nuisance_dim" in kw:
            jepa = int(first.shape[1]) - int(kw["nuisance_dim"])
            if jepa > 0:
                kw["jepa_dim"] = jepa
    return kw


def _build_module(
    model_id: str,
    latent_dim: int,
    im_grid: int,
    n_features: int,
    state_dict: dict[str, torch.Tensor] | None = None,
) -> nn.Module:
    """Instantiate the architecture for a registered identifier, matching `state_dict`."""
    if model_id not in REGISTRY_BY_NAME:
        raise KeyError(model_id)
    spec = REGISTRY_BY_NAME[model_id]
    inferred = infer_architecture(model_id, state_dict) if state_dict else {}

    dec_kw: dict[str, Any] = {"jepa_dim": int(inferred.get("jepa_dim", latent_dim))}
    if "nuisance_dim" in inferred:
        dec_kw["nuisance_dim"] = int(inferred["nuisance_dim"])
    if spec.modality == "imaging_decoder":
        return ImagingLatentCVAE(
            spatial_dims=3,
            in_channels=1,
            base_grid=int(inferred.get("base_grid", im_grid)),
            **dec_kw,
        )
    if spec.modality == "tabular_decoder":
        return TabularLatentCVAE(
            num_features=int(inferred.get("num_features", n_features)),
            **dec_kw,
        )
    if spec.modality == "genomic_decoder":
        return GenomicWindowLatentCVAE(**dec_kw)
    if spec.modality == "text_decoder":
        return LatentTextDecoder(**{"latent_dim": latent_dim, **inferred})
    # Without a checkpoint to read shapes from, every component must agree on the
    # caller's latent_dim; the registry's defaults would silently desynchronise them.
    if spec.modality == "genomics":
        return GenomicJEPA(**{"embed_dim": latent_dim, **inferred})
    if spec.modality == "imaging":
        return ImagingJEPA(**{"embed_dim": latent_dim, **inferred})
    if spec.modality == "ehr":
        return EHRJEPA(**{"embed_dim": latent_dim, **inferred})
    if spec.modality == "latent_space":
        base = dict(
            genomic_dim=latent_dim,
            imaging_dim=latent_dim,
            ehr_dim=latent_dim,
            shared_dim=latent_dim,
        )
        return SharedLatentSpace(**{**base, **inferred})
    return instantiate_architecture(model_id)  # type: ignore[arg-type]


@dataclass
class LoadedModels:
    """Every component the CLI may need, plus where its weights came from."""

    config: MulbioConfig
    status: WeightStatus
    encoders: dict[str, nn.Module] = field(default_factory=dict)
    decoders: dict[str, nn.Module] = field(default_factory=dict)
    shared: SharedLatentSpace | None = None
    procrustes_align: ProcrustesPreAlign | None = None
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))


def load_models(
    modalities: tuple[str, ...] = MODALITIES,
    decoders: tuple[str, ...] = (),
    weights_dir: Path | None = None,
    cache_dir: Path | None = None,
    device: str = "cpu",
    latent_dim: int = DEFAULT_LATENT_DIM,
    im_grid: int = 64,
    n_features: int = 128,
    offline: bool = False,
    procrustes_path: Path | None = None,
) -> LoadedModels:
    """Build the requested components, loading pretrained weights where available.

    Args:
        modalities: Modality keys to build Stage-1 trunks for, e.g. `("im", "gen")`.
            Defaults to every modality in `MODALITIES`.
        decoders: Decoder keys to build alongside the trunks. Empty by default, so
            callers that only need encoders pay nothing for the decoders.
        weights_dir: Directory holding local weight files, searched as
            `<weights_dir>/<model_id>.safetensors` then `.pt`. `None` falls back to
            the cache, or to the Hub unless `offline`.
        cache_dir: Where downloaded weights are cached. `None` uses the default
            from `MulbioConfig`.
        device: Torch device string the modules are moved to, e.g. `"cpu"`, `"cuda"`.
        latent_dim: Shared latent width, used when a checkpoint does not record its
            own `jepa_dim`.
        im_grid: Imaging base grid, used when a checkpoint does not record its own
            `base_grid`.
        n_features: Tabular EHR feature count, used when a checkpoint does not
            record its own `num_features`.
        offline: When true, never reach the network; a model with no local weights
            is reported as unavailable rather than downloaded.
        procrustes_path: Explicit path to Stage-1.5 Procrustes rotations. When
            `None`, a `procrustes_rotations.pt` or `procrustes_align.safetensors`
            sidecar in `weights_dir` is used if present.

    Returns:
        A `LoadedModels` carrying the built encoders and decoders, the
        `WeightStatus` for each, and the Procrustes alignment when one resolved.
    """
    cfg = MulbioConfig(
        cache_dir=cache_dir or MulbioConfig().cache_dir,
        device=device,
        latent_dim=latent_dim,
    )
    status = WeightStatus()
    dev = torch.device(device)
    out = LoadedModels(config=cfg, status=status, device=dev)

    wanted: list[tuple[str, str]] = []
    for mod in modalities:
        if mod in ENCODER_IDS:
            wanted.append((f"encoder:{mod}", ENCODER_IDS[mod]))
    for mod in decoders:
        if mod in DECODER_IDS:
            wanted.append((f"decoder:{mod}", DECODER_IDS[mod]))
    wanted.append(("shared", "mulbio-shared-latent-v1"))

    built: dict[str, nn.Module] = {}
    for slot, model_id in wanted:
        if slot in built:
            continue
        path, err = _resolve_weights(model_id, weights_dir, cache_dir, offline)
        sd: dict[str, torch.Tensor] | None = None
        if path is not None:
            try:
                sd = _load_state_dict(path, device)
            except Exception as exc:  # noqa: BLE001
                status.errors[slot] = (
                    f"{model_id}: unreadable checkpoint: {type(exc).__name__}: {exc}"
                )
        else:
            status.errors[slot] = f"{model_id}: {err}"

        # Build to match the checkpoint rather than the registry's defaults. A corrupt or
        # foreign checkpoint can imply an impossible architecture, so fall back to the
        # requested shape and report it rather than letting construction raise.
        try:
            module = _build_module(
                model_id,
                latent_dim=latent_dim,
                im_grid=im_grid,
                n_features=n_features,
                state_dict=sd,
            )
        except Exception as exc:  # noqa: BLE001
            status.errors[slot] = (
                f"{model_id}: checkpoint implies an unusable architecture "
                f"({type(exc).__name__}: {exc}); ignoring it"
            )
            sd = None
            module = _build_module(
                model_id,
                latent_dim=latent_dim,
                im_grid=im_grid,
                n_features=n_features,
                state_dict=None,
            )
        if sd is not None:
            missing, unexpected = module.load_state_dict(sd, strict=False)
            if missing:
                status.errors[slot] = (
                    f"{model_id}: checkpoint is missing {len(missing)} tensor(s), "
                    f"e.g. {sorted(missing)[:2]}"
                )
                status.untrained.append(slot)
            else:
                status.loaded[slot] = str(path)
                if unexpected:
                    status.loaded[slot] += f" ({len(unexpected)} unused tensor(s))"
        else:
            status.untrained.append(slot)
        built[slot] = module.to(dev).eval()

    for slot, module in built.items():
        if slot.startswith("encoder:"):
            out.encoders[slot.split(":", 1)[1]] = module
        elif slot.startswith("decoder:"):
            out.decoders[slot.split(":", 1)[1]] = module
    shared = built.get("shared")
    out.shared = shared if isinstance(shared, SharedLatentSpace) else None

    # Optional Stage 1.5 Procrustes pre-alignment: explicit path, weights_dir
    # sidecar, or embedded inside a local shared-latent `.pt` bundle.
    resolved_proc: Path | None = procrustes_path
    if resolved_proc is None and weights_dir is not None:
        for fname in ("procrustes_rotations.pt", "procrustes_align.safetensors"):
            cand = Path(weights_dir) / fname
            if cand.is_file():
                resolved_proc = cand
                break
    if resolved_proc is not None and resolved_proc.is_file():
        try:
            out.procrustes_align = (
                ProcrustesPreAlign.from_checkpoint(resolved_proc, map_location=dev)
                .to(dev)
                .eval()
            )
            status.loaded["procrustes_align"] = str(resolved_proc)
        except Exception as exc:  # noqa: BLE001
            status.errors["procrustes_align"] = (
                f"unreadable procrustes checkpoint {resolved_proc}: "
                f"{type(exc).__name__}: {exc}"
            )
    elif "shared" in status.loaded:
        shared_src = Path(status.loaded["shared"].split(" (", 1)[0])
        if shared_src.is_file() and shared_src.suffix == ".pt":
            try:
                raw_shared = torch.load(shared_src, map_location=dev, weights_only=False)
                if isinstance(raw_shared, dict) and isinstance(
                    raw_shared.get("procrustes_align"), dict
                ):
                    out.procrustes_align = (
                        ProcrustesPreAlign.from_state_dict(
                            raw_shared["procrustes_align"],
                            anchor=raw_shared.get("procrustes_anchor"),
                        )
                        .to(dev)
                        .eval()
                    )
                    status.loaded["procrustes_align"] = f"{shared_src}#procrustes_align"
            except Exception:  # noqa: BLE001
                pass
    return out


# ---------------------------------------------------------------------------
# Latent construction
# ---------------------------------------------------------------------------


def _age_to_months(age_years: float) -> float:
    return float(age_years) * 12.0


def sample_prior_latent(
    shared: SharedLatentSpace | None,
    latent_dim: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Draw a reproducible latent from the fitted manifold, or a unit sphere if unfitted."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    z = torch.randn(1, latent_dim, generator=gen).to(device)
    if shared is not None:
        mean = shared.manifold_mean.detach()
        if torch.any(mean != 0):
            z = z + mean.unsqueeze(0)
    return F.normalize(z, p=2, dim=-1)


@torch.no_grad()
def encode_modality(
    models: LoadedModels, modality: str, payload: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Run one modality encoder over a prepared payload, returning `(1, latent_dim)`."""
    enc = models.encoders.get(modality)
    if enc is None:
        raise RuntimeError(f"no encoder loaded for modality {modality!r}")
    dev = models.device
    if modality == "im":
        return enc.encode(payload["patches"].to(dev))  # type: ignore[operator]
    if modality == "gen":
        if "window_coords" in payload and "ntv3_deltas" in payload:
            return enc.encode_windows(  # type: ignore[operator]
                window_coords=payload["window_coords"].to(dev),
                window_valid_mask=payload["window_valid_mask"].to(dev),
                token_ids=payload["token_ids"].to(dev),
                dosages=payload["dosages"].to(dev),
                ntv3_deltas=payload["ntv3_deltas"].to(dev),
                is_ntv3_only=payload["is_ntv3_only"].to(dev),
                token_mask=payload["token_mask"].to(dev),
                return_set_tokens=False,
            )
        return enc.encode(payload["positions"].to(dev), payload["dosages"].to(dev))  # type: ignore[operator]
    return enc.encode(  # type: ignore[operator]
        payload["code_ids"].to(dev),
        payload["values"].to(dev),
        payload["timestamps"].to(dev),
    )


@torch.no_grad()
def project_to_shared(
    models: LoadedModels, modality: str, z_mod: torch.Tensor
) -> torch.Tensor:
    """Map a modality latent onto the shared manifold `Z`."""
    if models.procrustes_align is not None:
        z_mod = models.procrustes_align.align_one(modality, z_mod)
    if models.shared is None:
        return F.normalize(z_mod, p=2, dim=-1)
    kwargs: dict[str, torch.Tensor] = {}
    if modality == "gen":
        kwargs["z_genomic"] = z_mod
    elif modality == "im":
        kwargs["z_imaging"] = z_mod
    else:
        kwargs["z_ehr"] = z_mod
    return models.shared.fuse(**kwargs)


@torch.no_grad()
def roll_to_age(
    models: LoadedModels, z: torch.Tensor, from_age: float | None, to_age: float | None
) -> torch.Tensor:
    """Advance a latent from one age to another using the continuous-time operator."""
    if to_age is None or models.shared is None:
        return z
    delta_months = _age_to_months(to_age) - _age_to_months(from_age or 0.0)
    return models.shared.rollout_trajectory(z, horizon_months=delta_months)


@torch.no_grad()
def check_mahalanobis(
    models: LoadedModels, z: torch.Tensor, threshold: float = 18.0
) -> dict[str, Any] | None:
    """Evaluate Mahalanobis OOD distance on the shared manifold, if loaded.

    Args:
        models: Loaded model bundle containing the shared latent space.
        z: Shared-space latent tensor of shape `(B, D)`.
        threshold: Maximum in-distribution Mahalanobis distance before flagging OOD.
    """
    if models.shared is None:
        return None
    res = models.shared.mahalanobis_check(z, threshold=float(threshold))
    return {
        "distance": round(float(res.distance.mean().item()), 4),
        "threshold": float(threshold),
        "in_distribution": bool(res.is_in_distribution.all().item()),
    }


@torch.no_grad()
def decode_modality(
    models: LoadedModels,
    modality: str,
    z: torch.Tensor,
    seed: int,
    temperature: float = 1.0,
) -> Any:
    """Decode a shared-space latent into the target modality."""
    dec = models.decoders.get(modality)
    if dec is None:
        raise RuntimeError(
            f"no decoder loaded for modality {modality!r} "
            f"(expected {DECODER_IDS.get(modality, '?')})"
        )
    torch.manual_seed(int(seed))
    if isinstance(dec, LatentTextDecoder):
        ids = dec.generate(z, temperature=temperature)
        texts = [detokenize(row.tolist(), "utf8-byte-v1") for row in ids]
        return {"token_ids": ids, "text": texts}
    nuisance_dim = int(getattr(dec, "nuisance_dim", 32))
    u = torch.zeros(z.shape[0], nuisance_dim, device=z.device)
    sample = getattr(dec, "sample", None)
    if sample is None:
        raise RuntimeError(f"decoder for {modality!r} has no sample() method")
    return sample(z, u=u, temperature=temperature)
