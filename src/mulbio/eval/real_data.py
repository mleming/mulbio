"""Load real Tier-3 subjects and real trained trunks, for evaluation as well as training.

Stage 2 already did all of this -- indexed `datasets/<cohort>/3_tensor`, inferred each
trunk's architecture from its checkpoint and loaded the weights -- but it did it inside
`scripts/submit_job.py`, where nothing else could reach it. The page builder therefore
had no way to evaluate a trained model and trained its own small one instead, which is
why published figures described a smoke run rather than the pipeline.

Nothing here imports torch at module scope. `submit_job.py` is a job submitter that runs
on hosts without the training stack, and `build_pages_assets.py --validate-only` is the
gate the Pages deploy job runs with no render stack installed; a module-level `import
torch` would break both.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mulbio.provenance import describe_provenance, require_real_data

__all__ = [
    "MODALITIES",
    "encode_ehr_batch",
    "encode_ehr_payload",
    "GEN_WINDOW_KEYS",
    "build_gen_view_compiler",
    "encode_gen_batch",
    "encode_gen_payload",
    "encode_gen_window_batch",
    "encode_im_batch",
    "encode_im_payload",
    "prepare_ehr_payload",
    "prepare_gen_payload",
    "prepare_gen_window_payload",
    "prepare_im_payload",
    "extract_days_from_t0",
    "extract_head_state_dict",
    "index_tier3_subjects",
    "infer_jepa_arch_from_state_dict",
    "load_checkpoint_any",
    "load_stage2",
    "load_state_dict_lenient",
    "load_trunks",
]

MODALITIES: tuple[str, ...] = ("im", "gen", "ehr_tab", "ehr_txt")


def load_checkpoint_any(path: Path) -> Any:
    """Load a checkpoint written as either `.pt` or `.safetensors`.

    `mulbio.training.trainer` writes `.safetensors` whenever the package is installed, which it always
    is (it is a hard dependency), so a `.pt`-only loader never sees Stage-1 output.
    """
    import torch

    if path.suffix == ".safetensors":
        import json

        from safetensors import safe_open
        from safetensors.torch import load_file

        tensors = load_file(str(path))
        # safetensors holds only tensors, so provenance lives in its string metadata.
        # Surface it in the dict shape the rest of this module reads, and only when it
        # is there, so files written before stamping load exactly as they did.
        try:
            with safe_open(str(path), framework="pt") as handle:
                meta = handle.metadata() or {}
        except (OSError, ValueError):
            meta = {}
        raw = meta.get("data_provenance")
        if raw:
            try:
                return {"state_dict": tensors, "data_provenance": json.loads(raw)}
            except json.JSONDecodeError:
                pass
        return tensors
    return torch.load(path, map_location="cpu", weights_only=False)


def extract_head_state_dict(obj: Any, head: str) -> dict[str, Any] | None:
    """Pull a JEPA head state_dict out of a trainer/smoke `.pt` or a unified checkpoint."""
    if not isinstance(obj, dict):
        return None
    if "jepa_encoders" in obj and isinstance(obj["jepa_encoders"], dict):
        if head in obj["jepa_encoders"] and isinstance(
            obj["jepa_encoders"][head], dict
        ):
            return obj["jepa_encoders"][head]
    for key in ("model_state_dict", "state_dict", "encoder", "model"):
        if key in obj and isinstance(obj[key], dict):
            return obj[key]
    if obj and all(hasattr(v, "shape") for v in obj.values()):
        return obj
    return None


def infer_jepa_arch_from_state_dict(
    sd: dict[str, Any], head: str, fallback_dim: int = 64
) -> dict[str, int]:
    """Infer embed_dim, depth, patch_size and vocab_size from the saved tensors."""
    embed_dim = fallback_dim
    for k, v in sd.items():
        if not hasattr(v, "shape"):
            continue
        if (
            k.endswith(("norm.weight", "encoder_norm.weight", "trunk_norm.weight"))
            and v.ndim == 1
        ):
            embed_dim = int(v.shape[0])
            break
        if "in_proj_weight" in k and v.ndim == 2:
            embed_dim = int(v.shape[1])
            break

    layer_indices: set[int] = set()
    for k in sd:
        m = re.search(r"(?:layers|blocks)\.(\d+)\.", k)
        if m and "predictor" not in k:
            layer_indices.add(int(m.group(1)))
    depth = (max(layer_indices) + 1) if layer_indices else 2

    pred_indices: set[int] = set()
    for k in sd:
        m = re.search(r"predictor.*?(?:layers|blocks)\.(\d+)\.", k)
        if m:
            pred_indices.add(int(m.group(1)))
    predictor_depth = (max(pred_indices) + 1) if pred_indices else 1

    patch_size = 8
    in_channels = 1
    for k, v in sd.items():
        if not hasattr(v, "shape"):
            continue
        if "patch_embed" in k and k.endswith("weight"):
            if v.ndim == 2:
                patch_vol = int(v.shape[1])
                p_est = round(patch_vol ** (1.0 / 3.0))
                if p_est**3 == patch_vol:
                    patch_size = p_est
            elif v.ndim == 5:
                in_channels = int(v.shape[1])
                patch_size = int(v.shape[2])

    vocab_size = 512
    for k, v in sd.items():
        if not hasattr(v, "shape") or v.ndim != 2:
            continue
        if any(
            tok in k
            for tok in (
                "token_embed",
                "concept_embed",
                "vocab_embed",
                "code_embed",
                "base_token",
            )
        ):
            vocab_size = int(v.shape[0])
            break

    ntv3_dim = 16
    num_window_set_queries = 4
    num_global_set_tokens = 8
    for k, v in sd.items():
        if not hasattr(v, "shape"):
            continue
        if k.endswith("token_embedder.ntv3_proj.0.weight") and v.ndim == 1:
            ntv3_dim = int(v.shape[0])
        elif k.endswith("token_embedder.ntv3_proj.1.weight") and v.ndim == 2:
            ntv3_dim = int(v.shape[1])
        elif k.endswith(("window_pooler.window_set_queries", "context_encoder.window_set_queries")) and v.ndim >= 2:
            num_window_set_queries = int(v.shape[-2])
        elif k.endswith("context_encoder.global_set_tokens") and v.ndim >= 2:
            num_global_set_tokens = int(v.shape[-2])

    num_heads = (
        8
        if (embed_dim >= 128 and embed_dim % 8 == 0)
        else (4 if embed_dim % 4 == 0 else 1)
    )
    return {
        "embed_dim": embed_dim,
        "depth": depth,
        "predictor_depth": predictor_depth,
        "patch_size": patch_size,
        "in_channels": in_channels,
        "vocab_size": vocab_size,
        "num_heads": num_heads,
        "ntv3_dim": ntv3_dim,
        "num_window_set_queries": num_window_set_queries,
        "num_global_set_tokens": num_global_set_tokens,
    }


def load_state_dict_lenient(
    module: Any, state_dict: dict[str, Any], label: str
) -> tuple[int, int]:
    """Load weights, reporting what did not line up rather than failing on it."""
    missing, unexpected = module.load_state_dict(state_dict, strict=False)
    print(
        f"[CKPT] Loaded {label} (missing={len(missing)}, unexpected={len(unexpected)})"
    )
    return len(missing), len(unexpected)


def index_tier3_subjects(
    data_dir: Path,
    cohorts: Sequence[str] | None = None,
    max_subjects_per_cohort: int = 0,
) -> list[dict[str, Any]]:
    """Index the real `.pt` tensors under `datasets/<cohort>/3_tensor/<subject_id>/`.

    - im:      `<subject>/im/**/*.pt` (sorted longitudinally by filename / days_from_t0)
    - gen:     `<subject>/gen/**/*.pt`
    - ehr_tab: `<subject>/ehr_tab/**/*.pt` or `<subject>/ehr/*tab*.pt`
    - ehr_txt: `<subject>/ehr_txt/**/*.pt` or `<subject>/ehr/*txt*.pt`
    """
    records: list[dict[str, Any]] = []
    if not data_dir.is_dir():
        return records

    is_auto_spec = (
        isinstance(cohorts, str) and cohorts.strip().lower() == "auto"
    ) or (
        isinstance(cohorts, Sequence)
        and len(cohorts) == 1
        and str(cohorts[0]).strip().lower() == "auto"
    )
    allow = None if (not cohorts or is_auto_spec) else set(cohorts)
    for c_dir in sorted(data_dir.iterdir()):
        if not c_dir.is_dir() or c_dir.name.startswith((".", "_", "__")):
            continue
        if allow is not None and c_dir.name not in allow:
            continue
        t3 = c_dir / "3_tensor"
        if not t3.is_dir():
            continue

        subj_count = 0
        for s_dir in sorted(t3.iterdir()):
            if not s_dir.is_dir() or s_dir.name.startswith("."):
                continue

            files_by_mod: dict[str, list[Path]] = {m: [] for m in MODALITIES}
            for mod in MODALITIES:
                if (s_dir / mod).is_dir():
                    files_by_mod[mod] = sorted((s_dir / mod).rglob("*.pt"))
            if (s_dir / "ehr").is_dir():
                for p in sorted((s_dir / "ehr").rglob("*.pt")):
                    low = p.name.lower()
                    key = "ehr_txt" if ("txt" in low or "note" in low) else "ehr_tab"
                    files_by_mod[key].append(p)

            # Fallback if flat .pt files sit directly inside the subject folder
            if not any(files_by_mod.values()):
                for p in sorted(s_dir.glob("*.pt")):
                    low = p.name.lower()
                    if "gen" in low:
                        files_by_mod["gen"].append(p)
                    elif "txt" in low or "note" in low:
                        files_by_mod["ehr_txt"].append(p)
                    elif "ehr" in low or "tab" in low:
                        files_by_mod["ehr_tab"].append(p)
                    else:
                        files_by_mod["im"].append(p)

            files_by_mod = {k: v for k, v in files_by_mod.items() if v}
            if not files_by_mod:
                continue

            records.append(
                {
                    "cohort": c_dir.name,
                    "subject_id": f"{c_dir.name}/{s_dir.name}",
                    "files": files_by_mod,
                }
            )
            subj_count += 1
            if max_subjects_per_cohort > 0 and subj_count >= max_subjects_per_cohort:
                break

    return records


def load_trunks(
    head_ckpts: Mapping[str, Path] | Sequence[tuple[str, Path]],
    *,
    device: Any,
    fallback_dim: int = 64,
    allow_simulated: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, int]]]:
    """Build each trunk from its checkpoint, architecture inferred from the weights.

    Returns `(encoders, specs)` with every encoder in eval mode and its parameters
    frozen, which is what both fusion training and evaluation want. A checkpoint that
    cannot be read raises rather than yielding a randomly initialised trunk: an
    untrained encoder still produces latents, still trains, and still reports a loss,
    so a quiet fallback here would be indistinguishable from success.
    """
    from mulbio.models.ehr_jepa import EHRJEPA
    from mulbio.models.genomic_jepa import GenomicJEPA
    from mulbio.models.imaging_jepa import ImagingJEPA

    items = (
        list(head_ckpts.items())
        if isinstance(head_ckpts, Mapping)
        else list(head_ckpts)
    )
    encoders: dict[str, Any] = {}
    specs: dict[str, dict[str, int]] = {}

    for head, path in items:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint for head {head!r} not found: {path}")
        raw = load_checkpoint_any(path)
        block = require_real_data(
            raw, f"the {head!r} trunk at {path}", allow_simulated=allow_simulated
        )
        sd = extract_head_state_dict(raw, head)
        if sd is None:
            raise ValueError(
                f"no state_dict for head {head!r} inside {path}. Refusing to continue with "
                "an untrained trunk, which would still produce latents and still report a loss."
            )
        arch = infer_jepa_arch_from_state_dict(sd, head, fallback_dim=fallback_dim)
        if head == "im":
            enc: Any = ImagingJEPA(
                in_channels=arch["in_channels"],
                patch_size=arch["patch_size"],
                embed_dim=arch["embed_dim"],
                num_heads=arch["num_heads"],
                depth=arch["depth"],
            )
        elif head == "gen":
            enc = GenomicJEPA(
                embed_dim=arch["embed_dim"],
                block_size=16,
                num_heads=arch["num_heads"],
                depth=arch["depth"],
                predictor_depth=arch["predictor_depth"],
                vocab_size=arch["vocab_size"],
                ntv3_dim=arch["ntv3_dim"],
                num_window_set_queries=arch["num_window_set_queries"],
                num_global_set_tokens=arch["num_global_set_tokens"],
            )
        elif head in ("ehr_tab", "ehr_txt"):
            enc = EHRJEPA(
                vocab_size=arch["vocab_size"],
                embed_dim=arch["embed_dim"],
                num_heads=arch["num_heads"],
                depth=arch["depth"],
            )
        else:
            raise ValueError(f"unknown head {head!r}; expected one of {MODALITIES}")

        enc = enc.to(device)
        load_state_dict_lenient(
            enc,
            sd,
            f"{head} (dim={arch['embed_dim']}, depth={arch['depth']}, "
            f"data={describe_provenance(block)}) <- {path}",
        )
        enc.eval()
        for param in enc.parameters():
            param.requires_grad_(False)
        encoders[head] = enc
        specs[head] = arch

    return encoders, specs


def extract_days_from_t0(payload: Any, fallback_path: Path | None = None) -> float:
    if isinstance(payload, dict) and "days_from_t0" in payload:
        val = payload["days_from_t0"]
        try:
            return float(val.item() if hasattr(val, "item") else val)
        except Exception:
            pass
    if fallback_path is not None:
        m = re.search(r"_d([+-]\d+)_", fallback_path.name)
        if m:
            try:
                return float(int(m.group(1)))
            except ValueError:
                pass
    return 0.0


def prepare_im_payload(
    payload: Any, patch_size: int, grid_size: int
) -> tuple[Any, Any]:
    """Normalise an imaging payload to `(patches [N, C*P^3], volume [C, G, G, G])`.

    Split out of `encode_im_payload` so that many subjects can cross the trunk in
    one forward pass. Shape work stays on the payload's own device, which is CPU
    (`index_tier3_subjects` loads with `map_location="cpu"`), so the interpolation
    no longer serialises against the GPU forward it used to precede.
    """
    import torch.nn.functional as F

    vol = (
        payload["volume"]
        if (isinstance(payload, dict) and "volume" in payload)
        else payload
    )
    v = vol.float()
    if v.ndim == 3:
        v = v.unsqueeze(0).unsqueeze(0)
    elif v.ndim == 4:
        v = v.unsqueeze(0)
    if v.shape[-1] != grid_size or v.shape[-2] != grid_size or v.shape[-3] != grid_size:
        v = F.interpolate(
            v,
            size=(grid_size, grid_size, grid_size),
            mode="trilinear",
            align_corners=False,
        )
    # Patchify (1, C, G, G, G) -> (1, N_patches, C * P^3)
    p = patch_size
    patches = v.unfold(2, p, p).unfold(3, p, p).unfold(4, p, p)
    num_p = (grid_size // p) ** 3
    patches = patches.permute(0, 2, 3, 4, 1, 5, 6, 7).contiguous().view(1, num_p, -1)
    return patches.squeeze(0), v.squeeze(0)


def prepare_gen_payload(payload: Any, seq_len: int) -> tuple[Any, Any]:
    """Normalise a genomic payload to `(positions [L], dosages [L])`."""
    import torch

    if isinstance(payload, dict):
        if "positions" in payload and "dosages" in payload:
            pos = payload["positions"].long()
            dos = payload["dosages"].float()
        elif "common_positions" in payload and "common_dosages" in payload:
            pos = payload["common_positions"].long()
            dos = payload["common_dosages"].float()
        else:
            raise KeyError(f"Unrecognized genomic tensor keys: {list(payload.keys())}")
    else:
        raise TypeError("Expected dict payload for genomic static_gen.pt")

    pos = pos.view(-1)[:seq_len]
    dos = dos.view(-1)[:seq_len]
    if pos.numel() < seq_len:
        pad_n = seq_len - pos.numel()
        last_pos = int(pos[-1].item()) if pos.numel() > 0 else 0
        pos = torch.cat([pos, last_pos + torch.arange(1, pad_n + 1, dtype=torch.long)])
        dos = torch.cat([dos, torch.zeros(pad_n, dtype=torch.float32)])
    return pos, dos


# The tensors `GenomicJEPA.encode_windows` takes, in the order it takes them.
GEN_WINDOW_KEYS: tuple[str, ...] = (
    "window_coords",
    "window_valid_mask",
    "token_ids",
    "dosages",
    "ntv3_deltas",
    "is_ntv3_only",
    "token_mask",
)


def build_gen_view_compiler(
    grammar_pt_path: Path | None,
    *,
    ntv3_dim: int = 64,
    num_windows: int = 256,
    max_tokens_per_window: int = 16,
) -> Any | None:
    """Build the deterministic window-set compiler evaluation should encode through.

    This is the same `StochasticGenomicViewCompiler` the training dataloader uses,
    with `is_train=False`. That matters more than it looks: evaluation and
    training then compile a subject's variants with one piece of code rather than
    two, so they cannot drift apart. Reimplementing the compilation here is what
    produced the mismatch this function exists to close -- `encode()` fell back to
    `_flat_to_window_sets`, which hashes genomic position into the token vocabulary
    (`pos % vocab_size`) and zeroes the functional vectors, so the trunk was
    queried with indices unrelated to the grammar it was trained on.

    In eval mode the compiler is fully deterministic: window selection is uniform
    rather than jittered, per-window overflow takes the first entries rather than
    a random sample, and both stochastic rates are zero. Returns `None` when no
    compiled grammar exists, which is the honest answer for a cohort that was
    never tensorized with one -- the caller then keeps the flat path.
    """
    if grammar_pt_path is None:
        return None
    path = Path(grammar_pt_path)
    if not path.is_file():
        return None
    from mulbio.data.genomic_views import (
        GenomicWindowViewConfig,
        StochasticGenomicViewCompiler,
    )

    cfg = GenomicWindowViewConfig(
        num_windows=num_windows,
        max_tokens_per_window=max_tokens_per_window,
        ntv3_dim=ntv3_dim,
    )
    return StochasticGenomicViewCompiler(path, cfg=cfg, is_train=False)


def prepare_gen_window_payload(payload: Any, compiler: Any) -> dict[str, Any]:
    """Compile one subject's `static_gen.pt` into the window-set tensors.

    Returns the `[W]` window tensors and the `[W, M]` element tensors keyed as
    `encode_windows` expects. The compiler emits a student and a teacher view; in
    eval mode they are the same object, so taking the student is not a choice.
    """
    if not isinstance(payload, dict):
        raise TypeError("Expected dict payload for genomic static_gen.pt")
    if "common_base_token_ids" not in payload:
        raise KeyError(
            "genomic payload has no `common_base_token_ids`, so it carries no "
            "grammar tokens to encode: "
            f"{sorted(k for k in payload if not k.startswith('_'))}"
        )
    compiled = compiler.compile_subject_payload(payload)
    out: dict[str, Any] = {
        "window_coords": compiled["window_coords"],
        "window_valid_mask": compiled["window_valid_mask"],
    }
    for key in GEN_WINDOW_KEYS[2:]:
        out[key] = compiled[f"student_{key}"]
    return out


def encode_gen_window_batch(
    enc_gen: Any, packed: Mapping[str, Any], device: Any
) -> Any:
    """Encode stacked window-set tensors into pooled embeddings `[B, E]`.

    Goes through `encode_windows`, the entry point training uses, rather than
    `encode`, which would re-derive token ids by hashing position.
    """
    kwargs = {key: packed[key].to(device) for key in GEN_WINDOW_KEYS}
    out = enc_gen.encode_windows(**kwargs, return_set_tokens=False)
    return out


def prepare_ehr_payload(
    payload: Any, vocab_size: int, seq_len: int
) -> tuple[Any, Any, Any]:
    """Normalise an EHR payload to `(codes [L], values [L], times [L])`."""
    import torch

    codes = None
    vals = None
    times = None
    if isinstance(payload, dict):
        for ck in ("codes", "concept_ids", "token_ids", "input_ids", "tokens"):
            if ck in payload and hasattr(payload[ck], "shape"):
                codes = payload[ck].long().view(-1)
                break
        for vk in ("values", "numeric_values", "vals", "weights"):
            if vk in payload and hasattr(payload[vk], "shape"):
                vals = payload[vk].float().view(-1)
                break
        for tk in ("times", "timestamps", "hours", "days_from_t0", "time_delta"):
            if (
                tk in payload
                and hasattr(payload[tk], "shape")
                and payload[tk].ndim >= 1
            ):
                times = payload[tk].float().view(-1)
                break
    elif hasattr(payload, "shape"):
        codes = payload.long().view(-1)

    if codes is None or codes.numel() == 0:
        raise KeyError("No valid EHR token/code tensor found in payload")

    n = min(seq_len, int(codes.numel()))
    codes = (codes[:n].abs() % max(2, vocab_size - 1)) + 1
    vals = (
        vals[:n]
        if (vals is not None and vals.numel() >= n)
        else torch.zeros(n, dtype=torch.float32)
    )
    times = (
        times[:n]
        if (times is not None and times.numel() >= n)
        else torch.linspace(0.0, 24.0, n)
    )

    if n < seq_len:
        pad = seq_len - n
        codes = torch.cat([codes, torch.zeros(pad, dtype=torch.long)])
        vals = torch.cat([vals, torch.zeros(pad, dtype=torch.float32)])
        last_t = float(times[-1].item()) if n > 0 else 0.0
        times = torch.cat([times, torch.full((pad,), last_t, dtype=torch.float32)])
    return codes, vals, times


# These call each trunk's `encode`, not `forward_jepa(..., mask_ratio=0.0)`.
#
# `forward_jepa` is the pretraining objective's forward pass, and it draws a
# random view whatever the mask ratio: `ImagingJEPA._trim_and_mask_patches`
# takes a contiguous crop of `crop_scale` (0.40-0.90) BEFORE applying the mask,
# so `mask_ratio=0.0` still kept about 42% of a scan. Worse, in eval mode each
# trunk seeds that draw with the batch size -- `manual_seed(1337 + view_slot *
# 997 + bsz)` and its siblings -- so the same subject encoded alone and encoded
# beside five others came out 10% apart, and a cohort's latents depended on how
# the loop happened to chunk it.
#
# `encode` runs the context encoder over the whole input with no sampling. It is
# bit-identical across batch sizes, which is what makes batching safe, and it is
# what "embed this subject" should have meant all along. `real_stages` still
# calls `forward_jepa` with a real mask ratio: measuring the masked objective is
# exactly what it is for.


def encode_im_batch(enc_im: Any, patches: Any, device: Any) -> Any:
    """Encode stacked imaging patches `[B, N, D]` into pooled embeddings `[B, E]`."""
    return enc_im.encode(patches.to(device))


def encode_gen_batch(enc_gen: Any, positions: Any, dosages: Any, device: Any) -> Any:
    """Encode stacked genomic `[B, L]` tensors into pooled embeddings `[B, E]`."""
    return enc_gen.encode(positions.to(device), dosages.to(device))


def encode_ehr_batch(
    enc_ehr: Any, codes: Any, values: Any, times: Any, device: Any
) -> Any:
    """Encode stacked EHR `[B, L]` tensors into pooled embeddings `[B, E]`."""
    return enc_ehr.encode(codes.to(device), values.to(device), times.to(device))


def encode_im_payload(
    enc_im: Any, payload: Any, patch_size: int, grid_size: int, device: Any
) -> Any:
    """Single-subject imaging encode. Returns `(pooled [E], volume [C, G, G, G])` on `device`."""
    patches, volume = prepare_im_payload(payload, patch_size, grid_size)
    pooled = encode_im_batch(enc_im, patches.unsqueeze(0), device)
    return pooled.squeeze(0), volume.to(device)


def encode_gen_payload(
    enc_gen: Any,
    payload: Any,
    seq_len: int,
    device: Any,
    compiler: Any | None = None,
) -> Any:
    """Single-subject genomic encode via compiled Set-BPE windows (+ CADD) when available."""
    if isinstance(payload, Mapping) and "common_base_token_ids" in payload:
        eff_comp = compiler
        if eff_comp is None:
            from mulbio.data.genomic_views import (
                GenomicWindowViewConfig,
                StochasticGenomicViewCompiler,
            )

            k_d = int(getattr(enc_gen, "ntv3_dim", 64) or 64)
            eff_comp = StochasticGenomicViewCompiler(
                None, cfg=GenomicWindowViewConfig(ntv3_dim=k_d), is_train=False
            )
        win_pack = prepare_gen_window_payload(payload, eff_comp)
        batched = {k: win_pack[k].unsqueeze(0) for k in GEN_WINDOW_KEYS}
        return encode_gen_window_batch(enc_gen, batched, device).squeeze(0)
    pos, dos = prepare_gen_payload(payload, seq_len)
    return encode_gen_batch(
        enc_gen, pos.unsqueeze(0), dos.unsqueeze(0), device
    ).squeeze(0)


def encode_ehr_payload(
    enc_ehr: Any, payload: Any, vocab_size: int, seq_len: int, device: Any
) -> Any:
    """Single-subject EHR encode. Returns pooled `[E]`."""
    codes, vals, times = prepare_ehr_payload(payload, vocab_size, seq_len)
    return encode_ehr_batch(
        enc_ehr, codes.unsqueeze(0), vals.unsqueeze(0), times.unsqueeze(0), device
    ).squeeze(0)


def load_stage2(
    path: Path, *, device: Any, allow_simulated: bool = False
) -> dict[str, Any]:
    """Rebuild the stage-2 adapters, fusion block and shared latent space from a checkpoint.

    The checkpoint written by `submit_job.py --stage2-only` is self-describing -- it
    carries `modalities`, `latent_dim` and `head_specs` alongside the weights -- so the
    modules are reconstructed exactly as stage 2 built them rather than from a guess
    that happens to load.
    """
    from torch import nn

    from mulbio.models.fusion import ModalityFusionBlock
    from mulbio.models.latent_space import SharedLatentSpace
    from mulbio.models.procrustes_align import ProcrustesPreAlign

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"stage-2 checkpoint not found: {path}")
    obj = load_checkpoint_any(path)
    block = require_real_data(
        obj, f"the stage-2 checkpoint at {path}", allow_simulated=allow_simulated
    )
    if not isinstance(obj, dict) or "fusion" not in obj:
        raise ValueError(
            f"{path} does not look like a stage-2 checkpoint (no 'fusion' entry). "
            "Refusing to continue with a randomly initialised fusion block."
        )

    modalities = tuple(obj.get("modalities") or ())
    latent_dim = int(obj.get("latent_dim", 0))
    head_specs: dict[str, dict[str, int]] = dict(obj.get("head_specs") or {})
    if not modalities or latent_dim <= 0:
        raise ValueError(
            f"{path} records modalities={modalities!r} latent_dim={latent_dim!r}"
        )

    adapters = nn.ModuleDict()
    for head in modalities:
        in_dim = int(head_specs.get(head, {}).get("embed_dim", latent_dim))
        adapters[head] = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
    adapters = adapters.to(device)
    fusion = ModalityFusionBlock(
        modalities=modalities, latent_dim=latent_dim, num_heads=4
    ).to(device)
    latent_space = SharedLatentSpace(
        genomic_dim=latent_dim,
        imaging_dim=latent_dim,
        ehr_dim=latent_dim,
        shared_dim=latent_dim,
    ).to(device)

    if obj.get("adapters"):
        load_state_dict_lenient(adapters, obj["adapters"], f"stage2 adapters <- {path}")

    pre_align: ProcrustesPreAlign | None = None
    if isinstance(obj.get("procrustes_align"), dict):
        pre_align = (
            ProcrustesPreAlign.from_state_dict(
                obj["procrustes_align"],
                anchor=obj.get("procrustes_anchor"),
            )
            .to(device)
            .eval()
        )
        for head in modalities:
            if head in pre_align.modalities and head in adapters:
                adapters[head] = nn.Sequential(
                    pre_align.as_modality_layer(head).to(device),
                    adapters[head],
                )

    load_state_dict_lenient(fusion, obj["fusion"], f"stage2 fusion <- {path}")
    if obj.get("latent_space"):
        load_state_dict_lenient(
            latent_space, obj["latent_space"], f"stage2 latent_space <- {path}"
        )

    for module in (adapters, fusion, latent_space):
        module.eval()
        for param in module.parameters():
            param.requires_grad_(False)

    return {
        "adapters": adapters,
        "procrustes_align": pre_align,
        "fusion": fusion,
        "latent_space": latent_space,
        "modalities": modalities,
        "latent_dim": latent_dim,
        "head_specs": head_specs,
        "data_provenance": block,
        "schema_version": obj.get("schema_version"),
        "loaded_sources": obj.get("loaded_sources"),
        "cohort_subjects": obj.get("cohort_subjects"),
        "final_loss": obj.get("final_loss"),
        "path": str(path),
    }
