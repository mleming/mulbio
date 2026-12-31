"""One place that decides what hardware a run uses.

`resolve_device` used to live in `trainer.py` and had exactly one caller, so
every other entry point rolled its own `"cuda" if torch.cuda.is_available() else
"cpu"`. That ternary has no `mps` branch, which meant `--device auto` silently
chose CPU on Apple Silicon everywhere except stage-1 training -- a correctness
cliff that looked like a performance one, because the run still completed.

`configure_backend` carries the settings that are free speed on the hardware
that supports them and no-ops elsewhere, so entry points get them by calling one
function rather than by each remembering to.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

__all__ = [
    "configure_backend",
    "describe_device",
    "maybe_compile",
    "resolve_device",
]

log = logging.getLogger(__name__)


def resolve_device(requested: str | torch.device = "auto") -> torch.device:
    """Pick a device, preferring CUDA, then Apple MPS, then CPU.

    Anything other than `"auto"` is honoured verbatim so a caller can force a
    device, including forcing `"cpu"` on a machine that has a GPU.
    """
    if isinstance(requested, torch.device):
        return requested
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device | str) -> str:
    """Human-readable device description for run logs."""
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_available():
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        name = torch.cuda.get_device_name(index)
        total_gb = torch.cuda.get_device_properties(index).total_memory / (1024**3)
        visible = torch.cuda.device_count()
        suffix = f", {visible} visible" if visible > 1 else ""
        return f"cuda:{index} ({name}, {total_gb:.1f} GiB{suffix})"
    if device.type == "mps":
        return "mps (Apple Silicon; no AMP, no multi-device)"
    return "cpu"


def configure_backend(
    device: torch.device | str,
    *,
    matmul_precision: str = "high",
) -> None:
    """Apply backend settings that are free throughput where they apply.

    `matmul_precision="high"` lets Ampere and newer run fp32 matmuls through
    TensorFloat-32, which is a large speedup for the fp32 paths and is why it
    defaults on. Pass `"highest"` to keep strict fp32 if a numerical comparison
    needs it. Everything here is a no-op off CUDA.
    """
    if torch.device(device).type != "cuda":
        return
    try:
        torch.set_float32_matmul_precision(matmul_precision)
    except (AttributeError, ValueError) as exc:  # older torch, or an unknown mode
        log.debug(
            "could not set float32 matmul precision to %r: %s", matmul_precision, exc
        )


def maybe_compile(model: Any, *, enabled: bool, device: torch.device | str) -> Any:
    """Optionally wrap a model in `torch.compile`, returning it unchanged on failure.

    Off by default wherever this is wired up. Compilation costs a warmup of
    minutes, recompiles whenever an input shape changes, and raises on some model
    code; none of that is worth imposing on a run that did not ask for it. A
    failure here must never be fatal -- the uncompiled model is correct.
    """
    if not enabled:
        return model
    if torch.device(device).type != "cuda":
        log.info("torch.compile requested but device is not CUDA; running uncompiled")
        return model
    compile_fn = getattr(torch, "compile", None)
    if compile_fn is None:
        log.info(
            "torch.compile is unavailable in torch %s; running uncompiled",
            torch.__version__,
        )
        return model
    try:
        return compile_fn(model)
    except Exception as exc:  # noqa: BLE001 - never let compilation break a run
        log.warning("torch.compile failed (%s); running uncompiled", exc)
        return model


def default_pin_memory(device: torch.device | str | None = None) -> bool:
    """Whether `DataLoader(pin_memory=...)` should be on.

    Pinning only helps a CUDA host-to-device copy. Switched on elsewhere it costs
    a page-locked staging copy per batch and makes PyTorch warn on every loader.
    """
    if device is None:
        return torch.cuda.is_available()
    return torch.device(device).type == "cuda"


def distributed_env() -> tuple[int, int, int]:
    """Return `(rank, world_size, local_rank)` from the torchrun environment.

    All ones and zeros when not launched under `torchrun`, so a caller can treat
    the single-process case as world size 1 without branching.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return rank, world_size, local_rank
