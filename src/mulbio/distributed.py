"""Multi-process data-parallel training, inert unless launched under `torchrun`.

Nothing here changes a single-process run: `init_distributed` returns a context
with `enabled=False` when `WORLD_SIZE` is unset or 1, and every helper then
degrades to the plain call it wraps. That matters more than the distributed path
itself, because the single-device path is the one every test and every existing
run takes.

The one subtlety worth stating. `DistributedDataParallel` synchronises gradients
in the backward pass of whatever ran through its `forward`, and the trunks here
are driven through `forward_jepa`, `forward_views` and `forward_window_jepa`
instead. Calling those on `ddp.module` directly would run, train, and report a
falling loss while each rank optimised its own private copy -- the failure would
show up only as a model that is worse than a single-GPU run for no visible
reason. `JEPADispatch` exists so that every one of those entry points goes
through `forward`, and `jepa_call` is how the trainer reaches them.

Launch:

    torchrun --nproc_per_node=4 -m mulbio.training.trainer --config configs/stage1_im_brain_auto.json
"""

from __future__ import annotations

import datetime
import logging
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

__all__ = [
    "DistributedContext",
    "JEPADispatch",
    "init_distributed",
    "jepa_call",
    "shutdown_distributed",
    "unwrap",
]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DistributedContext:
    """Where this process sits in the job. `enabled=False` means a normal single run."""

    enabled: bool = False
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    backend: str = ""

    @property
    def is_main(self) -> bool:
        """Only the main process should write checkpoints, logs or tracking records."""
        return self.rank == 0


def init_distributed(
    *,
    requested_device: torch.device | None = None,
    timeout_minutes: int = 30,
) -> tuple[DistributedContext, torch.device | None]:
    """Join the process group if `torchrun` started us; otherwise do nothing.

    Returns `(context, device)`. `device` is `None` when not distributed, so the
    caller keeps whatever it had already resolved. Under `torchrun` with CUDA
    each rank is pinned to its own `cuda:<local_rank>`, which is what makes
    `device_ids=[local_rank]` correct later.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return DistributedContext(), None

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available() and (
        requested_device is None or requested_device.type == "cuda"
    )
    backend = "nccl" if use_cuda else "gloo"

    if not dist.is_available():
        raise RuntimeError(
            "WORLD_SIZE>1 but torch.distributed is unavailable in this build, so the ranks "
            "cannot exchange gradients. Run without torchrun, or install a torch built with "
            "distributed support."
        )
    if not dist.is_initialized():
        # `env://` rendezvous needs a free TCP port, and a port that was free when
        # the launcher checked can be taken by the time the ranks bind it. A file
        # on a filesystem every rank shares has no such window, so honour one when
        # the environment names it; `torchrun` sets neither variable, so the
        # default stays `env://` and nothing changes for an ordinary launch.
        init_method = os.environ.get("MULBIO_DIST_INIT_METHOD") or None
        timeout = datetime.timedelta(minutes=timeout_minutes)
        if init_method:
            # Unlike `env://`, an explicit rendezvous does not read RANK and
            # WORLD_SIZE from the environment -- it requires them as arguments.
            dist.init_process_group(
                backend=backend,
                timeout=timeout,
                init_method=init_method,
                rank=rank,
                world_size=world_size,
            )
        else:
            dist.init_process_group(backend=backend, timeout=timeout)

    device: torch.device
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    ctx = DistributedContext(
        enabled=True,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        backend=backend,
    )
    log.info("distributed: rank %d/%d on %s via %s", rank, world_size, device, backend)
    return ctx, device


def shutdown_distributed(ctx: DistributedContext) -> None:
    """Drain and tear down the process group. Safe to call when not distributed."""
    if not ctx.enabled or not dist.is_available() or not dist.is_initialized():
        return
    try:
        dist.barrier()
    finally:
        dist.destroy_process_group()


class JEPADispatch(torch.nn.Module):
    """Expose a trunk's several forward entry points through a single `forward`.

    `DistributedDataParallel` only hooks what passes through `forward`. The
    trunks are driven through `forward_jepa`, `forward_views` and
    `forward_window_jepa`, so without this the backward pass would never
    all-reduce and each rank would quietly train its own model.
    """

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, method: str, *args: Any, **kwargs: Any) -> Any:
        fn = getattr(self.inner, method, None)
        if fn is None:
            raise AttributeError(
                f"{type(self.inner).__name__} has no {method!r}; the trainer asked for a "
                "forward entry point this trunk does not define"
            )
        return fn(*args, **kwargs)


def jepa_call(model: torch.nn.Module, method: str, *args: Any, **kwargs: Any) -> Any:
    """Call a trunk's forward entry point, through DDP when the model is wrapped."""
    if isinstance(model, (DistributedDataParallel, JEPADispatch)):
        return model(method, *args, **kwargs)
    fn = getattr(model, method)
    return fn(*args, **kwargs)


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """The bare trunk underneath any DDP and dispatch wrappers.

    Checkpoints and EMA updates must use this: saving a DDP-wrapped model writes
    every key with a `module.` prefix, which then fails to load anywhere else.
    """
    seen = model
    for _ in range(4):
        if isinstance(seen, DistributedDataParallel):
            seen = seen.module
        elif isinstance(seen, JEPADispatch):
            seen = seen.inner
        else:
            return seen
    return seen
