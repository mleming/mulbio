"""Multi-rank training has to actually share gradients.

The failure this guards against is silent. `DistributedDataParallel` all-reduces
gradients in the backward pass of whatever went through its `forward`, and these
trunks are driven through `forward_jepa`, `forward_views` and
`forward_window_jepa`. Reach those on `ddp.module` instead and the run still
starts, still reports a falling loss and still writes a checkpoint -- while each
rank optimises a private copy of the model and the job produces N divergent
models for the price of N GPUs. Nothing in the logs says so.

`JEPADispatch` is what routes those entry points through `forward`, so the test
here is the one that proves it works: two ranks are given deliberately different
batches, and after one optimiser step their weights must match. The companion
test removes the wrapper and requires them NOT to match -- without it, a test
that passes for the wrong reason (both ranks seeing identical data, say) would
look exactly the same.

Two ranks of gloo on CPU test the plumbing, not the hardware; NCCL on real GPUs
is not reachable from CI.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.distributed.is_available(),
    reason="torch.distributed unavailable in this build",
)

REPO_ROOT = Path(__file__).resolve().parent.parent

WORKER = '''
import os, sys, torch
sys.path.insert(0, {src!r})
from torch.nn.parallel import DistributedDataParallel
from mulbio.distributed import (
    JEPADispatch, init_distributed, jepa_call, shutdown_distributed, unwrap,
)

WRAP = os.environ["WRAP_IN_DDP"] == "1"
rank = int(os.environ["RANK"])

ctx, _ = init_distributed()
assert ctx.enabled and ctx.world_size == 2, ctx


class Trunk(torch.nn.Module):
    """Stands in for a JEPA trunk: the entry point is not `forward`."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)          # identical init on every rank
        self.net = torch.nn.Linear(4, 3)

    def forward_jepa(self, x):
        return self.net(x).pow(2).mean()


model = Trunk()
trained = DistributedDataParallel(JEPADispatch(model)) if WRAP else model
opt = torch.optim.SGD(model.parameters(), lr=0.5)

# Deliberately different data per rank: identical batches would make the two
# ranks agree whether or not anything was ever all-reduced.
torch.manual_seed(100 + rank)
batch = torch.randn(8, 4)

# Through `jepa_call`, because that is what `trainer.py` calls: testing
# `trained(...)` directly would leave the routing itself unexercised.
loss = jepa_call(trained, "forward_jepa", batch)
opt.zero_grad(set_to_none=True)
loss.backward()
opt.step()

assert unwrap(trained) is model, "unwrap did not return the bare trunk"
torch.save(unwrap(trained).net.weight.detach().clone(), os.environ["OUT"])

# Drop the DDP wrapper before tearing the process group down. Its reducer holds
# Gloo references, and destroying the group underneath a live reducer leaves the
# destructor to run at interpreter shutdown, where a raised C++ exception has
# nowhere to go: the rank dies with SIGABRT and "terminate called without an
# active exception". That is a shutdown race, so it only shows up under load --
# roughly one run in four with a full suite alongside it.
del trained
shutdown_distributed(ctx)
'''


def _free_port() -> int:
    """A port that was free a moment ago. Nothing can reserve one for a child."""
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", 0))
        return int(sock.getsockname()[1])


# The rendezvous port has to be closed before the ranks can bind it, so another
# process can take it in between. That is the environment, not the code under
# test, so it is retried -- but only on that signature, or a real failure to
# rendezvous would be retried away too.
_PORT_RACE = (
    "address already in use",
    "connection refused",
    "connection reset",
    # A rank aborting during teardown rather than failing the work itself.
    "terminate called without an active exception",
)
_ATTEMPTS = 3


def _launch(
    tmp_path: Path, script: Path, *, wrap: bool, attempt: int
) -> tuple[int, str, list[Path]]:
    # File rendezvous, not a TCP port. `env://` needs a port that is free when
    # the ranks bind it, and the launcher has to close its probe socket first, so
    # something else can take it in between -- which is the flake the retry below
    # exists for. A file on a path only this test owns has no such window.
    rendezvous = tmp_path / f"rendezvous_try{attempt}"
    outs = [tmp_path / f"rank{r}_try{attempt}.pt" for r in range(2)]
    procs = []
    for rank in range(2):
        env = {
            "PATH": "/usr/bin:/bin",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(_free_port()),
            "MULBIO_DIST_INIT_METHOD": f"file://{rendezvous}",
            "WORLD_SIZE": "2",
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WRAP_IN_DDP": "1" if wrap else "0",
            "OUT": str(outs[rank]),
            "OMP_NUM_THREADS": "1",
        }
        procs.append(
            subprocess.Popen(
                [sys.executable, str(script)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    worst, errors = 0, []
    for rank, proc in enumerate(procs):
        try:
            _, err = proc.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, err = proc.communicate()
            err = (err or "") + "\n[rank timed out after 180s]"
        if proc.returncode != 0:
            worst = proc.returncode
            errors.append(f"rank {rank} (exit {proc.returncode}):\n{err}")
    return worst, "\n".join(errors), outs


def _run_two_ranks(tmp_path: Path, *, wrap: bool) -> tuple[torch.Tensor, torch.Tensor]:
    script = tmp_path / "worker.py"
    script.write_text(WORKER.format(src=str(REPO_ROOT / "src")), encoding="utf-8")

    last = ""
    for attempt in range(_ATTEMPTS):
        code, errors, outs = _launch(tmp_path, script, wrap=wrap, attempt=attempt)
        if code == 0:
            return torch.load(outs[0], weights_only=True), torch.load(
                outs[1], weights_only=True
            )
        last = errors
        if not any(sig in errors.lower() for sig in _PORT_RACE):
            break
        time.sleep(1.0 + attempt)
    pytest.fail(f"two-rank launch failed after {_ATTEMPTS} attempts:\n{last}")


def test_ddp_shares_gradients_across_ranks(tmp_path: Path) -> None:
    left, right = _run_two_ranks(tmp_path, wrap=True)
    torch.testing.assert_close(
        left,
        right,
        rtol=1e-6,
        atol=1e-7,
        msg=lambda default: (
            "two ranks ended a step with different weights, so gradients were never "
            "all-reduced: the trunk's forward entry point is not reaching DDP's `forward`, "
            f"and a multi-GPU run is silently training one model per GPU.\n{default}"
        ),
    )


def test_without_the_dispatch_wrapper_the_ranks_diverge(tmp_path: Path) -> None:
    """Control: the test above must be able to fail."""
    left, right = _run_two_ranks(tmp_path, wrap=False)
    assert not torch.allclose(left, right, rtol=1e-6, atol=1e-7), (
        "two ranks given different data converged to the same weights with no DDP at all, "
        "so the sharing test above proves nothing"
    )


def test_single_process_runs_report_themselves_as_not_distributed() -> None:
    """Everything above must stay inert for an ordinary run."""
    from mulbio.distributed import init_distributed

    ctx, device = init_distributed()
    assert not ctx.enabled and ctx.world_size == 1 and ctx.is_main
    assert (
        device is None
    ), "a single-process run must keep the device the caller resolved"
