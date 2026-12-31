"""What a checkpoint was trained on, recorded in the checkpoint itself.

A checkpoint used to carry weights and nothing else, so one trained on fabricated
tensors was indistinguishable from one trained on a cohort: same filename, same
state_dict keys, same MLflow metric names. That is exactly how a smoke run's
`fusion_predictor.pt` could be handed to the evaluator and produce a full page of
plausible numbers for a model that had seen no data.

The fix is not to remove simulation -- a planted-factor cohort is the only way to run a
controlled ablation, because real data has no ground-truth generative factors -- but to
make simulated and real artifacts tell themselves apart. Every saver writes a
`data_provenance` block; every loader reads it and refuses `simulated` unless the caller
says otherwise in as many words.

A checkpoint written before this existed carries no block at all. That is treated as
`unknown` and allowed, because refusing it would break every artifact already on disk,
but it is reported so the gap is visible rather than assumed benign.
"""

from __future__ import annotations

from typing import Any, Literal

__all__ = [
    "PROVENANCE_KEY",
    "DataSource",
    "SimulatedCheckpointError",
    "describe_provenance",
    "make_provenance",
    "read_provenance",
    "require_real_data",
]

#: Key under which the block is stored in a checkpoint dict.
PROVENANCE_KEY = "data_provenance"

DataSource = Literal["tier3_real", "simulated", "unknown"]


class SimulatedCheckpointError(RuntimeError):
    """A checkpoint trained on fabricated data was handed to a real-data path."""


def make_provenance(
    source: DataSource,
    *,
    cohorts: dict[str, int] | None = None,
    n_subjects: int | None = None,
    detail: str | None = None,
) -> dict[str, Any]:
    """The block a saver writes. `source` is the only field a loader acts on."""
    block: dict[str, Any] = {"source": source}
    if cohorts:
        block["cohorts"] = dict(sorted(cohorts.items()))
    if n_subjects is not None:
        block["n_subjects"] = int(n_subjects)
    if detail:
        block["detail"] = detail
    return block


def read_provenance(obj: Any) -> dict[str, Any]:
    """The block from a loaded checkpoint, or an `unknown` stand-in if it has none."""
    if isinstance(obj, dict):
        block = obj.get(PROVENANCE_KEY)
        if isinstance(block, dict) and block.get("source"):
            return dict(block)
    return {
        "source": "unknown",
        "detail": "this checkpoint predates provenance stamping",
    }


def describe_provenance(block: dict[str, Any]) -> str:
    """One line for a log, naming the source and what it covered."""
    source = str(block.get("source", "unknown"))
    if source == "simulated":
        return "simulated (planted factors, no real subjects)"
    bits = [source]
    if block.get("n_subjects") is not None:
        bits.append(f"{block['n_subjects']} subjects")
    if block.get("cohorts"):
        bits.append(", ".join(sorted(block["cohorts"])))
    return " | ".join(bits)


def require_real_data(
    obj: Any, label: str, *, allow_simulated: bool = False
) -> dict[str, Any]:
    """Refuse a simulated checkpoint on a path that reports real-data results.

    Returns the provenance block so the caller can record it. `allow_simulated=True` is
    for the ablation harness, which is supposed to be running on planted factors and
    writes its results where stage 5 will not render them.
    """
    block = read_provenance(obj)
    if block.get("source") == "simulated" and not allow_simulated:
        raise SimulatedCheckpointError(
            f"{label} was trained on simulated data ({block.get('detail') or 'planted factors'}). "
            "Refusing to use it where results are reported as measurements: it produces "
            "latents, trains, and scores exactly like a real checkpoint, so nothing further "
            "down would notice. Pass allow_simulated=True only from the ablation harness."
        )
    return block
