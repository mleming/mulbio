"""Find the cohorts that actually hold a modality, instead of listing them by hand.

A config that names its cohorts explicitly goes stale the moment one is added or
removed, and every stage config has to repeat the same list. The Tier-3 layout is
`datasets/<cohort>/3_tensor/<subject>/<modality>/`, with imaging nested one deeper as
`im/<body_part>/`, so the cohorts holding a modality can simply be read off the disk.

Two things this must not do, because both would be worse than a stale list:

* **Resolve to nothing in silence.** A config asking for `gen` on a machine where no
  cohort has been tensorized would otherwise train on an empty set and report a loss.
  `discover_cohorts` returning empty is a hard error at the call site.
* **Leave no record.** `"auto"` makes a run depend on the state of a directory, so the
  resolved list has to be written into the run's metrics or the run cannot be
  reproduced later. `describe_discovery` builds that record.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from mulbio.data.utils import DATA_ROOT, VALID_MODALITIES

__all__ = [
    "AUTO",
    "DiscoveryError",
    "describe_discovery",
    "discover_cohorts",
    "is_auto",
    "resolve_datasets",
]

#: The sentinel a config uses in place of an explicit cohort list.
AUTO = "auto"


class DiscoveryError(RuntimeError):
    """A modality was requested that no tensorized cohort provides."""


def is_auto(spec: Any) -> bool:
    """Whether a `data.dataset` value asks for discovery."""
    if isinstance(spec, str):
        return spec.strip().lower() == AUTO
    if isinstance(spec, (list, tuple)) and len(spec) == 1:
        return is_auto(spec[0])
    return False


def discover_cohorts(
    modality: str,
    data_root: Path | str | None = None,
    max_probe: int = 8,
) -> list[str]:
    """Cohorts whose Tier 3 holds `modality` (e.g. `"gen"`, `"im/brain"`), sorted.

    Only the first `max_probe` subject directories of each cohort are examined: a
    cohort either tensorized a modality or it did not, so walking every subject would
    cost a great deal to learn the same thing. Sorted so a split computed from the
    result is reproducible.
    """
    rel = Path(modality.strip().strip("/"))
    # A typo'd modality would otherwise match no directory and look exactly like a
    # cohort that was never tensorized, so check it against the canonical set first.
    if rel.parts[0] not in VALID_MODALITIES:
        raise DiscoveryError(
            f"Unknown modality {modality!r}: {rel.parts[0]!r} is not one of "
            f"{sorted(VALID_MODALITIES)}. Imaging is given as 'im/<body_part>'."
        )
    root = Path(data_root) if data_root is not None else DATA_ROOT
    found: list[str] = []
    if not root.is_dir():
        return found
    for cohort_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        tier3 = cohort_dir / "3_tensor"
        if not tier3.is_dir():
            continue
        subjects = [
            p
            for p in sorted(tier3.iterdir())
            if p.is_dir() and not p.name.startswith(".")
        ]
        if any((subject / rel).is_dir() for subject in subjects[:max_probe]):
            found.append(cohort_dir.name)
    return found


def resolve_datasets(
    modalities: Sequence[str],
    data_root: Path | str | None = None,
    max_probe: int = 8,
) -> list[str]:
    """Cohorts holding *every* requested modality, sorted. Raises if there are none.

    Intersection rather than union: a config listing two modalities is describing
    subjects that have both, and a cohort missing one cannot supply those pairs.
    """
    mods = [str(m) for m in modalities if str(m).strip()]
    if not mods:
        raise DiscoveryError(
            'data.dataset is "auto", but no data.modalities were given, so there is '
            "nothing to search for. Name the modalities, or list cohorts explicitly."
        )
    per_modality = {m: discover_cohorts(m, data_root, max_probe) for m in mods}
    common: set[str] | None = None
    for hits in per_modality.values():
        common = set(hits) if common is None else common & set(hits)
    resolved = sorted(common or ())
    if not resolved:
        root = Path(data_root) if data_root is not None else DATA_ROOT
        detail = "; ".join(
            f"{m}: {hits or 'no cohort'}" for m, hits in per_modality.items()
        )
        raise DiscoveryError(
            f'data.dataset is "auto" and no tensorized cohort under {root} holds every '
            f"requested modality ({', '.join(mods)}). Found -- {detail}. Training would "
            "otherwise proceed on an empty set and still report a loss. Run the cohort's "
            "3_tensorize.py, or name the cohorts explicitly."
        )
    return resolved


def describe_discovery(
    modalities: Iterable[str],
    resolved: Sequence[str],
    data_root: Path | str | None = None,
) -> dict[str, Any]:
    """A record of what `"auto"` resolved to, for the run's metrics.

    Without this a run cannot be reproduced: the config says `"auto"` and the answer
    lived in a directory listing that has since changed.
    """
    root = Path(data_root) if data_root is not None else DATA_ROOT
    return {
        "dataset_spec": AUTO,
        "modalities": [str(m) for m in modalities],
        "data_root": str(root),
        "resolved_cohorts": list(resolved),
        "n_resolved": len(resolved),
    }
