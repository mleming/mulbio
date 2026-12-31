"""
Turn per-subject `censoring` metadata into discrete-time survival labels.

`CensoredSurvivalHead` wants `(time_bins, events)`. The ETL writes neither: it
writes a `censoring` dict into `subject_timeline.json`, which rides through
`dataset.py` and `collate.py` as an opaque payload and stops there. The only
place the head has ever been trained is `scripts/build_pages_assets.py`, on a
synthetic cohort whose labels are fabricated. This module is the missing bridge.

Two cohorts record mortality, and they record different things:

  mimic_iv   `deceased` (bool) and, when deceased, `death_days_from_t0`.
             A real time-to-event, from `deathtime` or the state-registry `dod`.
  eicu       `icu_mortality` / `hospital_mortality` (binary) plus
             `censor_days_from_t0`, the last ICU discharge offset. There is no
             death date: for a patient who expired, discharge IS the event time,
             so the horizon is hours-to-weeks rather than a year.

Neither is interchangeable with the other and pooling them silently mixes an
acute discharge horizon with a registry follow-up window, so the schema is
detected per subject and reported.

The zero-event guard matters more than it looks. `preprocessed.py` defaults
`event_observed` to 0 when a payload lacks it, and no tensorizer writes that key,
so a survival run wired through that path sees a cohort where nobody died. The
likelihood is still finite and training converges to a degenerate all-censored
solution without raising. `build_survival_labels` refuses instead.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

# Clinically conventional horizons: acute ICU through one year.
DEFAULT_HORIZON_DAYS: tuple[float, ...] = (
    1.0,
    3.0,
    7.0,
    14.0,
    30.0,
    90.0,
    180.0,
    365.0,
)

SCHEMA_MIMIC = "mimic_iv"
SCHEMA_EICU = "eicu"
SCHEMA_UNKNOWN = "unknown"


@dataclass(frozen=True)
class SurvivalLabels:
    """Discrete-time labels plus the bookkeeping needed to interpret them."""

    time_bins: torch.Tensor
    events: torch.Tensor
    horizon_days: tuple[float, ...]
    schemas: tuple[str, ...]
    n_events: int
    n_censored: int
    n_dropped: int
    followup_source: tuple[str, ...]

    @property
    def num_bins(self) -> int:
        return len(self.horizon_days)

    @property
    def event_rate(self) -> float:
        total = self.n_events + self.n_censored
        return self.n_events / total if total else 0.0

    def summary(self) -> dict[str, Any]:
        by_schema: dict[str, int] = {}
        for s in self.schemas:
            by_schema[s] = by_schema.get(s, 0) + 1
        return {
            "n_subjects": int(self.time_bins.numel()),
            "n_events": self.n_events,
            "n_censored": self.n_censored,
            "n_dropped": self.n_dropped,
            "event_rate": round(self.event_rate, 6),
            "num_bins": self.num_bins,
            "horizon_days": list(self.horizon_days),
            "schemas": by_schema,
        }


def detect_schema(censoring: Mapping[str, Any]) -> str:
    """Which cohort's mortality convention this dict follows."""
    if "deceased" in censoring or "death_days_from_t0" in censoring:
        return SCHEMA_MIMIC
    if "hospital_mortality" in censoring or "icu_mortality" in censoring:
        return SCHEMA_EICU
    return SCHEMA_UNKNOWN


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value) > 0.0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "expired", "deceased"}
    return False


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        f = float(value.item())
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        try:
            f = float(value)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def extract_event(
    censoring: Mapping[str, Any],
    last_event_days: float | None = None,
    eicu_event_key: str = "hospital_mortality",
) -> tuple[bool, float | None, str, str]:
    """
    Reduce one `censoring` dict to `(event_observed, time_days, schema, source)`.

    `source` records where the time came from, because the answer differs in kind:
    an observed death date is not the same quantity as "the last time we saw this
    patient", and a cohort's follow-up should not be silently reconstructed from
    its event density without that being visible.
    """
    schema = detect_schema(censoring)

    if schema == SCHEMA_MIMIC:
        event = _as_bool(censoring.get("deceased"))
        if event:
            t = _as_float(censoring.get("death_days_from_t0"))
            if t is not None:
                return True, t, schema, "death_days_from_t0"
            # Flagged deceased with no date: unusable as a time-to-event.
            return False, last_event_days, schema, "deceased_without_date"
        t = _as_float(censoring.get("censor_days_from_t0"))
        if t is not None:
            return False, t, schema, "censor_days_from_t0"
        # MIMIC-IV wrote no explicit follow-up end for survivors; fall back to the
        # last observed event, which UNDERSTATES true follow-up.
        return False, last_event_days, schema, "last_observed_event"

    if schema == SCHEMA_EICU:
        event = _as_bool(censoring.get(eicu_event_key, censoring.get("icu_mortality")))
        t = _as_float(censoring.get("censor_days_from_t0"))
        if t is None:
            t = last_event_days
            return event, t, schema, "last_observed_event"
        # For an expired patient the final discharge offset IS the death time.
        return event, t, schema, "censor_days_from_t0"

    return False, last_event_days, SCHEMA_UNKNOWN, "no_censoring_fields"


def _bin_index(time_days: float, horizon_days: Sequence[float]) -> int:
    """Index of the first horizon at or past `time_days`; last bin absorbs the tail."""
    for i, edge in enumerate(horizon_days):
        if time_days <= edge:
            return i
    return len(horizon_days) - 1


def build_survival_labels(
    censoring: Sequence[Mapping[str, Any]],
    last_event_days: Sequence[float | None] | None = None,
    horizon_days: Sequence[float] = DEFAULT_HORIZON_DAYS,
    require_events: bool = True,
    min_events: int = 1,
    eicu_event_key: str = "hospital_mortality",
) -> SurvivalLabels:
    """
    Build `(time_bins, events)` for `CensoredSurvivalHead.negative_log_likelihood`.

    Subjects with no usable time are dropped rather than assigned bin 0, which
    would otherwise read as "died immediately" and bias every hazard upward.

    Raises when fewer than `min_events` events survive: a survival model fitted on
    an all-censored cohort trains quietly to a degenerate solution, and that is the
    exact failure the current default-to-censored path would produce.
    """
    if not horizon_days or any(
        b <= a for a, b in zip(horizon_days, horizon_days[1:], strict=False)
    ):
        raise ValueError(
            f"horizon_days must be strictly increasing and non-empty, got {horizon_days!r}"
        )

    n = len(censoring)
    lasts: Sequence[float | None] = (
        last_event_days if last_event_days is not None else [None] * n
    )
    if len(lasts) != n:
        raise ValueError(f"last_event_days has length {len(lasts)}, expected {n}")

    bins: list[int] = []
    evs: list[int] = []
    schemas: list[str] = []
    sources: list[str] = []
    dropped = 0

    for cen, last in zip(censoring, lasts, strict=True):
        cen = cen or {}
        event, t_days, schema, source = extract_event(
            cen, last, eicu_event_key=eicu_event_key
        )
        if t_days is None or t_days < 0.0:
            dropped += 1
            continue
        bins.append(_bin_index(float(t_days), horizon_days))
        evs.append(1 if event else 0)
        schemas.append(schema)
        sources.append(source)

    time_bins = torch.tensor(bins, dtype=torch.long)
    events = torch.tensor(evs, dtype=torch.long)
    n_events = int(events.sum().item()) if events.numel() else 0
    n_censored = int(events.numel() - n_events)

    if require_events and n_events < min_events:
        raise ValueError(
            f"Survival labels contain {n_events} event(s) across {events.numel()} subject(s) "
            f"(needed at least {min_events}). Fitting a hazard model on an all-censored cohort "
            "converges to a degenerate solution without erroring, so this is refused.\n"
            "Likely causes: the cohort records no mortality (ADNI, OASIS, ABIDE, OpenNeuro and "
            "1000_genomes record none), `censoring` never reached Tier 3, or labels were read "
            "from a payload key that no tensorizer writes. Pass require_events=False only when "
            "an all-censored cohort is genuinely expected."
        )

    return SurvivalLabels(
        time_bins=time_bins,
        events=events,
        horizon_days=tuple(float(h) for h in horizon_days),
        schemas=tuple(schemas),
        n_events=n_events,
        n_censored=n_censored,
        n_dropped=dropped,
        followup_source=tuple(sources),
    )
