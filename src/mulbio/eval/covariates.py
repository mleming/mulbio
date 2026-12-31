"""
One vocabulary for covariates that every cohort spells differently.

`static_covariates` is written per cohort by whoever wrote that ETL, so the same
quantity arrives under different keys and encodings:

    age     mimic_iv `anchor_age` (top-coded at 91) | eicu `age` (capped at 90)
            abide/openneuro `age_years` | openneuro also `age`
    sex     mimic_iv `gender` as "M"/"F" | abide `sex` as 1/2 or "M"/"F"
    site    abide `site_id` (true multi-site, ~17 sites) | openneuro `study_name`
    dx      abide `dx_group` / `asd_label`

`shared_concepts.yaml` describes part of this mapping but nothing implements it,
and it covers only adni and mimic_iv. Cross-cohort probes need all of them, so
this module normalizes to canonical names and reports what it could not find
rather than silently returning NaN.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

AGE_KEYS: tuple[str, ...] = (
    "age_years",
    "anchor_age",
    "age",
    "age_at_session",
    "AGE_BL",
)
SEX_KEYS: tuple[str, ...] = ("sex_male", "sex", "gender", "PTGENDER")
SITE_KEYS: tuple[str, ...] = (
    "site_id",
    "site",
    "study_name",
    "scanner",
    "manufacturer",
)
DX_KEYS: tuple[str, ...] = (
    "diagnosis",
    "dx_group",
    "dx",
    "DX",
    "cdr_global",
    "asd_label",
)

# Cohorts whose age field is administratively capped; values at or above the cap
# are not real ages and will flatten any brain-age regression that includes them.
AGE_CAPS: dict[str, float] = {"mimic_iv": 91.0, "eicu": 90.0, "hirid": 90.0}

_MALE_TOKENS = {"m", "male", "1", "1.0"}
_FEMALE_TOKENS = {"f", "female", "2", "2.0", "0", "0.0"}


@dataclass(frozen=True)
class CovariateTable:
    """Canonical covariates for a set of subjects, with explicit missingness."""

    age_years: torch.Tensor
    age_mask: torch.Tensor
    sex_male: torch.Tensor
    sex_mask: torch.Tensor
    site: list[str | None]
    diagnosis: list[str | None]
    cohort: list[str]

    def __len__(self) -> int:
        return int(self.age_years.numel())

    def coverage(self) -> dict[str, Any]:
        n = max(len(self), 1)
        return {
            "n_subjects": len(self),
            "age_years": round(float(self.age_mask.float().mean()), 4),
            "sex_male": round(float(self.sex_mask.float().mean()), 4),
            "site": round(sum(s is not None for s in self.site) / n, 4),
            "diagnosis": round(sum(d is not None for d in self.diagnosis) / n, 4),
            "n_sites": len({s for s in self.site if s is not None}),
            "cohorts": sorted(set(self.cohort)),
        }


def _first(cov: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in cov and cov[k] is not None:
            return cov[k]
    return None


def parse_age(cov: Mapping[str, Any], cohort: str = "") -> float | None:
    """Age in years, or None. Capped values are treated as missing, not as data."""
    raw = _first(cov, AGE_KEYS)
    if raw is None:
        return None
    if isinstance(raw, torch.Tensor):
        raw = raw.item() if raw.numel() == 1 else None
    try:
        age = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not (0.0 < age < 130.0):
        return None
    cap = AGE_CAPS.get(cohort)
    if cap is not None and age >= cap:
        # MIMIC top-codes to 91 and eICU to 90 for de-identification. Keeping those
        # as literal ages drags a brain-age or mortality-age fit toward the cap.
        return None
    return age


def parse_sex_male(cov: Mapping[str, Any]) -> float | None:
    """1.0 male, 0.0 female, None unknown. Handles M/F, male/female and 1/2 codings."""
    raw = _first(cov, SEX_KEYS)
    if raw is None:
        return None
    if isinstance(raw, torch.Tensor):
        raw = raw.item() if raw.numel() == 1 else None
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    token = str(raw).strip().lower()
    if token in _MALE_TOKENS:
        return 1.0
    if token in _FEMALE_TOKENS:
        return 0.0
    return None


def parse_site(cov: Mapping[str, Any], cohort: str = "") -> str | None:
    """Acquisition site, falling back to the cohort when it is the only grouping."""
    raw = _first(cov, SITE_KEYS)
    if raw is None:
        return None
    token = str(raw).strip()
    if not token or token.upper() in {"UNKNOWN", "NA", "N/A", "NONE"}:
        return None
    return f"{cohort}:{token}" if cohort else token


def parse_diagnosis(cov: Mapping[str, Any]) -> str | None:
    raw = _first(cov, DX_KEYS)
    if raw is None:
        return None
    if isinstance(raw, torch.Tensor):
        raw = raw.item() if raw.numel() == 1 else None
    token = str(raw).strip()
    if not token or token in {"-1", "-1.0", "unknown", "UNKNOWN"}:
        return None
    return token


def build_covariate_table(
    static_covariates: Sequence[Mapping[str, Any]],
    cohorts: Sequence[str] | None = None,
) -> CovariateTable:
    """Normalize per-subject `static_covariates` into canonical columns."""
    n = len(static_covariates)
    cohort_list = list(cohorts) if cohorts is not None else [""] * n
    if len(cohort_list) != n:
        raise ValueError(f"cohorts has length {len(cohort_list)}, expected {n}")

    ages = torch.zeros(n, dtype=torch.float32)
    age_mask = torch.zeros(n, dtype=torch.bool)
    sexes = torch.zeros(n, dtype=torch.float32)
    sex_mask = torch.zeros(n, dtype=torch.bool)
    sites: list[str | None] = []
    dxs: list[str | None] = []

    for i, (cov, coh) in enumerate(zip(static_covariates, cohort_list, strict=True)):
        cov = cov or {}
        a = parse_age(cov, coh)
        if a is not None:
            ages[i] = a
            age_mask[i] = True
        s = parse_sex_male(cov)
        if s is not None:
            sexes[i] = s
            sex_mask[i] = True
        sites.append(parse_site(cov, coh))
        dxs.append(parse_diagnosis(cov))

    return CovariateTable(
        age_years=ages,
        age_mask=age_mask,
        sex_male=sexes,
        sex_mask=sex_mask,
        site=sites,
        diagnosis=dxs,
        cohort=cohort_list,
    )
