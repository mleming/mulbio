"""Canonical cross-cohort concept vocabulary for structured tabular EHR (`ehr_tab`).

Maps overlapping clinical concepts across MIMIC-IV, eICU, HiRID, CPTAC, and ADNI
onto shared global token IDs (`1..511`), while hashing cohort-specific features
deterministically into `[512, vocab_size - 1]` so unrelated columns from different
cohorts never collide when pooled in `EHRJEPA`.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence

import torch

#: Reserve 0 for padding, 1..511 for canonical cross-cohort concepts, 512..vocab_size-1 for cohort-specific hashes.
CANONICAL_ID_LIMIT = 512
DEFAULT_EHR_TAB_VOCAB_SIZE = 4096

CANONICAL_EHR_CONCEPTS: tuple[str, ...] = (
    # Demographics & anthropometrics (1..15)
    "age_years",
    "sex_male",
    "gender_female",
    "gender_male",
    "gender_other_unknown",
    "admission_height_cm",
    "admission_weight_kg",
    "bmi_kg_m2",
    "pack_years_smoked",
    # Vitals (10..25)
    "vital_heartrate",
    "vital_respiration",
    "vital_sao2",
    "vital_temperature_c",
    "vital_sbp_invasive",
    "vital_dbp_invasive",
    "vital_map_invasive",
    "vital_sbp_noninvasive",
    "vital_dbp_noninvasive",
    "vital_map_noninvasive",
    "vital_cvp",
    "vital_etco2",
    # Core labs & blood gases (shared across MIMIC-IV, eICU, HiRID)
    "lab_glucose",
    "lab_sodium",
    "lab_potassium",
    "lab_chloride",
    "lab_bicarbonate",
    "lab_bun",
    "lab_creatinine",
    "lab_calcium",
    "lab_ionized_calcium",
    "lab_magnesium",
    "lab_phosphate",
    "lab_lactate",
    "lab_ph",
    "lab_pao2",
    "lab_paco2",
    "lab_fio2",
    "lab_base_excess",
    "lab_wbc",
    "lab_rbc",
    "lab_hemoglobin",
    "lab_hematocrit",
    "lab_platelets",
    "lab_mch",
    "lab_mchc",
    "lab_mcv",
    "lab_rdw",
    "lab_bilirubin_total",
    "lab_ast",
    "lab_alt",
    "lab_alk_phos",
    "lab_albumin",
    "lab_inr",
    "lab_pt",
    "lab_ptt",
    "lab_fibrinogen",
    "lab_lipase",
    "lab_crp",
    "lab_troponin_i",
    "lab_troponin_ng_l",
    # Broad diagnosis domains (eICU)
    "dx_cardiovascular",
    "dx_pulmonary",
    "dx_renal",
    "dx_neurologic",
    "dx_gastrointestinal",
    "dx_infectious",
    "dx_endocrine",
    "dx_hematology_oncology",
    # Oncology / CPTAC clinical indicators
    "ajcc_stage_num",
    "tumor_grade_num",
    "residual_tumor_num",
    "treatment_radiation",
    "treatment_pharmaceutical",
    "ecog_performance_status",
    "karnofsky_performance_status",
    "progression_or_recurrence",
    "disease_response_complete",
)

CONCEPT_TO_TOKEN_ID: dict[str, int] = {
    name: idx + 1 for idx, name in enumerate(CANONICAL_EHR_CONCEPTS)
}

#: Direct MIMIC-IV `feature_key` (`lab:<itemid>` / `icu:<itemid>`) -> canonical concept name.
MIMIC_KEY_TO_CONCEPT: dict[str, str] = {
    # MIMIC-IV Chemistry & Blood Gas labs
    "lab:50912": "lab_creatinine",
    "lab:50931": "lab_glucose",
    "lab:50809": "lab_glucose",
    "lab:50983": "lab_sodium",
    "lab:50824": "lab_sodium",
    "lab:50971": "lab_potassium",
    "lab:50822": "lab_potassium",
    "lab:50902": "lab_chloride",
    "lab:50806": "lab_chloride",
    "lab:50882": "lab_bicarbonate",
    "lab:50803": "lab_bicarbonate",
    "lab:51006": "lab_bun",
    "lab:50893": "lab_calcium",
    "lab:50808": "lab_ionized_calcium",
    "lab:50960": "lab_magnesium",
    "lab:50970": "lab_phosphate",
    "lab:50813": "lab_lactate",
    "lab:50820": "lab_ph",
    "lab:50821": "lab_pao2",
    "lab:50818": "lab_paco2",
    "lab:50802": "lab_base_excess",
    "lab:51301": "lab_wbc",
    "lab:51279": "lab_rbc",
    "lab:51222": "lab_hemoglobin",
    "lab:50811": "lab_hemoglobin",
    "lab:51221": "lab_hematocrit",
    "lab:50810": "lab_hematocrit",
    "lab:51265": "lab_platelets",
    "lab:51248": "lab_mch",
    "lab:51249": "lab_mchc",
    "lab:51250": "lab_mcv",
    "lab:51277": "lab_rdw",
    "lab:50885": "lab_bilirubin_total",
    "lab:50878": "lab_ast",
    "lab:50861": "lab_alt",
    "lab:50863": "lab_alk_phos",
    "lab:50862": "lab_albumin",
    "lab:51237": "lab_inr",
    "lab:51274": "lab_pt",
    "lab:51275": "lab_ptt",
    "lab:51214": "lab_fibrinogen",
    "lab:50956": "lab_lipase",
    "lab:50889": "lab_crp",
    "lab:51002": "lab_troponin_i",
    "lab:51003": "lab_troponin_ng_l",
    "lab:50817": "vital_sao2",
    # MIMIC-IV ICU chartevents vitals
    "icu:220045": "vital_heartrate",
    "icu:220210": "vital_respiration",
    "icu:220277": "vital_sao2",
    "icu:223762": "vital_temperature_c",
    "icu:220050": "vital_sbp_invasive",
    "icu:220051": "vital_dbp_invasive",
    "icu:220052": "vital_map_invasive",
    "icu:220179": "vital_sbp_noninvasive",
    "icu:220180": "vital_dbp_noninvasive",
    "icu:220181": "vital_map_noninvasive",
    "icu:220074": "vital_cvp",
    "icu:228640": "vital_etco2",
    "icu:223835": "lab_fio2",
}

#: Normalized human-readable label aliases -> canonical concept name.
_LABEL_ALIASES: dict[str, str] = {
    "creatinine": "lab_creatinine",
    "glucose": "lab_glucose",
    "sodium": "lab_sodium",
    "sodium whole blood": "lab_sodium",
    "potassium": "lab_potassium",
    "potassium whole blood": "lab_potassium",
    "chloride": "lab_chloride",
    "chloride whole blood": "lab_chloride",
    "bicarbonate": "lab_bicarbonate",
    "calculated bicarbonate whole blood": "lab_bicarbonate",
    "urea nitrogen": "lab_bun",
    "bun": "lab_bun",
    "calcium total": "lab_calcium",
    "free calcium": "lab_ionized_calcium",
    "ionized calcium": "lab_ionized_calcium",
    "magnesium": "lab_magnesium",
    "phosphate": "lab_phosphate",
    "lactate": "lab_lactate",
    "ph": "lab_ph",
    "po2": "lab_pao2",
    "pco2": "lab_paco2",
    "base excess": "lab_base_excess",
    "white blood cells": "lab_wbc",
    "red blood cells": "lab_rbc",
    "hemoglobin": "lab_hemoglobin",
    "hematocrit": "lab_hematocrit",
    "hematocrit calculated": "lab_hematocrit",
    "platelet count": "lab_platelets",
    "mch": "lab_mch",
    "mchc": "lab_mchc",
    "mcv": "lab_mcv",
    "rdw": "lab_rdw",
    "bilirubin total": "lab_bilirubin_total",
    "asparate aminotransferase ast": "lab_ast",
    "aspartate aminotransferase ast": "lab_ast",
    "alanine aminotransferase alt": "lab_alt",
    "alkaline phosphatase": "lab_alk_phos",
    "albumin": "lab_albumin",
    "inr pt": "lab_inr",
    "pt": "lab_pt",
    "ptt": "lab_ptt",
    "fibrinogen functional": "lab_fibrinogen",
    "lipase": "lab_lipase",
    "c reactive protein": "lab_crp",
    "heart rate": "vital_heartrate",
    "respiratory rate": "vital_respiration",
    "o2 saturation pulseoxymetry": "vital_sao2",
    "oxygen saturation": "vital_sao2",
}


def _norm_label(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.strip().lower()).strip()


def resolve_ehr_concept_name(
    feature_key: str,
    *,
    label: str | None = None,
) -> str | None:
    """Map a cohort feature key (or human-readable label) to a canonical concept name, if shared."""
    k = feature_key.strip()
    if k in CONCEPT_TO_TOKEN_ID:
        return k
    low_k = k.lower()
    if low_k in CONCEPT_TO_TOKEN_ID:
        return low_k
    if low_k in MIMIC_KEY_TO_CONCEPT:
        return MIMIC_KEY_TO_CONCEPT[low_k]
    if label:
        hit = _LABEL_ALIASES.get(_norm_label(label))
        if hit is not None:
            return hit
    return _LABEL_ALIASES.get(_norm_label(k))


def resolve_ehr_feature_token_id(
    feature_key: str,
    *,
    dataset: str = "",
    label: str | None = None,
    vocab_size: int = DEFAULT_EHR_TAB_VOCAB_SIZE,
) -> int:
    """Return a deterministic global `EHRJEPA` token ID in `[1, vocab_size - 1]`."""
    canonical = resolve_ehr_concept_name(feature_key, label=label)
    if canonical is not None and canonical in CONCEPT_TO_TOKEN_ID:
        tid = CONCEPT_TO_TOKEN_ID[canonical]
        return min(tid, max(1, vocab_size - 1))

    # Hash cohort-specific features into [CANONICAL_ID_LIMIT, vocab_size - 1].
    # A vocabulary at or below the canonical limit leaves no room for that range:
    # `vocab_size - CANONICAL_ID_LIMIT` goes non-positive, the span clamps to 1,
    # and every cohort-specific feature collapses onto a single id outside the
    # vocabulary. Such a configuration has no canonical/hashed split to preserve,
    # so hash across the whole vocabulary instead of off the end of it.
    lo = CANONICAL_ID_LIMIT if vocab_size > CANONICAL_ID_LIMIT else 1
    span = max(1, vocab_size - lo)
    ds_prefix = f"{dataset.strip().lower()}:" if dataset.strip() else ""
    key_str = feature_key.strip()
    namespaced = key_str if (":" in key_str or not ds_prefix) else f"{ds_prefix}{key_str}"
    digest = hashlib.blake2b(namespaced.encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest, "little") % span
    return lo + bucket


def resolve_ehr_feature_token_ids(
    feature_names: Sequence[str],
    *,
    dataset: str = "",
    labels: Mapping[str, str] | None = None,
    vocab_size: int = DEFAULT_EHR_TAB_VOCAB_SIZE,
) -> torch.Tensor:
    """Resolve a sequence of cohort feature names into a 1D `torch.long` tensor of global token IDs."""
    lbl_map = labels or {}
    ids = [
        resolve_ehr_feature_token_id(
            str(fn),
            dataset=dataset,
            label=lbl_map.get(str(fn)),
            vocab_size=vocab_size,
        )
        for fn in feature_names
    ]
    return torch.tensor(ids, dtype=torch.long)
