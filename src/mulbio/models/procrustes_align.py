"""Stage 1.5 Generalized Orthogonal Procrustes Alignment for frozen Stage-1 JEPA trunks.

Aligns independently trained modality encoders (`im`, `gen`, `ehr_tab`, `ehr_txt`)
into a common rotational frame before Stage-2 multimodal fusion, using subjects
that share two or more modalities across cohorts.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MODALITIES: tuple[str, ...] = ("im", "gen", "ehr_tab", "ehr_txt")


@dataclass
class ProcrustesFitResult:
    """Fitted per-modality centering, RMS scaling, and orthogonal rotations."""

    rotations: dict[str, torch.Tensor]
    means: dict[str, torch.Tensor]
    scales: dict[str, torch.Tensor]
    anchor: str
    latent_dim: int
    pair_counts: dict[str, int] = field(default_factory=dict)
    pre_cosine: dict[str, float] = field(default_factory=dict)
    post_cosine: dict[str, float] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "anchor": self.anchor,
            "latent_dim": self.latent_dim,
            "rotations": {k: v.detach().cpu() for k, v in self.rotations.items()},
            "means": {k: v.detach().cpu() for k, v in self.means.items()},
            "scales": {k: v.detach().cpu() for k, v in self.scales.items()},
            "pair_counts": dict(self.pair_counts),
            "pre_cosine": dict(self.pre_cosine),
            "post_cosine": dict(self.post_cosine),
        }
        tmp = path.parent / f".tmp_{path.name}"
        torch.save(payload, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, map_location: str | torch.device = "cpu") -> ProcrustesFitResult:
        raw = torch.load(Path(path), map_location=map_location, weights_only=True)
        return cls(
            rotations=dict(raw["rotations"]),
            means=dict(raw["means"]),
            scales=dict(raw["scales"]),
            anchor=str(raw["anchor"]),
            latent_dim=int(raw["latent_dim"]),
            pair_counts=dict(raw.get("pair_counts", {})),
            pre_cosine=dict(raw.get("pre_cosine", {})),
            post_cosine=dict(raw.get("post_cosine", {})),
        )


def solve_orthogonal_procrustes(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    proper_rotation: bool = False,
) -> torch.Tensor:
    """Solve `min_{Q in O(d)} ||source @ Q.T - target||_F^2` via SVD.

    Args:
        source: `[N, D]` source modality embeddings (centered & scaled).
        target: `[N, D]` target/consensus embeddings (centered & scaled).
        proper_rotation: If True, enforce `det(Q) = +1` (SO(d)); otherwise O(d).

    Returns:
        `Q` of shape `[D, D]` such that `source @ Q.T` aligns to `target`.
    """
    if source.ndim != 2 or target.ndim != 2 or source.shape != target.shape:
        raise ValueError(f"Expected matching 2D tensors, got {source.shape} and {target.shape}")
    # Cross-covariance M = target^T @ source -> SVD(M) = U S V^T -> Q = U V^T
    m = target.double().T @ source.double()
    u, _, vh = torch.linalg.svd(m, full_matrices=True)
    if proper_rotation:
        d = torch.ones(u.shape[0], dtype=u.dtype, device=u.device)
        if torch.linalg.det(u @ vh) < 0:
            d[-1] = -1.0
        q = (u * d.unsqueeze(0)) @ vh
    else:
        q = u @ vh
    return q.to(dtype=source.dtype)


def _pairwise_cosines(
    embeddings: Mapping[str, Mapping[str, torch.Tensor]],
    rotations: Mapping[str, torch.Tensor],
) -> tuple[dict[str, int], dict[str, float]]:
    mods = sorted(rotations.keys())
    counts: dict[str, int] = {}
    cosines: dict[str, float] = {}
    for idx, m1 in enumerate(mods):
        for m2 in mods[idx + 1 :]:
            shared = sorted(set(embeddings.get(m1, ())) & set(embeddings.get(m2, ())))
            key = f"{m1}__{m2}"
            counts[key] = len(shared)
            if not shared:
                continue
            x1 = torch.stack([embeddings[m1][s] for s in shared]) @ rotations[m1].T
            x2 = torch.stack([embeddings[m2][s] for s in shared]) @ rotations[m2].T
            cosines[key] = float(F.cosine_similarity(x1, x2, dim=-1).mean().item())
    return counts, cosines


def fit_generalized_procrustes(
    modality_embeddings: Mapping[str, Mapping[str, torch.Tensor]],
    *,
    anchor: str | None = None,
    max_iters: int = 25,
    tol: float = 1e-6,
    proper_rotation: bool = False,
    eps: float = 1e-6,
) -> ProcrustesFitResult:
    """Fit per-modality orthogonal rotations across partially overlapping subjects.

    Args:
        modality_embeddings: `{modality: {subject_key: tensor[D]}}`. Unpaired
            subjects are used for estimating each modality's mean and RMS scale;
            subjects present in `>= 2` modalities drive the Procrustes rotations.
        anchor: Modality whose rotation is fixed to `I_d`. Defaults to the
            modality participating in the most multi-modal subjects.
        max_iters: Maximum Generalized Procrustes Analysis (GPA) iterations.
        tol: Early-stopping Frobenius norm tolerance on rotation updates.
        proper_rotation: Restrict to `SO(d)` (`det(Q) = +1`) if True.
        eps: Numerical floor for RMS scaling.
    """
    present_mods = [m for m, d in modality_embeddings.items() if len(d) > 0]
    if len(present_mods) < 2:
        raise ValueError(f"Need at least 2 modalities with embeddings, got {present_mods}")

    first_vec = next(iter(modality_embeddings[present_mods[0]].values()))
    latent_dim = int(first_vec.shape[-1])

    # 1. Center and RMS-scale each modality using all available subjects (paired + unpaired)
    means: dict[str, torch.Tensor] = {}
    scales: dict[str, torch.Tensor] = {}
    normed: dict[str, dict[str, torch.Tensor]] = {}
    for m in present_mods:
        keys = list(modality_embeddings[m].keys())
        mat = torch.stack([modality_embeddings[m][k].float().reshape(-1) for k in keys])
        mu = mat.mean(dim=0)
        centered = mat - mu
        rms = torch.sqrt((centered.pow(2).mean()) + eps)
        means[m] = mu
        scales[m] = rms
        scaled = centered / rms
        normed[m] = {k: scaled[i] for i, k in enumerate(keys)}

    # 2. Index subjects that share >= 2 modalities
    subj_to_mods: dict[str, list[str]] = {}
    for m in present_mods:
        for s in normed[m]:
            subj_to_mods.setdefault(s, []).append(m)
    paired_subjects = {s: ms for s, ms in subj_to_mods.items() if len(ms) >= 2}
    if not paired_subjects:
        raise ValueError("No subjects share >= 2 modalities; cannot fit Procrustes rotations.")

    # Choose anchor modality with highest paired coverage if not specified
    if anchor is None:
        mod_paired_counts = {
            m: sum(1 for ms in paired_subjects.values() if m in ms) for m in present_mods
        }
        anchor = max(present_mods, key=lambda m: mod_paired_counts[m])
    if anchor not in present_mods:
        raise ValueError(f"Anchor modality {anchor!r} not in {present_mods}")

    rotations: dict[str, torch.Tensor] = {
        m: torch.eye(latent_dim, dtype=torch.float32) for m in present_mods
    }
    pair_counts, pre_cosine = _pairwise_cosines(normed, rotations)

    # 3. Generalized Procrustes iterations
    for _ in range(max_iters):
        # Consensus target per paired subject (mean of currently rotated modalities)
        consensus: dict[str, torch.Tensor] = {}
        for s, ms in paired_subjects.items():
            rotated = [rotations[m] @ normed[m][s] for m in ms]
            consensus[s] = torch.stack(rotated, dim=0).mean(dim=0)

        max_delta = 0.0
        for m in present_mods:
            if m == anchor:
                continue
            subjs_m = [s for s, ms in paired_subjects.items() if m in ms]
            if not subjs_m:
                continue
            src = torch.stack([normed[m][s] for s in subjs_m], dim=0)
            # Exclude modality m's own contribution from its target to avoid self-pull
            tgt_list = []
            for s in subjs_m:
                others = [rotations[om] @ normed[om][s] for om in paired_subjects[s] if om != m]
                tgt_list.append(torch.stack(others, dim=0).mean(dim=0))
            tgt = torch.stack(tgt_list, dim=0)

            q_new = solve_orthogonal_procrustes(src, tgt, proper_rotation=proper_rotation)
            delta = float(torch.linalg.norm(q_new - rotations[m]).item())
            max_delta = max(max_delta, delta)
            rotations[m] = q_new

        if max_delta < tol:
            break

    _, post_cosine = _pairwise_cosines(normed, rotations)
    return ProcrustesFitResult(
        rotations=rotations,
        means=means,
        scales=scales,
        anchor=anchor,
        latent_dim=latent_dim,
        pair_counts=pair_counts,
        pre_cosine=pre_cosine,
        post_cosine=post_cosine,
    )


class ProcrustesPreAlign(nn.Module):
    """Frozen Stage-1.5 pre-alignment layer placed right before Stage-2 fusion.

    Applies `z'_m = Q_m @ ((z_m - mu_m) / s_m)` for each calibrated modality.
    Modalities without a fitted rotation pass through unchanged.
    """

    def __init__(self, fit: ProcrustesFitResult) -> None:
        super().__init__()
        self.anchor = fit.anchor
        self.latent_dim = fit.latent_dim
        self.modalities = tuple(sorted(fit.rotations.keys()))
        for m in self.modalities:
            self.register_buffer(f"rot_{m}", fit.rotations[m].float().clone())
            self.register_buffer(f"mean_{m}", fit.means[m].float().clone())
            self.register_buffer(f"scale_{m}", fit.scales[m].float().clone())

    @classmethod
    def from_checkpoint(cls, path: Path, map_location: str | torch.device = "cpu") -> ProcrustesPreAlign:
        path = Path(path)
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            sd = load_file(str(path), device=str(map_location))
            return cls.from_state_dict(sd)
        raw = torch.load(path, map_location=map_location, weights_only=True)
        if isinstance(raw, dict) and "rotations" in raw:
            return cls(ProcrustesFitResult.load(path, map_location=map_location))
        if isinstance(raw, dict) and isinstance(raw.get("procrustes_align"), dict):
            return cls.from_state_dict(
                raw["procrustes_align"], anchor=raw.get("procrustes_anchor")
            )
        if isinstance(raw, dict):
            return cls.from_state_dict(raw)
        raise ValueError(f"Unrecognized Procrustes checkpoint format in {path}")

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        *,
        anchor: str | None = None,
    ) -> ProcrustesPreAlign:
        """Reconstruct `ProcrustesPreAlign` directly from a saved `state_dict`."""
        rotations: dict[str, torch.Tensor] = {}
        means: dict[str, torch.Tensor] = {}
        scales: dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            if k.startswith("rot_"):
                rotations[k[4:]] = v.detach().float()
            elif k.startswith("mean_"):
                means[k[5:]] = v.detach().float()
            elif k.startswith("scale_"):
                scales[k[6:]] = v.detach().float()
        if not rotations:
            raise ValueError("Procrustes state_dict contains no 'rot_<modality>' buffers.")
        first_mod = next(iter(rotations))
        latent_dim = int(rotations[first_mod].shape[0])
        for m in rotations:
            means.setdefault(m, torch.zeros(latent_dim, dtype=torch.float32))
            scales.setdefault(m, torch.ones((), dtype=torch.float32))
        fit = ProcrustesFitResult(
            rotations=rotations,
            means=means,
            scales=scales,
            anchor=str(anchor or first_mod),
            latent_dim=latent_dim,
        )
        return cls(fit)

    def as_modality_layer(self, modality: str) -> nn.Module:
        """Return a frozen single-modality layer suitable for `nn.Sequential` wrapping."""
        if modality not in self.modalities:
            return nn.Identity()
        return _ModalityProcrustesLayer(
            rot=getattr(self, f"rot_{modality}"),
            mean=getattr(self, f"mean_{modality}"),
            scale=getattr(self, f"scale_{modality}"),
        )

    def align_one(self, modality: str, z: torch.Tensor) -> torch.Tensor:
        if modality not in self.modalities:
            return z
        mu: torch.Tensor = getattr(self, f"mean_{modality}")
        scale: torch.Tensor = getattr(self, f"scale_{modality}")
        rot: torch.Tensor = getattr(self, f"rot_{modality}")
        return F.linear((z - mu) / scale, rot)

    def forward(self, latents: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {m: self.align_one(m, z) for m, z in latents.items()}



class _ModalityProcrustesLayer(nn.Module):
    """Frozen single-modality Procrustes centering, scaling, and rotation."""

    # Declared so the registered buffers read back as tensors: `nn.Module.__getattr__`
    # is typed `Tensor | Module`, which makes `z - self.mean` an error otherwise.
    rot: torch.Tensor
    mean: torch.Tensor
    scale: torch.Tensor

    def __init__(self, rot: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("rot", rot.detach().float().clone())
        self.register_buffer("mean", mean.detach().float().clone())
        self.register_buffer("scale", scale.detach().float().clone())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.linear((z - self.mean) / self.scale, self.rot)

def scan_tier3_multimodal_subjects(
    tier3_roots: Iterable[Path],
    modalities: tuple[str, ...] = MODALITIES,
) -> dict[str, dict[str, Path]]:
    """Scan Tier-3 cohort directories and map `(cohort/subject_id) -> {modality: path}`.

    Supports standard MulBio Tier-3 layouts where each cohort directory contains
    per-modality subdirectories (`im/`, `gen/`, `ehr_tab/`, `ehr_txt/`) with
    subject `.pt` files (or nested body-part directories under `im/`).
    """
    index: dict[str, dict[str, Path]] = {}
    for root in tier3_roots:
        root = Path(root)
        if not root.is_dir():
            continue
        cohort = root.name
        for m in modalities:
            mod_dir = root / m
            if not mod_dir.is_dir():
                continue
            for pt_file in sorted(mod_dir.rglob("*.pt")):
                if pt_file.name.startswith(".") or pt_file.name.endswith("_manifest.pt"):
                    continue
                subj_key = f"{cohort}/{pt_file.stem}"
                index.setdefault(subj_key, {}).setdefault(m, pt_file)
    return index
