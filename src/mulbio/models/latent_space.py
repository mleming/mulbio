"""Common Patient Latent Space aligning separate modality JEPAs + Mahalanobis reality check."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from mulbio.dims import DEFAULT_LATENT_DIM


@dataclass
class MahalanobisCheckResult:
    """Diagnostic output from the latent-space Mahalanobis out-of-distribution check.

    Attributes:
        distance: Per-patient Mahalanobis distance `D_M(z)` of shape `(batch,)`.
        is_in_distribution: Boolean flag `(batch,)` indicating `distance <= threshold`.
        threshold: Configured maximum trusted distance threshold.
    """

    distance: torch.Tensor
    is_in_distribution: torch.Tensor
    threshold: float


class _ModalityAdapter(nn.Module):
    """Two-layer projection adapter mapping a unimodal JEPA vector onto shared manifold `Z`."""

    def __init__(self, in_dim: int, shared_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.GELU(),
            nn.Linear(shared_dim, shared_dim),
        )

    def forward(self, z_mod: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(z_mod), p=2, dim=-1)


class SharedLatentSpace(nn.Module):
    """Projects Genomic, Imaging, and EHR JEPA representations onto a common latent space `Z`.

    Supports任意 subset of available patient modalities (graceful missing-modality fusion),
    forwards latent world-model trajectory rollouts, and verifies coherence via a
    Mahalanobis reality check against the training manifold distribution.

    Args:
        genomic_dim: Output dimension of `GenomicJEPA`.
        imaging_dim: Output dimension of `ImagingJEPA`.
        ehr_dim: Output dimension of `EHRJEPA`.
        shared_dim: Dimension of the common patient latent manifold `Z`.
    """

    manifold_mean: torch.Tensor
    manifold_precision: torch.Tensor

    def __init__(
        self,
        genomic_dim: int = DEFAULT_LATENT_DIM,
        imaging_dim: int = DEFAULT_LATENT_DIM,
        ehr_dim: int = DEFAULT_LATENT_DIM,
        shared_dim: int = DEFAULT_LATENT_DIM,
    ) -> None:
        super().__init__()
        self.shared_dim = shared_dim
        self.genomic_proj = _ModalityAdapter(genomic_dim, shared_dim)
        self.imaging_proj = _ModalityAdapter(imaging_dim, shared_dim)
        self.ehr_proj = _ModalityAdapter(ehr_dim, shared_dim)

        # Learned uncertainty/confidence log-weights per modality
        self.modality_gates = nn.Parameter(torch.zeros(3))

        # Latent world-model rollout operator z_{t + delta} = Normalize(z_t + f(z_t, delta_t))
        self.world_dynamics = nn.Sequential(
            nn.Linear(shared_dim + 1, shared_dim),
            nn.GELU(),
            nn.Linear(shared_dim, shared_dim),
        )

        # Running manifold statistics for Mahalanobis reality check
        self.register_buffer("manifold_mean", torch.zeros(shared_dim))
        self.register_buffer("manifold_precision", torch.eye(shared_dim))

    def project_modalities(
        self,
        z_genomic: torch.Tensor | None = None,
        z_imaging: torch.Tensor | None = None,
        z_ehr: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Project whichever modality embeddings are present into the common coordinate space `Z`.

        Args:
            z_genomic: Optional `(batch, genomic_dim)` embedding from `GenomicJEPA`.
            z_imaging: Optional `(batch, imaging_dim)` embedding from `ImagingJEPA`.
            z_ehr: Optional `(batch, ehr_dim)` embedding from `EHRJEPA`.

        Returns:
            Dictionary mapping present modality names (`"genomics"`, `"imaging"`, `"ehr"`)
            to L2-normalized vectors in `R^{shared_dim}`.

        Raises:
            ValueError: If all three modality inputs are `None`.
        """
        projected: dict[str, torch.Tensor] = {}
        if z_genomic is not None:
            projected["genomics"] = self.genomic_proj(z_genomic)
        if z_imaging is not None:
            projected["imaging"] = self.imaging_proj(z_imaging)
        if z_ehr is not None:
            projected["ehr"] = self.ehr_proj(z_ehr)

        if not projected:
            raise ValueError(
                "At least one modality embedding (genomics, imaging, or ehr) must be provided."
            )
        return projected

    def fuse(
        self,
        z_genomic: torch.Tensor | None = None,
        z_imaging: torch.Tensor | None = None,
        z_ehr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse available modality projections into a single patient latent state `z` in `Z`.

        Args:
            z_genomic: Optional genomic JEPA output `(batch, genomic_dim)`.
            z_imaging: Optional imaging JEPA output `(batch, imaging_dim)`.
            z_ehr: Optional EHR JEPA output `(batch, ehr_dim)`.

        Returns:
            Unified patient latent representation `(batch, shared_dim)` on the unit hypersphere.
        """
        projected = self.project_modalities(
            z_genomic=z_genomic, z_imaging=z_imaging, z_ehr=z_ehr
        )
        key_to_gate_idx = {"genomics": 0, "imaging": 1, "ehr": 2}

        tensors = []
        logits = []
        for key, vec in projected.items():
            tensors.append(vec)
            logits.append(self.modality_gates[key_to_gate_idx[key]])

        stacked = torch.stack(tensors, dim=1)  # (B, M, D)
        weights = torch.softmax(torch.stack(logits), dim=0).view(1, -1, 1)
        fused = (stacked * weights).sum(dim=1)
        return F.normalize(fused, p=2, dim=-1)

    def rollout_trajectory(
        self, z: torch.Tensor, horizon_months: float = 12.0
    ) -> torch.Tensor:
        """Roll patient latent state `z` forward in time using the latent world-model transition.

        Args:
            z: Current patient latent embedding `(batch, shared_dim)`.
            horizon_months: Forward prediction horizon in months.

        Returns:
            Predicted future patient latent state `(batch, shared_dim)`.
        """
        dt = torch.full(
            (z.shape[0], 1),
            fill_value=horizon_months / 12.0,
            device=z.device,
            dtype=z.dtype,
        )
        delta_z = self.world_dynamics(torch.cat([z, dt], dim=-1))
        return F.normalize(z + delta_z, p=2, dim=-1)

    def fit_manifold_distribution(
        self, latent_bank: torch.Tensor, ridge: float = 1e-3
    ) -> None:
        """Estimate empirical mean and regularized inverse covariance for Mahalanobis checks.

        Args:
            latent_bank: Reference training embeddings `(num_samples, shared_dim)`.
            ridge: Tikhonov diagonal regularization ensuring positive-definite precision.
        """
        if latent_bank.shape[0] < 2:
            raise ValueError(
                "Need at least 2 reference samples to fit manifold covariance."
            )
        with torch.no_grad():
            mean = latent_bank.mean(dim=0)
            centered = latent_bank - mean.unsqueeze(0)
            cov = (centered.T @ centered) / float(latent_bank.shape[0] - 1)
            cov = cov + ridge * torch.eye(
                self.shared_dim, device=latent_bank.device, dtype=latent_bank.dtype
            )
            precision = torch.linalg.inv(cov)
            self.manifold_mean.copy_(mean)
            self.manifold_precision.copy_(precision)

    def mahalanobis_check(
        self, z: torch.Tensor, threshold: float = 20.0
    ) -> MahalanobisCheckResult:
        """Evaluate Mahalanobis distance `sqrt((z - mu)^T Sigma^{-1} (z - mu))` for reality checking.

        Flags rolled-out trajectories or out-of-distribution inputs that drift outside the
        trusted clinical latent manifold.

        Args:
            z: Patient latent vectors `(batch, shared_dim)`.
            threshold: Maximum in-distribution Mahalanobis distance threshold.

        Returns:
            `MahalanobisCheckResult` containing distances and boolean validity flags.
        """
        diff = z - self.manifold_mean.unsqueeze(0)
        left = diff @ self.manifold_precision
        dist_sq = (left * diff).sum(dim=-1).clamp(min=0.0)
        dist = torch.sqrt(dist_sq)
        return MahalanobisCheckResult(
            distance=dist,
            is_in_distribution=(dist <= threshold),
            threshold=threshold,
        )

    def alignment_loss(
        self, z_a: torch.Tensor, z_b: torch.Tensor, temperature: float = 0.07
    ) -> torch.Tensor:
        """Symmetric contrastive InfoNCE alignment loss for paired cross-modal bridge cohorts.

        Args:
            z_a: Normalized projections from modality A `(batch, shared_dim)`.
            z_b: Normalized projections from modality B `(batch, shared_dim)`.
            temperature: Softmax temperature hyperparameter.

        Returns:
            Scalar symmetric cross-modal alignment loss.
        """
        logits = (z_a @ z_b.T) / temperature
        labels = torch.arange(z_a.shape[0], device=z_a.device)
        return 0.5 * (
            F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
        )
