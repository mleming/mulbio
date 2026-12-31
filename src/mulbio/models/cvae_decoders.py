"""
src/mulbio/models/cvae_decoders.py

Post-hoc Stage-2 Conditional Variational Autoencoders (CVAEs) conditioned on
FROZEN MulBio JEPA latents (`z_jepa`).

Contract:
  - `z_jepa` is always detached (`z_jepa = z_jepa.detach()`) so reconstruction
    gradients never corrupt the predictive JEPA representation space.
  - Variational nuisance latent `u ~ N(0, I)` captures modality-specific style,
    scanner contrast, phrasing, or unlinked within-block allele variance.
  - Fixing `u` across `sample(z_t0, u=u)` and `sample(z_pred_future, u=u)`
    isolates predicted disease progression in pixel/feature space.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CVAEOutput:
    loss: torch.Tensor
    recon_loss: torch.Tensor
    kl_loss: torch.Tensor
    reconstruction: torch.Tensor | dict[str, torch.Tensor]
    mu: torch.Tensor
    logvar: torch.Tensor


class BaseLatentCVAE(nn.Module, ABC):
    """Abstract base class for frozen-JEPA-conditioned modality decoders."""

    def __init__(
        self, jepa_dim: int = 256, nuisance_dim: int = 32, beta_kl: float = 0.05
    ) -> None:
        super().__init__()
        self.jepa_dim = jepa_dim
        self.nuisance_dim = nuisance_dim
        self.beta_kl = beta_kl

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar.clamp(-10.0, 4.0))
        return mu + std * torch.randn_like(std)

    @staticmethod
    def kl_standard_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        clamped_lv = logvar.clamp(-10.0, 4.0)
        kl = -0.5 * torch.sum(1.0 + clamped_lv - mu.pow(2) - clamped_lv.exp(), dim=-1)
        return kl.mean()

    def sample_nuisance(
        self,
        batch_size: int,
        device: torch.device,
        u: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        if u is not None:
            return u.to(device)
        return torch.randn((batch_size, self.nuisance_dim), device=device) * temperature

    @abstractmethod
    def forward_elbo(
        self, x: torch.Tensor | dict[str, torch.Tensor], z_jepa: torch.Tensor
    ) -> CVAEOutput:
        """Compute reconstruction + beta * KL loss with `z_jepa.detach()`."""

    @abstractmethod
    @torch.no_grad()
    def sample(
        self,
        z_jepa: torch.Tensor,
        u: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Synthesize modality data conditioned on `z_jepa` and optional fixed noise `u`."""


# ---------------------------------------------------------------------------
# 1. Tabular EHR CVAE (`ehr_tab`: continuous values + observation mask)
# ---------------------------------------------------------------------------
class TabularLatentCVAE(BaseLatentCVAE):
    """
    Synthesizes `[B, F]` z-scored lab/vital panels alongside `[B, F]` binary
    presence probabilities so synthetic EHR tables match real missingness patterns.
    """

    def __init__(
        self,
        num_features: int = 128,
        jepa_dim: int = 256,
        nuisance_dim: int = 32,
        hidden_dim: int = 256,
        beta_kl: float = 0.05,
    ) -> None:
        super().__init__(jepa_dim=jepa_dim, nuisance_dim=nuisance_dim, beta_kl=beta_kl)
        self.num_features = num_features

        # Posterior q(u | values, obs_mask, z_jepa)
        self.posterior = nn.Sequential(
            nn.Linear(num_features * 2 + jepa_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, nuisance_dim)
        self.fc_logvar = nn.Linear(hidden_dim, nuisance_dim)

        # Decoder p(values, obs_mask | z_jepa, u)
        self.decoder = nn.Sequential(
            nn.Linear(jepa_dim + nuisance_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.val_head = nn.Linear(hidden_dim, num_features)
        self.mask_logit_head = nn.Linear(hidden_dim, num_features)

    def _unpack_input(
        self, x: torch.Tensor | dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(x, dict):
            vals = x["values"].float()
            mask = x.get("obs_mask", torch.ones_like(vals)).float()
            # Collapse temporal event axis `[B, T, F]` -> `[B, F]` if needed
            if vals.ndim == 3:
                vals = vals.mean(dim=1)
                mask = (mask.sum(dim=1) > 0).float()
            return vals, mask
        vals = x.float()
        if vals.ndim == 3:
            vals = vals.mean(dim=1)
        return vals, torch.ones_like(vals)

    def forward_elbo(
        self, x: torch.Tensor | dict[str, torch.Tensor], z_jepa: torch.Tensor
    ) -> CVAEOutput:
        z_cond = z_jepa.detach()
        vals, obs_mask = self._unpack_input(x)
        masked_vals = vals * obs_mask

        h_q = self.posterior(torch.cat([masked_vals, obs_mask, z_cond], dim=-1))
        mu, logvar = self.fc_mu(h_q), self.fc_logvar(h_q)
        u = self.reparameterize(mu, logvar)

        h_d = self.decoder(torch.cat([z_cond, u], dim=-1))
        pred_vals = self.val_head(h_d)
        pred_mask_logits = self.mask_logit_head(h_d)

        # Evaluate value MSE strictly on observed slots + BCE on missingness pattern
        denom = obs_mask.sum().clamp(min=1.0)
        val_mse = ((pred_vals - masked_vals).pow(2) * obs_mask).sum() / denom
        mask_bce = F.binary_cross_entropy_with_logits(pred_mask_logits, obs_mask)
        recon_loss = val_mse + 0.25 * mask_bce
        kl_loss = self.kl_standard_normal(mu, logvar)
        total = recon_loss + self.beta_kl * kl_loss

        return CVAEOutput(
            loss=total,
            recon_loss=recon_loss,
            kl_loss=kl_loss,
            reconstruction={
                "values": pred_vals,
                "obs_prob": torch.sigmoid(pred_mask_logits),
            },
            mu=mu,
            logvar=logvar,
        )

    @torch.no_grad()
    def sample(
        self,
        z_jepa: torch.Tensor,
        u: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        z_cond = z_jepa.detach()
        u_vec = self.sample_nuisance(
            z_cond.shape[0], z_cond.device, u=u, temperature=temperature
        )
        h_d = self.decoder(torch.cat([z_cond, u_vec], dim=-1))
        vals = self.val_head(h_d)
        probs = torch.sigmoid(self.mask_logit_head(h_d))
        return {"values": vals, "obs_prob": probs, "obs_mask": (probs >= 0.5).float()}


# ---------------------------------------------------------------------------
# 2. Medical Imaging CVAE (`im`: 2D CXR `[B, 1, 64, 64]` or 3D MRI `[B, 1, 64, 64, 64]`)
# ---------------------------------------------------------------------------
class ImagingLatentCVAE(BaseLatentCVAE):
    """
    Lightweight 2D / 3D convolutional CVAE for quick synthetic anatomy previews
    and fixed-seed longitudinal subtraction maps `|D(z_t+dt, u) - D(z_t, u)|`.
    (Automatically downsamples/upsamples target volumes to `base_grid` = 64 for bounded VRAM.)
    """

    def __init__(
        self,
        spatial_dims: Literal[2, 3] = 3,
        in_channels: int = 1,
        base_grid: int = 128,
        jepa_dim: int = 256,
        nuisance_dim: int = 32,
        base_ch: int = 32,
        beta_kl: float = 0.02,
    ) -> None:
        super().__init__(jepa_dim=jepa_dim, nuisance_dim=nuisance_dim, beta_kl=beta_kl)
        self.spatial_dims = spatial_dims
        self.in_channels = in_channels
        self.base_grid = base_grid
        self.bottleneck_grid = base_grid // 16  # 8 for base_grid=128
        self._warned_resize = False

        Conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        ConvT = nn.ConvTranspose3d if spatial_dims == 3 else nn.ConvTranspose2d
        Norm = nn.GroupNorm

        self.enc_conv = nn.Sequential(
            Conv(in_channels, base_ch, kernel_size=4, stride=2, padding=1),
            Norm(4, base_ch),
            nn.GELU(),
            Conv(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1),
            Norm(8, base_ch * 2),
            nn.GELU(),
            Conv(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1),
            Norm(8, base_ch * 4),
            nn.GELU(),
            Conv(base_ch * 4, base_ch * 4, kernel_size=4, stride=2, padding=1),
            Norm(8, base_ch * 4),
            nn.GELU(),
        )
        spatial_cells = self.bottleneck_grid**spatial_dims
        flat_dim = (base_ch * 4) * spatial_cells
        self.enc_proj = nn.Linear(flat_dim + jepa_dim, 256)
        self.fc_mu = nn.Linear(256, nuisance_dim)
        self.fc_logvar = nn.Linear(256, nuisance_dim)

        self.dec_fc = nn.Linear(jepa_dim + nuisance_dim, flat_dim)
        self.dec_ch = base_ch * 4
        self.dec_conv = nn.Sequential(
            ConvT(base_ch * 4, base_ch * 4, kernel_size=4, stride=2, padding=1),
            Norm(8, base_ch * 4),
            nn.GELU(),
            ConvT(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1),
            Norm(8, base_ch * 2),
            nn.GELU(),
            ConvT(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1),
            Norm(4, base_ch),
            nn.GELU(),
            ConvT(base_ch, in_channels, kernel_size=4, stride=2, padding=1),
        )

    def _resize_to_grid(self, vol: torch.Tensor) -> torch.Tensor:
        """Resample a volume onto `base_grid`, reporting once when that discards detail.

        Downsampling here is irreversible and was previously silent, which is the worst
        property for a step that decides what the model can represent at all. Structure
        finer than twice the new voxel size is not attenuated but unrepresentable, so a
        run could report a clean reconstruction loss while being physically incapable of
        resolving the thing it was built to measure. Measured on a 192 mm field of view,
        resampling 128^3 down and back:

            feature size    detail amplitude kept
                24 mm                 84%
                12 mm                 52%
                 6 mm                  7%   <- sulcal folding
                 3 mm                  2%   <- cortical thickness

        The warning fires once per instance rather than per batch, so it cannot become
        log spam that is filtered out and then ignored.
        """
        target = (self.base_grid,) * self.spatial_dims
        native = tuple(vol.shape[2:])
        if native == target:
            return vol
        if not self._warned_resize and all(n > self.base_grid for n in native):
            self._warned_resize = True
            kept = (self.base_grid**self.spatial_dims) / max(
                1, int(torch.tensor(native).prod().item())
            )
            warnings.warn(
                f"{type(self).__name__} is resampling volumes from {native} to {target}: "
                f"{kept:.1%} of voxels retained, and any structure finer than "
                f"{2 * max(native) / self.base_grid:.1f} native voxels is below the new "
                f"Nyquist limit and cannot be recovered by any decoder. Raise `base_grid` "
                f"to {max(native)} to keep the stored resolution.",
                stacklevel=2,
            )
        mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
        return F.interpolate(vol, size=target, mode=mode, align_corners=False)

    def _decode_grid(self, z_cond: torch.Tensor, u_vec: torch.Tensor) -> torch.Tensor:
        b_sz = z_cond.shape[0]
        h = F.gelu(self.dec_fc(torch.cat([z_cond, u_vec], dim=-1)))
        shape = (b_sz, self.dec_ch) + (self.bottleneck_grid,) * self.spatial_dims
        return self.dec_conv(h.view(*shape))

    def forward_elbo(
        self, x: torch.Tensor | dict[str, torch.Tensor], z_jepa: torch.Tensor
    ) -> CVAEOutput:
        z_cond = z_jepa.detach()
        vol = x["volume"].float() if isinstance(x, dict) else x.float()
        orig_spatial = tuple(vol.shape[2:])
        vol_grid = self._resize_to_grid(vol)

        feat = self.enc_conv(vol_grid).flatten(start_dim=1)
        h_q = F.gelu(self.enc_proj(torch.cat([feat, z_cond], dim=-1)))
        mu, logvar = self.fc_mu(h_q), self.fc_logvar(h_q)
        u = self.reparameterize(mu, logvar)

        recon_grid = self._decode_grid(z_cond, u)
        # L1 + L2 perceptual sharpness balance
        recon_loss = 0.5 * F.mse_loss(recon_grid, vol_grid) + 0.5 * F.l1_loss(
            recon_grid, vol_grid
        )
        kl_loss = self.kl_standard_normal(mu, logvar)

        if orig_spatial != tuple(recon_grid.shape[2:]):
            mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
            recon_out = F.interpolate(
                recon_grid, size=orig_spatial, mode=mode, align_corners=False
            )
        else:
            recon_out = recon_grid

        return CVAEOutput(
            loss=recon_loss + self.beta_kl * kl_loss,
            recon_loss=recon_loss,
            kl_loss=kl_loss,
            reconstruction=recon_out,
            mu=mu,
            logvar=logvar,
        )

    @torch.no_grad()
    def sample(
        self,
        z_jepa: torch.Tensor,
        u: torch.Tensor | None = None,
        temperature: float = 1.0,
        out_spatial: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        z_cond = z_jepa.detach()
        u_vec = self.sample_nuisance(
            z_cond.shape[0], z_cond.device, u=u, temperature=temperature
        )
        recon = self._decode_grid(z_cond, u_vec)
        if out_spatial is not None and out_spatial != tuple(recon.shape[2:]):
            mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
            recon = F.interpolate(
                recon, size=out_spatial, mode=mode, align_corners=False
            )
        return recon


# ---------------------------------------------------------------------------
# 3. Genomic 50 kb Window Haplotype + NTv3 CVAE (`gen`)
# ---------------------------------------------------------------------------
class GenomicWindowLatentCVAE(BaseLatentCVAE):
    """
    Synthesizes dominant Set-BPE macro-token logits, continuous window allele
    dosage burden, and net NTv3 functional perturbation vectors `[B, W, K]`
    across `num_windows` 50 kb LD blocks from `z_jepa`.
    """

    def __init__(
        self,
        num_windows: int = 256,
        vocab_size: int = 8192,
        ntv3_dim: int = 64,
        jepa_dim: int = 256,
        nuisance_dim: int = 32,
        hidden_dim: int = 256,
        beta_kl: float = 0.05,
    ) -> None:
        super().__init__(jepa_dim=jepa_dim, nuisance_dim=nuisance_dim, beta_kl=beta_kl)
        self.num_windows = num_windows
        self.vocab_size = vocab_size
        self.ntv3_dim = ntv3_dim

        self.tok_summary_emb = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.win_enc = nn.Linear(64 + ntv3_dim + 1, 64)
        self.posterior = nn.Sequential(
            nn.Linear(64 + jepa_dim, hidden_dim),
            nn.GELU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, nuisance_dim)
        self.fc_logvar = nn.Linear(hidden_dim, nuisance_dim)

        self.win_pos_emb = nn.Embedding(num_windows, hidden_dim)
        self.cond_proj = nn.Linear(jepa_dim + nuisance_dim, hidden_dim)
        self.dec_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.macro_logit_head = nn.Linear(hidden_dim, vocab_size)
        self.dosage_head = nn.Linear(hidden_dim, 1)
        self.ntv3_head = nn.Linear(hidden_dim, ntv3_dim)

    def forward_elbo(
        self, x: torch.Tensor | dict[str, torch.Tensor], z_jepa: torch.Tensor
    ) -> CVAEOutput:
        assert isinstance(
            x, dict
        ), "GenomicWindowLatentCVAE expects a window payload dict."
        z_cond = z_jepa.detach()

        # Primary haplotype token per 50 kb window (slot 0 of teacher view `[B, W, M]`)
        tok_mat = x.get("teacher_token_ids", x.get("student_token_ids"))
        dos_mat = x.get("teacher_dosages", x.get("student_dosages"))
        ntv3_mat = x.get("teacher_ntv3_deltas", x.get("student_ntv3_deltas"))
        assert isinstance(tok_mat, torch.Tensor) and isinstance(dos_mat, torch.Tensor)

        w_lim = min(self.num_windows, tok_mat.shape[1])
        primary_tok = tok_mat[:, :w_lim, 0].clamp(0, self.vocab_size - 1)  # [B, W]
        win_dosage = dos_mat[:, :w_lim].sum(dim=-1, keepdim=True)  # [B, W, 1]
        if isinstance(ntv3_mat, torch.Tensor):
            raw_ntv3 = ntv3_mat[:, :w_lim].sum(dim=2)  # [B, W, K]
            if raw_ntv3.shape[-1] < self.ntv3_dim:
                win_ntv3 = F.pad(raw_ntv3, (0, self.ntv3_dim - raw_ntv3.shape[-1]))
            else:
                win_ntv3 = raw_ntv3[..., : self.ntv3_dim]
        else:
            win_ntv3 = torch.zeros(
                (z_cond.shape[0], w_lim, self.ntv3_dim), device=z_cond.device
            )

        tok_e = self.tok_summary_emb(primary_tok)
        win_summary = F.gelu(
            self.win_enc(torch.cat([tok_e, win_ntv3, win_dosage], dim=-1))
        ).mean(dim=1)

        h_q = self.posterior(torch.cat([win_summary, z_cond], dim=-1))
        mu, logvar = self.fc_mu(h_q), self.fc_logvar(h_q)
        u = self.reparameterize(mu, logvar)

        w_idx = torch.arange(w_lim, device=z_cond.device).unsqueeze(0)
        h_win = self.dec_mlp(
            self.cond_proj(torch.cat([z_cond, u], dim=-1)).unsqueeze(1)
            + self.win_pos_emb(w_idx)
        )

        logits = self.macro_logit_head(h_win)  # [B, W, V]
        pred_dos = F.softplus(self.dosage_head(h_win))  # [B, W, 1]
        pred_ntv3 = self.ntv3_head(h_win)  # [B, W, K]

        ce_loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size), primary_tok.reshape(-1)
        )
        dos_loss = F.smooth_l1_loss(pred_dos, win_dosage)
        ntv3_loss = F.mse_loss(pred_ntv3, win_ntv3)
        recon_loss = ce_loss + 0.5 * dos_loss + 0.5 * ntv3_loss
        kl_loss = self.kl_standard_normal(mu, logvar)

        return CVAEOutput(
            loss=recon_loss + self.beta_kl * kl_loss,
            recon_loss=recon_loss,
            kl_loss=kl_loss,
            reconstruction={
                "primary_token_ids": logits.argmax(dim=-1),
                "window_dosage": pred_dos.squeeze(-1),
                "window_ntv3_delta": pred_ntv3,
            },
            mu=mu,
            logvar=logvar,
        )

    @torch.no_grad()
    def sample(
        self,
        z_jepa: torch.Tensor,
        u: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        z_cond = z_jepa.detach()
        u_vec = self.sample_nuisance(
            z_cond.shape[0], z_cond.device, u=u, temperature=temperature
        )
        w_idx = torch.arange(self.num_windows, device=z_cond.device).unsqueeze(0)
        h_win = self.dec_mlp(
            self.cond_proj(torch.cat([z_cond, u_vec], dim=-1)).unsqueeze(1)
            + self.win_pos_emb(w_idx)
        )
        logits = self.macro_logit_head(h_win) / max(0.05, temperature)
        probs = torch.softmax(logits, dim=-1)
        sampled_toks = torch.multinomial(
            probs.reshape(-1, self.vocab_size), num_samples=1
        ).view(z_cond.shape[0], self.num_windows)
        return {
            "primary_token_ids": sampled_toks,
            "window_dosage": F.softplus(self.dosage_head(h_win)).squeeze(-1),
            "window_ntv3_delta": self.ntv3_head(h_win),
        }


# ---------------------------------------------------------------------------
# 4. Clinical Note Embedding CVAE (`ehr_txt`: Qwen3 chunk embedding synthesis)
# ---------------------------------------------------------------------------
class TextEmbeddingLatentCVAE(BaseLatentCVAE):
    """
    Synthesizes `[B, S, D_txt]` clinical note chunk embeddings from `z_jepa`
    (for TSTR clinical probing, nearest-sentence retrieval, or prefix-tuning a
    frozen Qwen decoder).
    """

    def __init__(
        self,
        num_chunks: int = 16,
        txt_embed_dim: int = 256,
        jepa_dim: int = 256,
        nuisance_dim: int = 32,
        hidden_dim: int = 256,
        beta_kl: float = 0.05,
    ) -> None:
        super().__init__(jepa_dim=jepa_dim, nuisance_dim=nuisance_dim, beta_kl=beta_kl)
        self.num_chunks = num_chunks
        self.txt_embed_dim = txt_embed_dim

        self.posterior = nn.Sequential(
            nn.Linear(txt_embed_dim + jepa_dim, hidden_dim),
            nn.GELU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, nuisance_dim)
        self.fc_logvar = nn.Linear(hidden_dim, nuisance_dim)

        self.chunk_pos = nn.Embedding(num_chunks, hidden_dim)
        self.cond_proj = nn.Linear(jepa_dim + nuisance_dim, hidden_dim)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            batch_first=True,
            norm_first=True,
        )
        # enable_nested_tensor=False: the nested-tensor fast path is incompatible with
        # norm_first=True, so PyTorch disables it anyway and warns. Saying so explicitly
        # keeps the behaviour identical and the output clean.
        self.decoder_tf = nn.TransformerEncoder(
            dec_layer, num_layers=2, enable_nested_tensor=False
        )
        self.out_proj = nn.Linear(hidden_dim, txt_embed_dim)

    def forward_elbo(
        self, x: torch.Tensor | dict[str, torch.Tensor], z_jepa: torch.Tensor
    ) -> CVAEOutput:
        z_cond = z_jepa.detach()
        emb = x["chunk_embeddings"].float() if isinstance(x, dict) else x.float()
        s_lim = min(self.num_chunks, emb.shape[1])
        emb = emb[:, :s_lim, :]

        pooled_x = emb.mean(dim=1)
        h_q = self.posterior(torch.cat([pooled_x, z_cond], dim=-1))
        mu, logvar = self.fc_mu(h_q), self.fc_logvar(h_q)
        u = self.reparameterize(mu, logvar)

        s_idx = torch.arange(s_lim, device=z_cond.device).unsqueeze(0)
        h_seq = self.cond_proj(torch.cat([z_cond, u], dim=-1)).unsqueeze(
            1
        ) + self.chunk_pos(s_idx)
        pred_emb = self.out_proj(self.decoder_tf(h_seq))

        cos_loss = 1.0 - F.cosine_similarity(pred_emb, emb, dim=-1).mean()
        mse_loss = F.mse_loss(pred_emb, emb)
        recon_loss = 0.5 * mse_loss + 0.5 * cos_loss
        kl_loss = self.kl_standard_normal(mu, logvar)

        return CVAEOutput(
            loss=recon_loss + self.beta_kl * kl_loss,
            recon_loss=recon_loss,
            kl_loss=kl_loss,
            reconstruction=pred_emb,
            mu=mu,
            logvar=logvar,
        )

    @torch.no_grad()
    def sample(
        self,
        z_jepa: torch.Tensor,
        u: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        z_cond = z_jepa.detach()
        u_vec = self.sample_nuisance(
            z_cond.shape[0], z_cond.device, u=u, temperature=temperature
        )
        s_idx = torch.arange(self.num_chunks, device=z_cond.device).unsqueeze(0)
        h_seq = self.cond_proj(torch.cat([z_cond, u_vec], dim=-1)).unsqueeze(
            1
        ) + self.chunk_pos(s_idx)
        return self.out_proj(self.decoder_tf(h_seq))
