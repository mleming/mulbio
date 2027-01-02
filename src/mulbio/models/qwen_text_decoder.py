"""Latent-to-note decoding on a pretrained causal LM instead of a from-scratch trunk.

`LatentTextDecoder` learns to write from nothing: a byte vocabulary, four layers,
3.6M parameters. It has to spend that capacity on English spelling and syntax
before it can spend any of it on clinical content. This module keeps the same
interface and puts the same conditioning signal into a model that already speaks.

Conditioning is prefix tuning. The patient latent is projected into
`num_prefix_tokens` vectors in the backbone's embedding space and prepended to
the note's token embeddings; the backbone's own causal mask then lets every
generated position attend to them. With the backbone frozen, the only trained
parameters are that projection -- about 2M against a 0.5B model -- which is what
makes this trainable on one GPU.

What it does not change
-----------------------
The note is still written from one latent vector plus an age. A pretrained
backbone makes the prose fluent; it cannot recover a creatinine value the trunk
never encoded. Expect the categorical content to track the latent and the
specifics to be invented, as before -- only now in prose convincing enough that
the invention is harder to spot. Evaluate it as a readout of the representation,
not as a note generator.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from mulbio._env import install_hint
from mulbio.dims import DEFAULT_LATENT_DIM

__all__ = [
    "DEFAULT_QWEN_BACKBONE",
    "MissingTransformersDependency",
    "QwenLatentTextDecoder",
    "load_qwen_note_decoder",
    "save_qwen_note_decoder",
]

DEFAULT_QWEN_BACKBONE = "Qwen/Qwen2.5-0.5B"


class MissingTransformersDependency(RuntimeError):
    """Raised when a pretrained decoder backbone is requested but `transformers` is absent."""


def _load_backbone(
    backbone: str, *, local_files_only: bool, dtype: torch.dtype | None
) -> nn.Module:
    """Fetch a causal LM from the Hub, or explain how to get `transformers`.

    Args:
        backbone: Hub id, e.g. `Qwen/Qwen2.5-0.5B`. Qwen repos are not gated, so
            no token is needed.
        local_files_only: Use only the local cache. Mirrors the `offline` flag the
            rest of the project threads through its Hub paths.
        dtype: Weight dtype to load in; `None` leaves the checkpoint's own.

    Returns:
        The loaded `AutoModelForCausalLM`.

    Raises:
        MissingTransformersDependency: If `transformers` is not installed.
    """
    try:
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
        )
    except ImportError as exc:
        raise MissingTransformersDependency(
            f"A pretrained note decoder ({backbone!r}) needs `transformers`, which ships "
            "in the optional text extra.\n"
            f"{install_hint('mulbio[text]')}\n"
            "Or use `LatentTextDecoder`, which trains from scratch and needs no backbone."
        ) from exc
    kwargs: dict[str, Any] = {"local_files_only": local_files_only}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return AutoModelForCausalLM.from_pretrained(backbone, **kwargs)


class QwenLatentTextDecoder(nn.Module):
    """Write a note from a patient latent using a pretrained causal LM.

    The forward contract matches `LatentTextDecoder` exactly, so the existing
    training loop and `make_note_decoder` need no changes: `forward` returns
    `(batch, seq_len + 1, vocab)` where position 0 is the prediction from the
    conditioning alone and position `t` the one after seeing `token_ids[:t]`.
    The `num_prefix_tokens` internal positions are trimmed off before returning,
    precisely so callers never have to know how many there are.
    """

    def __init__(
        self,
        latent_dim: int = DEFAULT_LATENT_DIM,
        backbone: str = DEFAULT_QWEN_BACKBONE,
        *,
        num_prefix_tokens: int = 8,
        freeze_backbone: bool = True,
        local_files_only: bool = False,
        dtype: torch.dtype | None = None,
        backbone_model: nn.Module | None = None,
    ) -> None:
        """
        Args:
            latent_dim: Width of the patient latent. Defaults to the project's one
                value, so widening the representation moves this with it.
            backbone: Hub id of the causal LM to condition.
            num_prefix_tokens: How many virtual tokens the latent expands into.
                More gives the projection more room to say; each one costs a
                position of context and `hidden_size` parameters.
            freeze_backbone: Train the projection only. Leave this true unless
                there is enough note data to move a pretrained LM without
                damaging it.
            local_files_only: Never reach the network; use the local cache.
            dtype: Weight dtype for the backbone.
            backbone_model: An already-built model, used instead of loading one.
                Tests pass a small randomly-initialised model here so they never
                touch the network.
        """
        super().__init__()
        if num_prefix_tokens < 1:
            raise ValueError(f"num_prefix_tokens must be >= 1, got {num_prefix_tokens}")
        self.backbone_id = backbone
        self.num_prefix_tokens = int(num_prefix_tokens)
        self.latent_dim = int(latent_dim)

        self.backbone = (
            backbone_model
            if backbone_model is not None
            else _load_backbone(backbone, local_files_only=local_files_only, dtype=dtype)
        )
        embeddings = cast(Any, self.backbone).get_input_embeddings()
        hidden = int(embeddings.embedding_dim)
        self.hidden_size = hidden
        self.vocab_size = int(embeddings.num_embeddings)

        self.latent_proj = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.num_prefix_tokens * hidden),
        )
        # Age is conditioned separately because it is the variable `generate_notes`
        # varies: a caller asks for this patient at 74. The sinusoidal lift gives
        # the projection resolution to work from rather than one near-constant
        # feature.
        self.age_proj = nn.Sequential(
            nn.Linear(16, hidden), nn.GELU(), nn.Linear(hidden, hidden)
        )

        self.freeze_backbone = bool(freeze_backbone)
        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad_(False)

    def trainable_parameters(self) -> int:
        """Parameters that actually receive gradient, for reporting at train time."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _age_features(self, age_years: torch.Tensor) -> torch.Tensor:
        """Sinusoidal lift of age, at eight frequencies over a human lifespan."""
        scaled = age_years.float().view(-1, 1) / 100.0
        freqs = torch.arange(8, device=scaled.device, dtype=scaled.dtype)
        angles = scaled * (2.0**freqs) * math.pi
        return torch.cat([angles.sin(), angles.cos()], dim=-1)

    def _prefix(
        self, latent: torch.Tensor, age_years: torch.Tensor | None
    ) -> torch.Tensor:
        """Project the latent (and age) into `num_prefix_tokens` embedding vectors."""
        batch = latent.shape[0]
        prefix = self.latent_proj(latent).view(
            batch, self.num_prefix_tokens, self.hidden_size
        )
        if age_years is not None:
            age = self.age_proj(self._age_features(age_years).to(prefix.dtype))
            prefix = prefix + age.unsqueeze(1)
        return prefix

    def forward(
        self,
        latent: torch.Tensor,
        token_ids: torch.Tensor,
        age_years: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Logits for the next token at each position.

        Returns `(batch, seq_len + 1, vocab)`, matching `LatentTextDecoder`: the
        prefix occupies `num_prefix_tokens` internal positions, and all but the
        last are trimmed so `logits[:, :-1]` still lines up with `token_ids` for
        teacher forcing and `logits[:, -1]` is still the next token. Getting that
        trim wrong is the bug that made the from-scratch decoder emit every
        character twice while its loss looked healthy, so it is done here once
        rather than left to each caller.
        """
        prefix = self._prefix(latent, age_years)
        embed_layer = cast(Any, self.backbone).get_input_embeddings()
        embeds = embed_layer(token_ids).to(prefix.dtype)
        inputs_embeds = torch.cat([prefix, embeds], dim=1)
        attention_mask = torch.ones(
            inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device
        )
        out = cast(Any, self.backbone)(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        return out.logits[:, self.num_prefix_tokens - 1 :, :]

    @torch.no_grad()
    def generate(
        self,
        latent: torch.Tensor,
        age_years: torch.Tensor | float | None = None,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """Sample token ids for one latent. `temperature=0` is greedy.

        Re-runs the whole prefix each step rather than carrying a KV cache. For a
        0.5B backbone and a few hundred tokens that is fast enough, and it keeps
        this identical to `forward`, which is what the parity test checks. A cache
        is the obvious optimisation if a larger backbone makes it worth the risk
        of the two paths diverging.
        """
        self.eval()
        if latent.ndim == 1:
            latent = latent.unsqueeze(0)
        if latent.shape[0] != 1:
            raise ValueError(f"generate handles one latent at a time, got {latent.shape[0]}")
        age = (
            None
            if age_years is None
            else (
                age_years.float().view(1)
                if isinstance(age_years, torch.Tensor)
                else torch.tensor([float(age_years)], device=latent.device)
            )
        )
        if eos_id is None:
            cfg = getattr(self.backbone, "generation_config", None)
            eos_id = getattr(cfg, "eos_token_id", None)

        ids = torch.zeros((1, 0), dtype=torch.long, device=latent.device)
        for _ in range(int(max_new_tokens)):
            logits = self(latent, ids, age)[:, -1, :].float()
            if temperature <= 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / float(temperature)
                if top_k and top_k < logits.shape[-1]:
                    kth = logits.topk(int(top_k), dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                nxt = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
            ids = torch.cat([ids, nxt], dim=1)
            if eos_id is not None and int(nxt.item()) == int(eos_id):
                break
        return ids


def save_qwen_note_decoder(decoder: QwenLatentTextDecoder, path: Path) -> None:
    """Write the trained part only: the projections, not the backbone.

    A frozen backbone is bytes-for-bytes the public checkpoint, so storing it
    would turn a 10MB artifact into a 1GB one and, worse, redistribute weights
    under whatever licence the backbone carries. The id is recorded instead.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "mulbio-qwen-note-decoder-v1",
            "backbone": decoder.backbone_id,
            "latent_dim": decoder.latent_dim,
            "num_prefix_tokens": decoder.num_prefix_tokens,
            "hidden_size": decoder.hidden_size,
            "freeze_backbone": decoder.freeze_backbone,
            "latent_proj": decoder.latent_proj.state_dict(),
            "age_proj": decoder.age_proj.state_dict(),
        },
        path,
    )


def load_qwen_note_decoder(
    path: Path,
    *,
    local_files_only: bool = False,
    backbone_model: nn.Module | None = None,
) -> QwenLatentTextDecoder:
    """Rebuild a decoder saved by `save_qwen_note_decoder`.

    Args:
        path: The saved projection bundle.
        local_files_only: Never reach the network when fetching the backbone.
        backbone_model: Use this model instead of loading the recorded id.

    Raises:
        ValueError: If the file is not a decoder bundle, or its projection does
            not fit the backbone that was loaded -- which is what happens when the
            recorded backbone has been swapped for one of a different width.
    """
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob.get("format") != "mulbio-qwen-note-decoder-v1":
        raise ValueError(f"{path} is not a mulbio qwen note decoder bundle")
    dec = QwenLatentTextDecoder(
        latent_dim=int(blob["latent_dim"]),
        backbone=str(blob["backbone"]),
        num_prefix_tokens=int(blob["num_prefix_tokens"]),
        freeze_backbone=bool(blob.get("freeze_backbone", True)),
        local_files_only=local_files_only,
        backbone_model=backbone_model,
    )
    if dec.hidden_size != int(blob["hidden_size"]):
        raise ValueError(
            f"{path} was trained against a backbone with hidden_size="
            f"{blob['hidden_size']}, but {dec.backbone_id!r} loaded with "
            f"hidden_size={dec.hidden_size}. The projection cannot be reused."
        )
    dec.latent_proj.load_state_dict(blob["latent_proj"])
    dec.age_proj.load_state_dict(blob["age_proj"])
    return dec
