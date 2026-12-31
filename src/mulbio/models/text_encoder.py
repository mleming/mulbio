"""
Frozen pretrained trunk for `ehr_txt`.

Without this, `ehr_txt` is modelled by `_TemporalEHREncoder`: a randomly
initialized `nn.Embedding(32768, 256)` feeding a 3-layer transformer. 77% of that
encoder's parameters are the embedding table, leaving ~2.4M params of actual
transformer to learn clinical language from the cohort's own notes.

Tier-3 notes are already tokenized with a named HF tokenizer (MIMIC-IV defaults
to emilyalsentzer/Bio_ClinicalBERT) and every payload records which one under
`tokenizer`. That makes the matching pretrained weights free to adopt: the ids on
disk are exactly what the model expects, so no re-tensorization is needed.

The trunk is frozen by default and produces contextual token embeddings that
replace the lookup table. Everything downstream - value projection, time MLP,
temporal transformer, JEPA masking, EMA target - is unchanged.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from mulbio._env import install_hint


class MissingTextDependency(RuntimeError):
    """Raised when a pretrained text trunk is requested but `transformers` is absent."""


def load_hf_backbone(model_name: str) -> tuple[nn.Module, int]:
    """Load a pretrained HF encoder, or explain how to get one.

    `transformers` lives in the optional `text` extra, so a plain install that
    enables a pretrained trunk in config would otherwise hit a bare ImportError
    traceback at model-build time.
    """
    try:
        from transformers import AutoConfig, AutoModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise MissingTextDependency(
            f"A pretrained ehr_txt trunk ({model_name!r}) needs `transformers`, which ships "
            "in the optional text extra.\n"
            f"{install_hint('mulbio[text]')}\n"
            "Or remove `model.text_encoder` from the config to use the from-scratch trunk."
        ) from exc
    cfg = AutoConfig.from_pretrained(model_name)
    backbone = AutoModel.from_pretrained(model_name)
    return backbone, int(cfg.hidden_size)


class PretrainedTextEmbedder(nn.Module):
    """
    Contextual token embeddings from a frozen pretrained encoder.

    Owned by `EHRJEPA` rather than by the context encoder, deliberately: the EMA
    target is built with `copy.deepcopy`, so a trunk held inside the context
    encoder would be duplicated. Holding it one level up keeps a single frozen
    copy shared by both, and the EMA clone covers only the trainable temporal
    stack.

    `backbone`/`hidden_size` can be supplied directly, which is how the tests
    exercise the wiring without reaching the network.
    """

    def __init__(
        self,
        model_name: str,
        embed_dim: int,
        trainable: bool = False,
        backbone: nn.Module | None = None,
        hidden_size: int | None = None,
    ) -> None:
        super().__init__()
        if backbone is None:
            backbone, inferred = load_hf_backbone(model_name)
            hidden_size = inferred
        if hidden_size is None:
            raise ValueError(
                "hidden_size is required when a backbone is supplied directly."
            )

        self.model_name = model_name
        self.hidden_size = int(hidden_size)
        self.trainable = bool(trainable)
        self.backbone = backbone
        self.proj = nn.Linear(self.hidden_size, embed_dim)

        if not self.trainable:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

    def train(self, mode: bool = True) -> PretrainedTextEmbedder:
        """Keep a frozen backbone in eval mode so its dropout stays off."""
        super().train(mode)
        if not self.trainable:
            self.backbone.eval()
        return self

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """`[B, L]` token ids -> `[B, L, embed_dim]` contextual embeddings."""
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()
        attention_mask = attention_mask.long()

        def _run() -> torch.Tensor:
            out: Any = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            hidden = getattr(out, "last_hidden_state", None)
            if hidden is None:
                hidden = out[0] if isinstance(out, (tuple, list)) else out
            return torch.as_tensor(hidden)

        if self.trainable:
            hidden = _run()
        else:
            with torch.no_grad():
                hidden = _run()
            hidden = hidden.detach()
        return self.proj(hidden)
