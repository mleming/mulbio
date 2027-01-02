"""Turn a patient latent into clinical note text.

`MulbioPipeline.generate_notes` has always raised, because `build_pipeline` took a
`note_decoder` callable and nothing in the repo ever constructed one. The gap was real
rather than cosmetic: `TextEmbeddingLatentCVAE` decodes a latent to a text *embedding*,
and an embedding is not text. Something has to go from there to tokens, and from tokens
to characters.

This module supplies both halves. `LatentTextDecoder` is a small causal transformer that
takes the latent as a prefix and emits token ids autoregressively; `detokenize` turns
those ids back into a string using whichever tokenizer the Tier-3 payloads recorded.

Note the tokenizer question is not incidental. Tier-3 `ehr_txt` payloads carry a
`tokenizer` field precisely because a cohort tensorised with `utf8-byte-v1` and one
tensorised with a wordpiece vocabulary produce incompatible id spaces, and a decoder
trained on one emits nonsense through the other. `detokenize` takes the id explicitly
and refuses an unknown one rather than guessing.

The byte tokenizer round-trips with no dependency at all: `3_tensorize.py` writes
`[BOS] + [byte + 4 ...] + [EOS]`, so decoding is subtraction and a UTF-8 decode. A
`transformers` tokenizer is used when one is supplied, which is why `transformers` stays
an optional extra.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from mulbio.dims import DEFAULT_LATENT_DIM

__all__ = [
    "BYTE_EOS_ID",
    "BYTE_OFFSET",
    "LatentTextDecoder",
    "detokenize",
    "load_note_decoder",
    "make_note_decoder",
    "save_text_decoder",
]

#: Matches `_byte_encode` in the tensorizers: ids 0-3 are reserved, bytes start at 4.
BYTE_PAD_ID = 0
BYTE_BOS_ID = 1
BYTE_EOS_ID = 2
BYTE_OFFSET = 4
BYTE_VOCAB_SIZE = 260


def detokenize(
    token_ids: torch.Tensor, tokenizer_id: str, tokenizer: Any = None
) -> str:
    """Token ids back to text, through the tokenizer that produced the training data.

    `tokenizer_id` is the string Tier-3 payloads record. Passing the wrong one yields
    fluent-looking nonsense rather than an error, which is why this refuses an id it
    does not know instead of falling back to bytes.
    """
    ids = [int(i) for i in token_ids.detach().flatten().tolist()]
    if tokenizer_id == "utf8-byte-v1":
        raw = bytearray()
        for i in ids:
            if i == BYTE_EOS_ID:
                break
            if i < BYTE_OFFSET:  # pad and bos carry no character
                continue
            value = i - BYTE_OFFSET
            if 0 <= value <= 255:
                raw.append(value)
        return raw.decode("utf-8", errors="replace")

    if tokenizer is None:
        raise ValueError(
            f"tokenizer_id {tokenizer_id!r} needs the matching tokenizer object to decode. "
            "Load it with transformers and pass it in; guessing would produce text that "
            "reads as clinical prose and means nothing."
        )
    return str(tokenizer.decode(ids, skip_special_tokens=True))


class LatentTextDecoder(nn.Module):
    """Causal transformer that writes a note from a patient latent.

    The latent enters as a prefix token rather than as an initial hidden state, so every
    position attends to it directly; a note is long enough that a single injected state
    washes out well before the end.

    Age is conditioned separately because it is the variable `generate_notes` varies: a
    caller asks for this patient at 74, and the decoder has to be able to act on that
    without the latent itself changing.
    """

    def __init__(
        self,
        latent_dim: int = DEFAULT_LATENT_DIM,
        vocab_size: int = BYTE_VOCAB_SIZE,
        embed_dim: int = 256,
        num_heads: int = 8,
        depth: int = 4,
        max_len: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_len = max_len

        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len + 1, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.latent_proj = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        # Age arrives as a scalar in years; the sinusoidal lift gives the projection
        # something with resolution to work from rather than one near-constant feature.
        self.age_proj = nn.Sequential(
            nn.Linear(16, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim)
        )

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=4 * embed_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(
            layer, num_layers=depth, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def _age_features(self, age_years: torch.Tensor) -> torch.Tensor:
        """Sinusoidal lift of age, at eight frequencies over a human lifespan."""
        scaled = age_years.float().view(-1, 1) / 100.0
        freqs = torch.arange(8, device=scaled.device, dtype=scaled.dtype)
        angles = scaled * (2.0**freqs) * math.pi
        return torch.cat([angles.sin(), angles.cos()], dim=-1)

    def _prefix(
        self, latent: torch.Tensor, age_years: torch.Tensor | None
    ) -> torch.Tensor:
        prefix = self.latent_proj(latent)
        if age_years is not None:
            prefix = prefix + self.age_proj(
                self._age_features(age_years).to(latent.dtype)
            )
        return prefix.unsqueeze(1)

    def forward(
        self,
        latent: torch.Tensor,
        token_ids: torch.Tensor,
        age_years: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Logits for the next token at each position.

        Returns `(batch, seq_len + 1, vocab)`: position 0 is the prediction made from the
        prefix alone, and position `t` the prediction after seeing `token_ids[:t]`. So
        `logits[:, :-1]` lines up with `token_ids` for teacher-forced training, and
        `logits[:, -1]` is the next token for generation.

        The slicing is left to the caller deliberately. Doing it here meant `generate`
        and the training loop disagreed by one position, and the symptom was a decoder
        that emitted every character twice while its training loss looked healthy.
        """
        seq_len = int(token_ids.shape[1])
        if seq_len > self.max_len:
            raise ValueError(f"sequence of {seq_len} exceeds max_len={self.max_len}")
        tokens = self.token_embed(token_ids)
        x = torch.cat([self._prefix(latent, age_years), tokens], dim=1)
        x = x + self.pos_embed[:, : x.shape[1]]
        mask = nn.Transformer.generate_square_subsequent_mask(
            x.shape[1], device=x.device
        )
        x = self.blocks(x, mask=mask, is_causal=True)
        return self.head(self.norm(x))

    @torch.no_grad()
    def generate(
        self,
        latent: torch.Tensor,
        age_years: torch.Tensor | float | None = None,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_id: int = BYTE_EOS_ID,
    ) -> torch.Tensor:
        """Sample token ids for one latent. `temperature=0` is greedy."""
        self.eval()
        if latent.ndim == 1:
            latent = latent.unsqueeze(0)
        batch = latent.shape[0]
        age = None
        if age_years is not None:
            age = (
                torch.full((batch,), float(age_years), device=latent.device)
                if isinstance(age_years, int | float)
                else age_years.to(latent.device)
            )

        # Starts empty, not with BOS: the training target includes the BOS the
        # tensorizers write at position 0, so the model emits it itself. Seeding one
        # here would make it predict a second, and every later token would land one
        # position late.
        ids = torch.zeros((batch, 0), dtype=torch.long, device=latent.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=latent.device)
        for _ in range(min(max_new_tokens, self.max_len)):
            logits = self.forward(latent, ids, age)[:, -1]
            if temperature <= 0.0:
                nxt = logits.argmax(dim=-1)
            else:
                logits = logits / max(temperature, 1e-6)
                if top_k > 0:
                    kth = logits.topk(min(top_k, logits.shape[-1]), dim=-1).values[
                        :, -1:
                    ]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                nxt = torch.multinomial(logits.softmax(dim=-1), num_samples=1).squeeze(
                    -1
                )
            # A finished sequence keeps emitting EOS so the batch stays rectangular.
            nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
            ids = torch.cat([ids, nxt.unsqueeze(1)], dim=1)
            finished = finished | (nxt == eos_id)
            if bool(finished.all()):
                break
        return ids


def make_note_decoder(
    decoder: LatentTextDecoder,
    tokenizer_id: str = "utf8-byte-v1",
    tokenizer: Any = None,
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_k: int = 40,
) -> Any:
    """The callable `build_pipeline` wants: `(latent, age_years, context) -> str`.

    `context` is accepted and ignored for now. Conditioning generation on a
    `ConditioningBundle` means training the decoder with those covariates present, so
    taking the argument and silently varying nothing would be the more misleading
    option; this way the signature matches and the limitation is stated.
    """

    def note_decoder(
        latent: torch.Tensor, age_years: float, context: Any = None
    ) -> str:
        ids = decoder.generate(
            latent,
            age_years,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        return detokenize(ids[0], tokenizer_id, tokenizer)

    return note_decoder


def save_text_decoder(
    decoder: LatentTextDecoder,
    path: Any,
    tokenizer_id: str,
    provenance: dict[str, Any] | None = None,
) -> Any:
    """Save a decoder with the architecture and tokenizer needed to reload it.

    The tokenizer id travels with the weights because a decoder is only meaningful
    against the id space it was trained on; reloading one under a different tokenizer
    produces confident nonsense rather than an error.
    """
    from pathlib import Path as _Path

    out = _Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": decoder.state_dict(),
            "arch": {
                "latent_dim": decoder.latent_dim,
                "vocab_size": decoder.vocab_size,
                "embed_dim": decoder.embed_dim,
                "max_len": decoder.max_len,
                "num_heads": decoder.blocks.layers[0].self_attn.num_heads,
                "depth": len(decoder.blocks.layers),
            },
            "tokenizer_id": tokenizer_id,
            "data_provenance": provenance or {"source": "unknown"},
        },
        out,
    )
    return out


def load_note_decoder(
    path: Any,
    *,
    device: Any = "cpu",
    tokenizer: Any = None,
    allow_simulated: bool = False,
    **generate_kwargs: Any,
) -> Any:
    """Load a trained decoder and return the callable `build_pipeline` takes.

    Refuses a decoder trained on simulated text for the same reason the trunk loaders
    do: it writes fluent clinical prose either way, and nothing downstream could tell.
    """
    from pathlib import Path as _Path

    from mulbio.provenance import require_real_data

    obj = torch.load(_Path(path), map_location="cpu", weights_only=False)
    if not isinstance(obj, dict) or "arch" not in obj:
        raise ValueError(f"{path} is not a text-decoder checkpoint (no 'arch' entry).")
    require_real_data(
        obj, f"the note decoder at {path}", allow_simulated=allow_simulated
    )

    decoder = LatentTextDecoder(**obj["arch"]).to(device)
    decoder.load_state_dict(obj["state_dict"])
    decoder.eval()
    tokenizer_id = str(obj.get("tokenizer_id") or "utf8-byte-v1")
    return make_note_decoder(decoder, tokenizer_id, tokenizer, **generate_kwargs)
