#!/usr/bin/env python3
"""Train the latent-to-text decoder on real Tier-3 clinical notes.

This is the step that was missing between a latent and a note. `TextEmbeddingLatentCVAE`
decodes a latent to a text embedding, and an embedding is not text; `LatentTextDecoder`
closes the gap by emitting token ids that detokenize back to characters.

Training pairs each subject's `ehr_txt` payload with the latent its frozen trunk
produces, so the decoder learns to write the note that the latent came from. The trunk
stays frozen: the point is to read the representation, not to reshape it into something
easier to write from.

Every cohort in the run must have tensorised with the same tokenizer. Mixing
`utf8-byte-v1` with a wordpiece vocabulary trains one decoder over two incompatible id
spaces, and the result is fluent-looking text that decodes to nothing; the run stops
rather than averaging over them.

Usage:
    python scripts/train_text_decoder.py \\
        --head-ckpt checkpoints/stage1_ehr_txt_auto/jepa_ehr_txt.safetensors \\
        --epochs 20 --out checkpoints/text_decoder/note_decoder.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--head-ckpt", type=Path, required=True, help="Frozen stage-1 ehr_txt trunk."
    )
    p.add_argument(
        "--tier-root",
        type=Path,
        default=None,
        help="Defaults to datasets/ in the repo.",
    )
    p.add_argument("--cohorts", nargs="*", default=None)
    p.add_argument("--max-subjects-per-cohort", type=int, default=0)
    p.add_argument("--max-len", type=int, default=256, help="Token budget per note.")
    p.add_argument("--embed-dim", type=int, default=256)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument(
        "--backbone",
        default=None,
        help=(
            "Hub id of a pretrained causal LM to condition instead of training a "
            "byte-level decoder from scratch, e.g. Qwen/Qwen2.5-0.5B. The notes must "
            "have been tensorised with that model's tokenizer; --embed-dim, "
            "--num-heads and --depth are ignored."
        ),
    )
    p.add_argument(
        "--prefix-tokens",
        type=int,
        default=8,
        help="Virtual tokens the latent expands into, with --backbone.",
    )
    p.add_argument(
        "--unfreeze-backbone",
        action="store_true",
        help="Train the backbone too. Needs far more note data than the projection alone.",
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "text_decoder" / "note_decoder.pt",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    import torch
    import torch.nn.functional as F

    from mulbio.device import configure_backend, resolve_device
    from mulbio.eval.real_data import index_tier3_subjects, load_trunks
    from mulbio.models.text_decoder import (
        BYTE_VOCAB_SIZE,
        LatentTextDecoder,
        detokenize,
        save_text_decoder,
    )
    from mulbio.provenance import make_provenance

    args = build_parser().parse_args(argv)
    device = resolve_device(args.device)
    configure_backend(device)
    tier_root = Path(args.tier_root) if args.tier_root else (REPO_ROOT / "datasets")

    records = index_tier3_subjects(
        tier_root,
        cohorts=args.cohorts,
        max_subjects_per_cohort=int(args.max_subjects_per_cohort),
    )
    records = [r for r in records if (r["files"] or {}).get("ehr_txt")]
    if not records:
        raise SystemExit(
            f"no Tier-3 subject under {tier_root} carries an ehr_txt payload. "
            "Run 3_tensorize.py for a cohort that records notes."
        )

    encoders, specs = load_trunks({"ehr_txt": Path(args.head_ckpt)}, device=device)
    trunk = encoders["ehr_txt"]

    latents: list[torch.Tensor] = []
    sequences: list[torch.Tensor] = []
    tokenizers: dict[str, int] = {}
    cohorts: dict[str, int] = {}
    for rec in records:
        path = rec["files"]["ehr_txt"][0]
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except (OSError, ValueError, RuntimeError):
            continue
        if not isinstance(payload, dict):
            continue
        ids = payload.get("input_ids")
        if ids is None or not hasattr(ids, "shape"):
            continue
        tok = str(payload.get("tokenizer") or "utf8-byte-v1")
        tokenizers[tok] = tokenizers.get(tok, 0) + 1

        ids = ids.long().view(-1)[: args.max_len]
        with torch.no_grad():
            out = trunk.forward_jepa(
                ids.unsqueeze(0).to(device),
                torch.zeros(1, ids.numel(), device=device),
                torch.linspace(0.0, 24.0, ids.numel(), device=device).unsqueeze(0),
                forecast_horizon_ratio=0.0,
            )
        latents.append(out.pooled_embedding.detach().float().cpu().view(-1))
        sequences.append(ids)
        cohorts[rec["cohort"]] = cohorts.get(rec["cohort"], 0) + 1

    if not sequences:
        raise SystemExit("no ehr_txt payload carried an `input_ids` tensor.")
    if len(tokenizers) > 1:
        raise SystemExit(
            f"these notes were tensorised with {len(tokenizers)} different tokenizers "
            f"({tokenizers}). Their id spaces are not comparable, so a decoder trained "
            "across them would emit text that decodes to nothing. Re-tensorise one way, "
            "or restrict --cohorts to a single tokenizer."
        )
    tokenizer_id = next(iter(tokenizers))

    width = max(int(s.numel()) for s in sequences)
    tokens = torch.zeros(len(sequences), width, dtype=torch.long)
    for i, seq in enumerate(sequences):
        tokens[i, : seq.numel()] = seq
    latent_bank = torch.stack(latents)
    vocab_size = max(BYTE_VOCAB_SIZE, int(tokens.max()) + 1)
    print(
        f"[TEXT] {len(sequences)} notes from {sorted(cohorts)}; tokenizer={tokenizer_id}; "
        f"width={width}; vocab={vocab_size}"
    )

    decoder: torch.nn.Module
    if args.backbone:
        if tokenizer_id == "utf8-byte-v1":
            raise SystemExit(
                f"[TEXT] --backbone {args.backbone!r} generates in that model's subword "
                "vocabulary, but these notes were tensorised as utf8-byte-v1. Re-run "
                "3_tensorize with --tokenizer set to the backbone, or drop --backbone."
            )
        from mulbio.models.qwen_text_decoder import QwenLatentTextDecoder

        decoder = QwenLatentTextDecoder(
            latent_dim=int(latent_bank.shape[1]),
            backbone=args.backbone,
            num_prefix_tokens=args.prefix_tokens,
            freeze_backbone=not args.unfreeze_backbone,
        ).to(device)
        trainable = [p for p in decoder.parameters() if p.requires_grad]
        total_params = sum(p.numel() for p in decoder.parameters())
        print(
            f"[TEXT] backbone={args.backbone} prefix_tokens={args.prefix_tokens} "
            f"trainable={sum(p.numel() for p in trainable)/1e6:.2f}M of "
            f"{total_params/1e6:.1f}M"
        )
    else:
        decoder = LatentTextDecoder(
            latent_dim=int(latent_bank.shape[1]),
            vocab_size=vocab_size,
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            depth=args.depth,
            max_len=max(width, args.max_len),
        ).to(device)
        trainable = list(decoder.parameters())
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    decoder.train()
    n = len(sequences)
    for epoch in range(args.epochs):
        order = torch.randperm(n)
        total = 0.0
        batches = 0
        for start in range(0, n, args.batch_size):
            idx = order[start : start + args.batch_size]
            z = latent_bank[idx].to(device)
            y = tokens[idx].to(device)
            opt.zero_grad()
            # `forward` returns one more position than there are tokens; the last is the
            # prediction for the token after the sequence, which has no target.
            logits = decoder(z, y)[:, :-1]
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size), y.reshape(-1), ignore_index=0
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
            opt.step()
            total += float(loss.detach().cpu())
            batches += 1
        print(
            f"[TEXT] epoch {epoch + 1}/{args.epochs} loss={total / max(batches, 1):.4f}"
        )

    if args.backbone:
        # The projection bundle, not the backbone: those weights are public and
        # carry their own licence, and writing them here would turn a ~10MB
        # artifact into a multi-GB one.
        from mulbio.models.qwen_text_decoder import (
            QwenLatentTextDecoder as _QwenDecoder,
        )
        from mulbio.models.qwen_text_decoder import save_qwen_note_decoder

        assert isinstance(decoder, _QwenDecoder)
        save_qwen_note_decoder(decoder, args.out)
        print(f"[TEXT] wrote {args.out} (projection only; backbone={args.backbone})")
        return 0

    assert isinstance(decoder, LatentTextDecoder)
    out = save_text_decoder(
        decoder,
        args.out,
        tokenizer_id,
        make_provenance(
            "tier3_real", cohorts=cohorts, n_subjects=n, detail="note decoder"
        ),
    )
    decoder.eval()
    sample = detokenize(
        decoder.generate(latent_bank[:1].to(device), temperature=0.0)[0], tokenizer_id
    )
    print(f"[TEXT] Wrote {out}")
    print(f"[TEXT] Sample from the first subject's latent: {sample[:200]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
