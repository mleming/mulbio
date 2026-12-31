"""The step between a latent and a note.

`generate_notes` raised unconditionally because `build_pipeline` took a `note_decoder`
callable and nothing ever built one. `TextEmbeddingLatentCVAE` decodes a latent to a
text *embedding*, and an embedding is not text, so the gap was real.

The subtle failure these tests exist for is alignment. A decoder whose generation loop
is one position out of step with its training targets reaches a healthy-looking loss and
then emits every character twice -- `SSttaabbllee` for `Stable` -- which a test that only
checked "did it run" would pass.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mulbio.models.text_decoder import (
    BYTE_OFFSET,
    LatentTextDecoder,
    detokenize,
    load_note_decoder,
    make_note_decoder,
    save_text_decoder,
)
from mulbio.provenance import SimulatedCheckpointError, make_provenance

CPU = torch.device("cpu")
NOTES = [
    "Stable. Continue current therapy.",
    "Febrile overnight. Blood cultures sent.",
    "Discharged home in good condition.",
]


def _encode(text: str) -> torch.Tensor:
    """Exactly what the tensorizers' `_byte_encode` writes."""
    return torch.tensor(
        [1] + [b + BYTE_OFFSET for b in text.encode("utf-8")] + [2], dtype=torch.long
    )


def _trained_decoder(steps: int = 400) -> tuple[LatentTextDecoder, torch.Tensor]:
    """Three notes, three one-hot latents: enough to pin the mapping, fast to fit."""
    torch.manual_seed(0)
    latents = torch.eye(3, 32)
    seqs = [_encode(n) for n in NOTES]
    width = max(int(s.numel()) for s in seqs)
    tokens = torch.zeros(3, width, dtype=torch.long)
    for i, s in enumerate(seqs):
        tokens[i, : s.numel()] = s
    ages = torch.tensor([70.0, 74.0, 81.0])

    decoder = LatentTextDecoder(
        latent_dim=32, vocab_size=260, embed_dim=128, num_heads=4, depth=3, max_len=128
    )
    opt = torch.optim.AdamW(decoder.parameters(), lr=3e-3)
    decoder.train()
    for _ in range(steps):
        opt.zero_grad()
        logits = decoder(latents, tokens, ages)[:, :-1]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 260), tokens.reshape(-1), ignore_index=0
        )
        loss.backward()
        opt.step()
    decoder.eval()
    return decoder, latents


# ------------------------------------------------------------------ detokenization


@pytest.mark.parametrize(
    "text", ["Patient is a 74 y/o male with CHF.", "Na 138, K 4.1, Cr 1.2.", ""]
)
def test_byte_tokens_round_trip(text: str) -> None:
    assert detokenize(_encode(text), "utf8-byte-v1") == text


def test_detokenize_stops_at_eos() -> None:
    ids = torch.cat([_encode("Stable."), _encode(" ignored tail")])
    assert detokenize(ids, "utf8-byte-v1") == "Stable."


def test_an_unknown_tokenizer_is_refused_rather_than_guessed() -> None:
    """Decoding under the wrong tokenizer yields fluent nonsense, not an error."""
    with pytest.raises(ValueError, match="tokenizer"):
        detokenize(_encode("x"), "bert-base-uncased")


# -------------------------------------------------------------------- alignment


def test_forward_returns_one_position_more_than_there_are_tokens() -> None:
    """`logits[:, :-1]` trains, `logits[:, -1]` generates; both need that extra slot."""
    decoder = LatentTextDecoder(
        latent_dim=16, vocab_size=260, embed_dim=32, num_heads=4, depth=2
    )
    tokens = torch.randint(4, 200, (2, 11))
    assert decoder(torch.randn(2, 16), tokens).shape == (2, 12, 260)


def test_generation_agrees_with_teacher_forced_argmax() -> None:
    """The alignment invariant, and the real guard against the off-by-one.

    Greedy generation picks the argmax at each step, so teacher-forcing its own output
    back through `forward` must reproduce exactly those tokens. Seeding generation with
    BOS while the training target also began with BOS put the loop one position behind,
    and the decoder emitted `SSttaabbllee` for `Stable` at a loss of 0.059 -- a healthy
    loss curve cannot see it.

    Asserted on an untrained model, because the property holds for any weights. The
    earlier version of this test asserted the exact note instead, which tested how far
    a 400-step fit converges; that depends on the torch build, so it passed on 3.11 and
    failed on 3.10 and 3.12.
    """
    torch.manual_seed(0)
    decoder = LatentTextDecoder(
        latent_dim=16, vocab_size=260, embed_dim=64, num_heads=4, depth=2, max_len=64
    )
    decoder.eval()
    latent = torch.randn(1, 16)

    generated = decoder.generate(latent, 70.0, max_new_tokens=20, temperature=0.0)
    with torch.no_grad():
        logits = decoder(latent, generated, torch.tensor([70.0]))
    assert logits.shape[1] == generated.shape[1] + 1, "forward lost its next-token slot"
    assert torch.equal(generated, logits[:, :-1].argmax(dim=-1)), (
        "greedy generation disagrees with teacher-forcing its own output, so the two "
        "paths are reading different positions"
    )


def test_generation_is_not_character_doubled() -> None:
    """The visible signature of the same bug, without needing full convergence.

    Under the off-by-one every character came out twice, so the first two were
    identical. Getting the first character right is all the training this needs, which
    happens on every platform.
    """
    decoder, latents = _trained_decoder(steps=200)
    note = make_note_decoder(decoder, "utf8-byte-v1", temperature=0.0)(latents[0], 70.0)
    assert len(note) >= 2, f"nothing was generated: {note!r}"
    assert note[:2] != NOTES[0][0] * 2, f"output is character-doubled: {note!r}"


def test_each_latent_writes_its_own_note() -> None:
    """The mapping is learned: each output matches its own note better than the others.

    Deliberately relative rather than an exact-string match. How far a 400-step fit on
    three examples converges depends on the torch build, so asserting the exact note
    tested the platform; asserting that the right note is the closest tests that the
    latent is being read.
    """

    def shared_prefix(a: str, b: str) -> int:
        n = 0
        for x, y in zip(a, b, strict=False):
            if x != y:
                break
            n += 1
        return n

    decoder, latents = _trained_decoder()
    decode = make_note_decoder(decoder, "utf8-byte-v1", temperature=0.0)
    for i, age in enumerate((70.0, 74.0, 81.0)):
        produced = decode(latents[i], age).strip()
        scores = [shared_prefix(produced, note) for note in NOTES]
        assert scores[i] == max(
            scores
        ), f"latent {i} produced {produced!r}, which matches another note at least as well"
        assert scores[i] >= 8, f"latent {i} learned almost nothing: {produced!r}"


def test_generate_is_deterministic_at_zero_temperature() -> None:
    decoder, latents = _trained_decoder(steps=120)
    first = decoder.generate(latents[:1], 70.0, temperature=0.0)
    second = decoder.generate(latents[:1], 70.0, temperature=0.0)
    assert torch.equal(first, second)


def test_a_sequence_longer_than_max_len_is_refused() -> None:
    decoder = LatentTextDecoder(
        latent_dim=16, vocab_size=260, embed_dim=32, num_heads=4, depth=2, max_len=8
    )
    with pytest.raises(ValueError, match="max_len"):
        decoder(torch.randn(1, 16), torch.randint(4, 200, (1, 20)))


# ----------------------------------------------------------------- save and load


def test_a_decoder_round_trips_through_a_checkpoint(tmp_path: Path) -> None:
    decoder, latents = _trained_decoder(steps=200)
    path = save_text_decoder(
        decoder,
        tmp_path / "note_decoder.pt",
        "utf8-byte-v1",
        make_provenance("tier3_real", cohorts={"mimic_iv": 3}, n_subjects=3),
    )
    before = make_note_decoder(decoder, "utf8-byte-v1", temperature=0.0)(
        latents[0], 70.0
    )
    after = load_note_decoder(path, device=CPU, temperature=0.0)(latents[0], 70.0)
    assert before == after


def test_a_decoder_trained_on_simulated_text_is_refused(tmp_path: Path) -> None:
    """It writes fluent clinical prose either way; nothing downstream could tell."""
    decoder, _ = _trained_decoder(steps=20)
    path = save_text_decoder(
        decoder, tmp_path / "sim.pt", "utf8-byte-v1", make_provenance("simulated")
    )
    with pytest.raises(SimulatedCheckpointError, match="simulated"):
        load_note_decoder(path, device=CPU)
    assert load_note_decoder(path, device=CPU, allow_simulated=True) is not None


def test_the_tokenizer_id_travels_with_the_weights(tmp_path: Path) -> None:
    """A decoder is only meaningful against the id space it was trained on."""
    decoder, _ = _trained_decoder(steps=20)
    path = save_text_decoder(decoder, tmp_path / "d.pt", "utf8-byte-v1", None)
    assert (
        torch.load(path, map_location="cpu", weights_only=False)["tokenizer_id"]
        == "utf8-byte-v1"
    )


# ------------------------------------------------------------------- the pipeline


def test_generate_notes_says_what_to_do_when_no_decoder_is_loaded() -> None:
    from mulbio.api import MulbioConfig, build_pipeline

    pipe = build_pipeline(MulbioConfig(device="cpu", latent_dim=32))
    with pytest.raises(RuntimeError, match="train_text_decoder"):
        pipe.generate_notes(out_age=74.0)


def test_generate_notes_works_once_one_is(tmp_path: Path) -> None:
    from mulbio.api import MulbioConfig, build_pipeline

    decoder, _ = _trained_decoder(steps=200)
    path = save_text_decoder(
        decoder, tmp_path / "d.pt", "utf8-byte-v1", make_provenance("tier3_real")
    )
    pipe = build_pipeline(
        MulbioConfig(device="cpu", latent_dim=32),
        note_decoder=load_note_decoder(path, device=CPU, temperature=0.0),
    )
    assert isinstance(pipe.generate_notes(out_age=74.0, seed=1), str)
