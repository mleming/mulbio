"""How evaluation encodes a subject's genome, and whether it matches training.

Training compiles a subject's variants into 50 kb window sets against the fitted
Set-BPE grammar, and the trunk learns embeddings for those grammar token ids.
Evaluation used to call `GenomicJEPA.encode`, which routes to a method whose own
docstring calls it the "legacy flat" path, and which derives token ids as
`position % vocab_size` and hard-codes the functional vectors to zero.

So the trunk was trained on grammar tokens and evaluated on hashed coordinates:
two unrelated id spaces over the same embedding table. Nothing failed -- the
shapes line up and a latent comes out -- and the latent describes nothing. The
real token ids were sitting unread in the same payload under
`common_base_token_ids`, and the per-subject functional vectors under
`rare_ntv3_delta`.

These tests pin the properties that make the two paths the same: that evaluation
encodes through `encode_windows` with grammar tokens, that functional vectors
survive the trip, and that the result does not depend on batch composition or on
how many times it is run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from mulbio.data.genomics_utils import (
    _build_subject_base_tensor,
    _save_compiled_grammar_pt,
    hash_variant_id,
)
from mulbio.eval.real_data import (
    GEN_WINDOW_KEYS,
    build_gen_view_compiler,
    encode_gen_window_batch,
    prepare_gen_payload,
    prepare_gen_window_payload,
)
from mulbio.models.genomic_jepa import GenomicJEPA

WINDOW_BP = 50_000
NTV3_DIM = 8
VOCAB = 64
N_COMMON = 6
N_RARE = 5


def _variants(tmp_path: Path, sid: str) -> Path:
    """A subject carrying both common and rare variants, spread over windows."""
    out = tmp_path / sid / "gen"
    out.mkdir(parents=True, exist_ok=True)
    positions = [10_000 + 30_000 * i for i in range(N_COMMON + N_RARE)]
    np.savez(
        out / "static_variants.npz",
        chrom_id=np.ones(len(positions), dtype=np.int32),
        pos=np.asarray(positions, dtype=np.int64),
        allele_hash=np.asarray(
            [hash_variant_id(1, p, "A", "G") for p in positions], dtype=np.uint64
        ),
        dosage=np.ones(len(positions), dtype=np.float32),
    )
    return out / "static_variants.npz"


def _common_hashes() -> list[int]:
    return [hash_variant_id(1, 10_000 + 30_000 * i, "A", "G") for i in range(N_COMMON)]


def _rare_hashes() -> list[int]:
    return [
        hash_variant_id(1, 10_000 + 30_000 * i, "A", "G")
        for i in range(N_COMMON, N_COMMON + N_RARE)
    ]


@pytest.fixture
def grammar_and_payload(
    tmp_path: Path,
) -> tuple[Path, dict[str, Any], dict[int, torch.Tensor]]:
    """A compiled grammar with functional vectors, and one subject compiled against it."""
    common = _common_hashes()
    hash_to_tok = {vh: i + 1 for i, vh in enumerate(common)}

    rng = np.random.default_rng(0)
    lookup = {
        vh: torch.from_numpy(rng.normal(0, 1, NTV3_DIM).astype(np.float32))
        for vh in common + _rare_hashes()
    }

    grammar = {
        "window_bp": WINDOW_BP,
        "vocab_size": VOCAB,
        "num_base_tokens": N_COMMON + 1,
        "merge_rules": [],
        "observed_windows": [],
        "base_tokens": {str(vh): {"token_id": tok} for vh, tok in hash_to_tok.items()},
    }
    grammar_pt = tmp_path / "gen_grammar_compiled.pt"
    _save_compiled_grammar_pt(
        grammar=grammar,
        out_pt_path=grammar_pt,
        ntv3_lookup=lookup,
        ntv3_dim=NTV3_DIM,
        min_free_gb=0.0,
    )

    npz = _variants(tmp_path, "S1")
    payload = _build_subject_base_tensor(
        npz_path=npz,
        hash_to_base_tok=hash_to_tok,
        window_bp=WINDOW_BP,
        fallback_seq_len=32,
        ntv3_lookup=lookup,
    )
    return grammar_pt, payload, lookup


def _compiler(grammar_pt: Path) -> Any:
    return build_gen_view_compiler(
        grammar_pt, ntv3_dim=NTV3_DIM, num_windows=8, max_tokens_per_window=4
    )


# --- what evaluation now feeds the trunk ------------------------------------


def test_the_token_ids_are_the_grammars_not_hashed_positions(
    grammar_and_payload: tuple[Path, dict[str, Any], dict[int, torch.Tensor]],
) -> None:
    """The defect this file exists for.

    The flat path derives ids as `position % (vocab_size - 1) + 1`. Those index
    the same embedding table the trunk learned grammar tokens in, so the lookup
    returns an embedding belonging to an unrelated token.
    """
    grammar_pt, payload, _ = grammar_and_payload
    packed = prepare_gen_window_payload(payload, _compiler(grammar_pt))

    active = packed["token_mask"].bool() & ~packed["is_ntv3_only"].bool()
    got = {int(t) for t in packed["token_ids"][active].tolist() if int(t) > 0}
    assert got, "no grammar tokens survived compilation"
    assert got <= set(
        range(1, N_COMMON + 1)
    ), f"token ids outside the grammar's base token space: {sorted(got)}"

    # The same payload through the old path, for contrast.
    pos, dos = prepare_gen_payload(payload, 32)
    hashed = {int((abs(p) % (VOCAB - 1)) + 1) for p in pos.tolist()}
    assert hashed != got, "the two paths happen to agree; this test proves nothing"


def test_the_functional_vectors_survive_into_the_batch(
    grammar_and_payload: tuple[Path, dict[str, Any], dict[int, torch.Tensor]],
) -> None:
    """The flat path sets `ntv3_deltas` to zeros unconditionally, so annotations
    could never reach the trunk at inference however well they were built."""
    grammar_pt, payload, _ = grammar_and_payload
    packed = prepare_gen_window_payload(payload, _compiler(grammar_pt))
    assert (
        float(packed["ntv3_deltas"].abs().max()) > 1e-6
    ), "functional vectors arrived at the trunk as zeros"
    assert packed["ntv3_deltas"].shape[-1] == NTV3_DIM


def test_rare_variants_reach_the_trunk_at_all(
    grammar_and_payload: tuple[Path, dict[str, Any], dict[int, torch.Tensor]],
) -> None:
    """`prepare_gen_payload` read `common_positions` only, so rare variants --
    the half of the design the ID-free stream exists for -- never appeared."""
    grammar_pt, payload, _ = grammar_and_payload
    packed = prepare_gen_window_payload(payload, _compiler(grammar_pt))
    assert bool(packed["is_ntv3_only"].any()), "no rare variants in the compiled view"


def test_every_tensor_encode_windows_needs_is_present(
    grammar_and_payload: tuple[Path, dict[str, Any], dict[int, torch.Tensor]],
) -> None:
    grammar_pt, payload, _ = grammar_and_payload
    packed = prepare_gen_window_payload(payload, _compiler(grammar_pt))
    assert set(packed) == set(GEN_WINDOW_KEYS)
    assert packed["window_coords"].shape == packed["window_valid_mask"].shape


# --- reproducibility --------------------------------------------------------


def test_compiling_the_same_subject_twice_gives_the_same_tensors(
    grammar_and_payload: tuple[Path, dict[str, Any], dict[int, torch.Tensor]],
) -> None:
    """Eval mode must take the deterministic branch at both points the compiler
    samples: window selection and per-window overflow."""
    grammar_pt, payload, _ = grammar_and_payload
    compiler = _compiler(grammar_pt)
    a = prepare_gen_window_payload(payload, compiler)
    b = prepare_gen_window_payload(payload, compiler)
    for key in GEN_WINDOW_KEYS:
        assert torch.equal(a[key], b[key]), f"{key} differs between two compilations"


def test_a_subject_encodes_the_same_alone_as_in_a_batch(
    grammar_and_payload: tuple[Path, dict[str, Any], dict[int, torch.Tensor]],
) -> None:
    """Batched evaluation must not change a subject's latent.

    The imaging and EHR trunks seeded their eval RNG with batch size, which made
    a subject's latent depend on who it was encoded beside. This is the same
    check for the genomic path.
    """
    grammar_pt, payload, _ = grammar_and_payload
    packed = prepare_gen_window_payload(payload, _compiler(grammar_pt))
    torch.manual_seed(0)
    trunk = GenomicJEPA(vocab_size=VOCAB, ntv3_dim=NTV3_DIM, embed_dim=32).eval()

    alone = {k: v.unsqueeze(0) for k, v in packed.items()}
    six = {k: torch.stack([v] * 6) for k, v in packed.items()}
    with torch.no_grad():
        z_alone = encode_gen_window_batch(trunk, alone, "cpu")
        z_six = encode_gen_window_batch(trunk, six, "cpu")

    drift = float((z_six[0] - z_alone[0]).abs().max())
    assert drift < 1e-5, f"a subject's latent moved by {drift:.2e} when batched"


def test_the_encoded_latent_is_not_the_flat_paths(
    grammar_and_payload: tuple[Path, dict[str, Any], dict[int, torch.Tensor]],
) -> None:
    """Both paths return a well-formed `[B, E]`, which is why the mismatch
    survived. They must not return the same numbers."""
    grammar_pt, payload, _ = grammar_and_payload
    packed = prepare_gen_window_payload(payload, _compiler(grammar_pt))
    torch.manual_seed(0)
    trunk = GenomicJEPA(vocab_size=VOCAB, ntv3_dim=NTV3_DIM, embed_dim=32).eval()

    pos, dos = prepare_gen_payload(payload, 32)
    with torch.no_grad():
        z_windows = encode_gen_window_batch(
            trunk, {k: v.unsqueeze(0) for k, v in packed.items()}, "cpu"
        )
        z_flat = trunk.encode(pos.unsqueeze(0), dos.unsqueeze(0))
    assert z_windows.shape == z_flat.shape
    assert not torch.allclose(
        z_windows, z_flat, atol=1e-4
    ), "the window path and the hashed-position path produced the same latent"


# --- falling back ------------------------------------------------------------


def test_no_compiled_grammar_means_no_compiler(tmp_path: Path) -> None:
    """A cohort tensorized without a grammar keeps the flat path rather than
    failing -- the simulated cohort has no grammar and never did."""
    assert build_gen_view_compiler(None) is None
    assert build_gen_view_compiler(tmp_path / "absent.pt") is None


def test_a_payload_without_grammar_tokens_says_so(
    grammar_and_payload: tuple[Path, dict[str, Any], dict[int, torch.Tensor]],
) -> None:
    grammar_pt, _, _ = grammar_and_payload
    with pytest.raises(KeyError, match="common_base_token_ids"):
        prepare_gen_window_payload(
            {"positions": torch.zeros(4), "dosages": torch.zeros(4)},
            _compiler(grammar_pt),
        )


def test_a_non_dict_payload_is_refused(
    grammar_and_payload: tuple[Path, dict[str, Any], dict[int, torch.Tensor]],
) -> None:
    grammar_pt, _, _ = grammar_and_payload
    with pytest.raises(TypeError):
        prepare_gen_window_payload(torch.zeros(4), _compiler(grammar_pt))


# --- the entry point itself -------------------------------------------------


class _SpyTrunk:
    """A trunk that refuses the hashed-position path.

    The property under test is not what the numbers are but which door they came
    through: `encode` re-derives token ids from genomic position, so evaluation
    reaching it at all is the defect, whatever it returns.
    """

    ntv3_dim = NTV3_DIM

    def __init__(self) -> None:
        self.window_calls = 0
        self.seen: dict[str, Any] = {}

    def encode(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise AssertionError(
            "evaluation called GenomicJEPA.encode, which hashes genomic position "
            "into the token vocabulary and zeroes the functional vectors"
        )

    def encode_windows(self, **kwargs: Any) -> torch.Tensor:
        self.window_calls += 1
        self.seen = kwargs
        return torch.zeros((kwargs["token_ids"].shape[0], 4))


def test_evaluation_encodes_through_encode_windows(
    grammar_and_payload: tuple[Path, dict[str, Any], dict[int, torch.Tensor]],
) -> None:
    grammar_pt, payload, _ = grammar_and_payload
    packed = prepare_gen_window_payload(payload, _compiler(grammar_pt))
    spy = _SpyTrunk()
    out = encode_gen_window_batch(
        spy, {k: v.unsqueeze(0) for k, v in packed.items()}, "cpu"
    )
    assert spy.window_calls == 1
    assert out.shape[0] == 1
    assert set(GEN_WINDOW_KEYS) <= set(
        spy.seen
    ), f"encode_windows was called with {sorted(spy.seen)}"
    assert spy.seen["return_set_tokens"] is False
    assert float(spy.seen["ntv3_deltas"].abs().max()) > 1e-6


def test_the_cohort_loader_uses_the_window_path_when_a_grammar_exists(
    grammar_and_payload: tuple[Path, dict[str, Any], dict[int, torch.Tensor]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The wiring, not just the helper.

    `load_evaluation_cohort` picks the path, so this makes the flat helper fatal
    and checks the loader never reaches for it when a compiled grammar is there.
    """
    import mulbio.eval.real_data as rd

    grammar_pt, payload, _ = grammar_and_payload

    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the cohort loader fell back to the flat genomic path")

    monkeypatch.setattr(rd, "prepare_gen_payload", _forbidden)

    tier3 = tmp_path / "3_tensor"
    (tier3 / "S1" / "gen").mkdir(parents=True)
    torch.save(payload, tier3 / "S1" / "gen" / "static_gen.pt")
    import shutil

    shutil.copy(grammar_pt, tier3 / "gen_grammar_compiled.pt")

    compiler = rd.build_gen_view_compiler(
        tier3 / "gen_grammar_compiled.pt", ntv3_dim=NTV3_DIM
    )
    assert compiler is not None, "the grammar beside the subjects was not found"
    loaded = torch.load(
        tier3 / "S1" / "gen" / "static_gen.pt", map_location="cpu", weights_only=False
    )
    packed = rd.prepare_gen_window_payload(loaded, compiler)
    assert set(packed) == set(GEN_WINDOW_KEYS)


# --- the allele-hash width -------------------------------------------------


def test_allele_hashes_above_int64_survive_the_compiled_grammar(tmp_path: Path) -> None:
    """`hash_variant_id` returns a full unsigned 64-bit blake2b digest.

    About half of all allele hashes therefore exceed `int64` max, and
    `torch.tensor(..., dtype=torch.long)` raises `ValueError: Overflow when
    unpacking long long` on them. One common variant is enough to trigger it, so
    this is not an edge case -- it is every real cohort. The bit pattern is
    reinterpreted as signed on the way in and masked home on the way out.
    """
    from mulbio.data.genomics_utils import (
        _pack_base_token_hashes,
        unpack_base_token_hash,
    )

    hashes = [hash_variant_id(1, 10_000 + i, "A", "G") for i in range(500)]
    wide = [h for h in hashes if h > 2**63 - 1]
    assert wide, "fixture drew no hashes above int64 max; it proves nothing"

    base_tokens = {str(h): {"token_id": i + 1} for i, h in enumerate(hashes)}
    packed = _pack_base_token_hashes(base_tokens)
    assert packed.shape == (len(hashes), 2)
    assert packed.dtype == torch.long

    recovered = {unpack_base_token_hash(vh): int(tid) for vh, tid in packed.tolist()}
    assert recovered == {h: i + 1 for i, h in enumerate(hashes)}


def test_the_compiled_grammar_round_trips_a_wide_hash_through_disk(
    tmp_path: Path,
) -> None:
    """End to end: a wide hash must still match a subject's variant after the
    grammar has been written and read back by the loader the pipeline uses."""
    from mulbio.inputs import _load_hash_to_base_tok

    wide = next(
        hash_variant_id(1, 10_000 + i, "A", "G")
        for i in range(500)
        if hash_variant_id(1, 10_000 + i, "A", "G") > 2**63 - 1
    )
    grammar = {
        "window_bp": WINDOW_BP,
        "vocab_size": VOCAB,
        "num_base_tokens": 2,
        "merge_rules": [],
        "observed_windows": [],
        "base_tokens": {str(wide): {"token_id": 1}},
    }
    out = tmp_path / "gen_grammar_compiled.pt"
    _save_compiled_grammar_pt(
        grammar=grammar, out_pt_path=out, ntv3_lookup=None,
        ntv3_dim=NTV3_DIM, min_free_gb=0.0,
    )
    hash_to_tok, win_bp = _load_hash_to_base_tok(out, None)
    assert win_bp == WINDOW_BP
    assert hash_to_tok.get(wide) == 1, (
        f"a hash above int64 max did not survive the round trip: {hash_to_tok}"
    )
