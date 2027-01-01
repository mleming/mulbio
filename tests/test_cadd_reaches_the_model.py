"""CADD has to survive the whole way from an annotation table to a latent.

The chain is long and every link is silent when it breaks:

    CADD table -> annotate_variants -> ntv3_deltas.pt ({allele_hash: vector})
               -> fit_window_set_grammar joins on allele_hash -> base_ntv3_deltas
               -> StochasticGenomicViewCompiler -> window `ntv3_deltas`
               -> GenomicJEPA.encode_windows

A break anywhere yields zero vectors, and a zero vector is not an error: the
trunk routes such a variant to a shared `rare` token, training converges, and
every variant lacking a learned id collapses onto one embedding. Measured on the
real embedder, the maximum pairwise distance across four distinct rare variants
was 0.000e+00 with zero deltas against 1.112 with real ones.

So these do not check that the wiring exists. They check that changing a CADD
value changes the latent -- on the training path, the Tier-3 evaluation path and
the ad-hoc inference path in `mulbio.inputs`, which have silently disagreed
before.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mulbio.data.genomic_views import (
    GenomicWindowViewConfig,
    StochasticGenomicViewCompiler,
)
from mulbio.data.genomics_utils import (
    _pack_base_token_hashes,
    _save_compiled_grammar_pt,
    hash_variant_id,
    unpack_base_token_hash,
)
from mulbio.eval.real_data import (
    build_gen_view_compiler,
    encode_gen_window_batch,
    prepare_gen_window_payload,
)
from mulbio.models.genomic_jepa import GenomicJEPA

K_DIM, VOCAB, N_WIN, M_TOK = 4, 64, 4, 4


def _grammar(path: Path, *, scale: float = 1.0, annotated: bool = True) -> Path:
    """A compiled grammar carrying functional vectors scaled by `scale`."""
    table = torch.arange(VOCAB * K_DIM, dtype=torch.float32).reshape(VOCAB, K_DIM)
    torch.save(
        {
            "vocab_size": VOCAB,
            "has_ntv3": annotated,
            "ntv3_dim": K_DIM,
            "merge_rules": torch.zeros((0, 5), dtype=torch.long),
            "base_ntv3_deltas": table / float(VOCAB * K_DIM) * scale,
        },
        path,
    )
    return path


def _subject() -> dict[str, torch.Tensor]:
    return {
        "common_window_ids": torch.tensor([0, 0, 1, 1], dtype=torch.long),
        "common_positions": torch.tensor([100, 200, 300, 400], dtype=torch.long),
        "common_base_token_ids": torch.tensor([3, 7, 11, 15], dtype=torch.long),
        "common_dosages": torch.tensor([1.0, 2.0, 1.0, 2.0]),
    }


def _cfg() -> GenomicWindowViewConfig:
    return GenomicWindowViewConfig(num_windows=N_WIN, max_tokens_per_window=M_TOK, ntv3_dim=K_DIM)


def _model() -> GenomicJEPA:
    torch.manual_seed(0)
    return GenomicJEPA(
        embed_dim=32,
        block_size=M_TOK,
        ntv3_dim=K_DIM,
        vocab_size=VOCAB,
        num_heads=2,
        depth=1,
    ).eval()


# --- the compiler both trained paths share ---------------------------------


def test_annotation_reaches_the_compiled_window(tmp_path: Path) -> None:
    comp = StochasticGenomicViewCompiler(
        _grammar(tmp_path / "g.pt", annotated=True), _cfg(), is_train=False
    )
    out = comp.compile_subject_payload(_subject())
    assert out["student_ntv3_deltas"].abs().max() > 0, (
        "the compiled window carries no functional vectors despite an annotated "
        "grammar, so every ID-free variant is indistinguishable"
    )


def test_an_unannotated_grammar_yields_zero_vectors(tmp_path: Path) -> None:
    """The negative control: the state the annotation exists to avoid."""
    comp = StochasticGenomicViewCompiler(
        _grammar(tmp_path / "g.pt", annotated=False), _cfg(), is_train=False
    )
    out = comp.compile_subject_payload(_subject())
    assert out["student_ntv3_deltas"].abs().max() == 0


# --- the paths, and their agreement ----------------------------------------


def _encode_training(model: GenomicJEPA, view: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        return model.encode_windows(
            window_coords=torch.arange(N_WIN, dtype=torch.float32).unsqueeze(0),
            window_valid_mask=torch.ones(1, N_WIN, dtype=torch.bool),
            token_ids=view["student_token_ids"].unsqueeze(0),
            dosages=view["student_dosages"].unsqueeze(0),
            ntv3_deltas=view["student_ntv3_deltas"].unsqueeze(0),
            is_ntv3_only=view["student_is_ntv3_only"].unsqueeze(0),
            token_mask=view["student_token_mask"].unsqueeze(0),
        )


def _encode_inference(model: GenomicJEPA, grammar_pt: Path) -> torch.Tensor:
    comp = build_gen_view_compiler(
        grammar_pt, ntv3_dim=K_DIM, num_windows=N_WIN, max_tokens_per_window=M_TOK
    )
    packed = prepare_gen_window_payload(_subject(), comp)
    batched = {k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in packed.items()}
    with torch.no_grad():
        return encode_gen_window_batch(model, batched, torch.device("cpu"))


def test_a_changed_cadd_value_changes_the_training_latent(tmp_path: Path) -> None:
    """If this passes with the chain broken, the latent ignores annotation."""
    model = _model()
    z_a = _encode_training(
        model,
        StochasticGenomicViewCompiler(
            _grammar(tmp_path / "a.pt", scale=1.0), _cfg(), is_train=False
        ).compile_subject_payload(_subject()),
    )
    z_b = _encode_training(
        model,
        StochasticGenomicViewCompiler(
            _grammar(tmp_path / "b.pt", scale=3.0), _cfg(), is_train=False
        ).compile_subject_payload(_subject()),
    )
    assert (z_a - z_b).norm() > 1e-6, (
        "the same variants with different CADD scores produced the same training "
        "latent, so the functional stream carries nothing"
    )


def test_a_changed_cadd_value_changes_the_inference_latent(tmp_path: Path) -> None:
    """The path that was silently broken before: eval used to hash positions into
    token ids and hard-code the functional vectors to zeros."""
    model = _model()
    z_a = _encode_inference(model, _grammar(tmp_path / "a.pt", scale=1.0))
    z_b = _encode_inference(model, _grammar(tmp_path / "b.pt", scale=3.0))
    assert (z_a - z_b).norm() > 1e-6, (
        "CADD does not influence the inference latent; evaluation is not seeing what training saw"
    )


def test_training_and_inference_compile_identical_vectors(tmp_path: Path) -> None:
    """The decisive agreement check. A train/eval mismatch here is invisible --
    both produce plausible latents, and only the metrics look inexplicably poor.
    """
    grammar_pt = _grammar(tmp_path / "g.pt", scale=1.0)
    train_view = StochasticGenomicViewCompiler(
        grammar_pt, _cfg(), is_train=False
    ).compile_subject_payload(_subject())
    comp = build_gen_view_compiler(
        grammar_pt, ntv3_dim=K_DIM, num_windows=N_WIN, max_tokens_per_window=M_TOK
    )
    eval_packed = prepare_gen_window_payload(_subject(), comp)
    assert torch.equal(train_view["student_ntv3_deltas"], eval_packed["ntv3_deltas"]), (
        "the training compiler and the eval path disagree on the functional vectors"
    )


# --- the allele-hash join --------------------------------------------------


def _grammar_dict(hashes: list[int]) -> dict[str, object]:
    return {
        "window_bp": 50_000,
        "vocab_size": VOCAB,
        "num_base_tokens": len(hashes) + 1,
        "observed_windows": [0, 1],
        "merge_rules_list": [],
        "base_tokens": {str(h): {"token_id": i + 1} for i, h in enumerate(hashes)},
    }


def test_the_join_lands_each_vector_on_its_own_token(tmp_path: Path) -> None:
    hashes = [hash_variant_id("1", 100 + i, "A", "G") for i in range(4)]
    lookup = {h: torch.full((K_DIM,), 0.25 * (i + 1)) for i, h in enumerate(hashes)}
    out = tmp_path / "g.pt"
    _save_compiled_grammar_pt(_grammar_dict(hashes), out, lookup, K_DIM, 1.0)
    bundle = torch.load(out, weights_only=True)
    assert bundle["has_ntv3"] is True
    for i in range(4):
        row = bundle["base_ntv3_deltas"][i + 1].float()
        assert torch.allclose(row, torch.full((K_DIM,), 0.25 * (i + 1)), atol=1e-3), (
            f"token {i + 1} carries {row.tolist()}, not its own variant's vector"
        )
    assert bundle["base_ntv3_deltas"][0].abs().sum() == 0, "padding token got a vector"


def test_a_lookup_that_matches_nothing_is_refused(tmp_path: Path) -> None:
    """A `ntv3_deltas.pt` from another cohort has perfectly good contents and
    simply shares no allele hashes. Before this guard it produced
    `has_ntv3=False` and an all-zero table, with nothing raised."""
    hashes = [hash_variant_id("1", 100 + i, "A", "G") for i in range(4)]
    foreign = {h + 1: torch.ones(K_DIM) for h in hashes}
    with pytest.raises(ValueError, match="matched none") as excinfo:
        _save_compiled_grammar_pt(_grammar_dict(hashes), tmp_path / "g.pt", foreign, K_DIM, 1.0)
    assert "annotate_variants" in str(excinfo.value), "the error omits the remedy"


def test_a_thin_join_warns_without_failing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Partial overlap is legitimate -- not every variant has an annotation -- so
    a low rate warns rather than raising."""
    hashes = [hash_variant_id("1", 100 + i, "A", "G") for i in range(100)]
    _save_compiled_grammar_pt(
        _grammar_dict(hashes), tmp_path / "g.pt", {hashes[0]: torch.ones(K_DIM)}, K_DIM, 1.0
    )
    err = capsys.readouterr().err
    assert "matched only" in err, f"no warning was printed: {err!r}"


def test_the_hash_round_trip_survives_the_int64_boundary() -> None:
    """Allele hashes are unsigned 64-bit and about half exceed int64 max, so the
    join depends on the pack/unpack pair being exact. An earlier version
    overflowed and would have crashed tensorize on any real cohort."""
    hashes = [hash_variant_id("1", 1000 + i, "A", "G") for i in range(2000)]
    over = sum(1 for h in hashes if h > 2**63 - 1)
    assert over > 100, f"only {over} hashes exceed int64 max; fixture too weak"
    packed = _pack_base_token_hashes({str(h): {"token_id": i + 1} for i, h in enumerate(hashes)})
    recovered = [unpack_base_token_hash(int(packed[r, 0])) for r in range(packed.shape[0])]
    assert recovered == hashes, "the hash round-trip lost values past the int64 boundary"


def test_float16_storage_keeps_values_above_the_presence_threshold() -> None:
    """`base_ntv3_deltas` is stored float16 while the trunk tests
    `deltas.abs().amax() > 1e-6` for presence. The two have to be compatible or a
    small standardized feature reads as "never looked up"."""
    kept = torch.tensor([1e-3, 1e-4, 1e-5, 1e-6], dtype=torch.float16).float()
    assert bool((kept.abs() > 1e-6).all()), (
        "float16 storage rounds a value at the presence threshold to zero"
    )


# --- the ad-hoc inference path ---------------------------------------------


def test_offline_is_honoured_by_the_rare_variant_resolver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`read_genomics(offline=True)` must not reach the network.

    The rare-variant resolver fetches a per-chromosome CADD shard from the Hub
    when nothing local covers a variant. `offline` reached `ensure_cadd_table`
    but was never threaded down to here, so an explicit offline request was
    silently violated -- which matters on an air-gapped machine and on any run
    whose reproducibility depends on not re-resolving scores.
    """
    from mulbio import inputs

    monkeypatch.setenv("MULBIO_CADD_CACHE_DIR", str(tmp_path / "empty"))
    seen: list[object] = []

    def _fake(chrom: object, spec: str = "hf", **kw: object) -> object:
        seen.append(kw.get("local_files_only", "<not passed>"))
        raise RuntimeError("network unavailable")

    monkeypatch.setattr("mulbio.hub.download_cadd_chrom_from_hf", _fake)
    rare = [(hash_variant_id("1", 1000 + i, "A", "G"), 1, 1000 + i, "A", "G") for i in range(3)]

    inputs._resolve_rare_cadd_vectors(
        rare, deltas_pt=None, cadd_path=None, ntv3_dim=K_DIM, offline=True
    )
    assert seen, "the resolver never attempted a shard fetch; fixture is not exercising it"
    assert seen[0] is True, (
        f"offline=True passed local_files_only={seen[0]!r}; the resolver will hit "
        "the network despite an explicit offline request"
    )


def test_precomputed_deltas_are_preferred_over_any_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cohort that ran `annotate_variants` should never re-resolve its scores;
    doing so would make the vectors depend on whatever the Hub holds today."""
    from mulbio import inputs

    monkeypatch.setenv("MULBIO_CADD_CACHE_DIR", str(tmp_path / "empty"))
    called: list[int] = []
    monkeypatch.setattr(
        "mulbio.hub.download_cadd_chrom_from_hf",
        lambda *a, **k: called.append(1) or (_ for _ in ()).throw(RuntimeError("no")),
    )

    hashes = [hash_variant_id("1", 1000 + i, "A", "G") for i in range(3)]
    deltas = tmp_path / "ntv3_deltas.pt"
    torch.save({h: torch.full((K_DIM,), 0.5) for h in hashes}, deltas)
    rare = [(h, 1, 1000 + i, "A", "G") for i, h in enumerate(hashes)]

    out = inputs._resolve_rare_cadd_vectors(rare, deltas_pt=deltas, cadd_path=None, ntv3_dim=K_DIM)
    assert out is not None and out.abs().max() > 0, "precomputed vectors were not used"
    assert not called, "a fetch was attempted despite every variant being precomputed"
