"""A days-long genomics pass must survive being interrupted.

A full 1000 Genomes preprocess is roughly 96M sites at the ~405 sites/s the
pipeline logs, so about 2.7 days. It died at VCF 5 of 24 on a corrupt chr13
after five hours, and every run started again from VCF 1 because
`HashBinaryCallSpiller.__init__` wiped the spill directory and the shard
directory went with it.

The state was always durable: calls are fixed-width records appended to one
`.bin` per bucket. What was missing was a record of where each bucket stood when
a VCF last finished, so a restart could drop the partial tail of the VCF that
was interrupted and carry on from the next one.

The property that matters is not that resume runs, but that it lands in exactly
the state an uninterrupted run would have reached. These tests compare the two
byte for byte.

Not covered here: a real end-to-end pass over VCF files, which needs cyvcf2.
These exercise the spiller and the checkpoint directly.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from mulbio.data.genomics_utils import (
    _CHECKPOINT_NAME,
    HashBinaryCallSpiller,
    _load_resume_state,
    _resume_fingerprint,
    _write_resume_state,
)

BUCKETS = 8

# Three stand-in source VCFs, each contributing calls for the same subjects.
SOURCES: dict[int, list[tuple[int, int, int, int, int]]] = {
    0: [(i, 1, 100 + i, 9000 + i, 1) for i in range(40)],
    1: [(i, 2, 200 + i, 8000 + i, 2) for i in range(40)],
    2: [(i, 3, 300 + i, 7000 + i, 1) for i in range(40)],
}


def _digest(spill_dir: Path) -> str:
    """Content of every bucket, order-independent of the filesystem."""
    h = hashlib.sha256()
    for path in sorted(spill_dir.glob("calls_*.bin")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def _write_sources(spiller: HashBinaryCallSpiller, indices: list[int]) -> None:
    for i in indices:
        for call in SOURCES[i]:
            spiller.write_call(*call)


# --- the property the whole feature rests on -------------------------------


def test_a_resumed_run_matches_an_uninterrupted_one(tmp_path: Path) -> None:
    """Byte-identical, not merely "complete". A resumed run that duplicated or
    dropped calls would still produce a plausible cohort."""
    straight = tmp_path / "straight"
    sp = HashBinaryCallSpiller(straight, num_buckets=BUCKETS)
    _write_sources(sp, [0, 1, 2])
    sp.close_all()
    expected = _digest(straight)

    interrupted = tmp_path / "interrupted"
    sp = HashBinaryCallSpiller(interrupted, num_buckets=BUCKETS)
    _write_sources(sp, [0, 1])
    checkpoint = sp.bucket_sizes()  # source 1 finished
    for call in SOURCES[2][:17]:  # and then it died part-way through source 2
        sp.write_call(*call)
    sp.close_all()
    assert _digest(interrupted) != expected, "fixture did not actually interrupt"

    resumed = HashBinaryCallSpiller(interrupted, num_buckets=BUCKETS, resume=True)
    resumed.truncate_to(checkpoint)
    _write_sources(resumed, [2])
    resumed.close_all()
    assert _digest(interrupted) == expected


def test_the_partial_tail_is_what_gets_dropped(tmp_path: Path) -> None:
    spill = tmp_path / "spill"
    sp = HashBinaryCallSpiller(spill, num_buckets=BUCKETS)
    _write_sources(sp, [0])
    checkpoint = sp.bucket_sizes()
    before = sum(checkpoint.values())
    for call in SOURCES[1][:20]:
        sp.write_call(*call)
    sp.close_all()
    after = sum(p.stat().st_size for p in spill.glob("calls_*.bin"))
    assert after > before

    sp2 = HashBinaryCallSpiller(spill, num_buckets=BUCKETS, resume=True)
    dropped = sp2.truncate_to(checkpoint)
    assert dropped == after - before
    assert sp2.bucket_sizes() == checkpoint


def test_resume_false_still_starts_clean(tmp_path: Path) -> None:
    """The default has to stay destructive, or `--overwrite` silently appends to
    a previous run."""
    spill = tmp_path / "spill"
    sp = HashBinaryCallSpiller(spill, num_buckets=BUCKETS)
    _write_sources(sp, [0])
    sp.close_all()
    assert any(p.stat().st_size for p in spill.glob("calls_*.bin"))

    fresh = HashBinaryCallSpiller(spill, num_buckets=BUCKETS)
    assert all(v == 0 for v in fresh.bucket_sizes().values())


def test_replaying_without_truncating_would_duplicate(tmp_path: Path) -> None:
    """Why `truncate_to` is not optional: this is the state a naive resume
    reaches, and it is a cohort with duplicated calls that still loads."""
    spill = tmp_path / "spill"
    sp = HashBinaryCallSpiller(spill, num_buckets=BUCKETS)
    _write_sources(sp, [0])
    checkpoint = sp.bucket_sizes()
    for call in SOURCES[1][:20]:
        sp.write_call(*call)
    sp.close_all()

    naive = HashBinaryCallSpiller(spill, num_buckets=BUCKETS, resume=True)
    _write_sources(naive, [1])  # replay, no truncate
    naive.close_all()
    naive_total = sum(naive.bucket_sizes().values())

    correct_dir = tmp_path / "correct"
    ok = HashBinaryCallSpiller(correct_dir, num_buckets=BUCKETS)
    _write_sources(ok, [0, 1])
    ok.close_all()
    assert naive_total > sum(ok.bucket_sizes().values()), (
        "fixture failed: the naive replay should have duplicated records"
    )
    assert checkpoint  # the checkpoint is what makes the correct path possible


# --- the checkpoint --------------------------------------------------------


def _fp(subjects: list[str], buckets: int = BUCKETS, sources: tuple[str, ...] = ("a", "b")) -> str:
    class _S:
        def __init__(self, name: str) -> None:
            self.display_name = name

    return _resume_fingerprint([_S(n) for n in sources], subjects, buckets)


def test_a_checkpoint_round_trips(tmp_path: Path) -> None:
    fp = _fp(["s1", "s2"])
    _write_resume_state(tmp_path, fp, 3, {0: 120, 1: 240}, [tmp_path / "cat_0000.tsv.gz"])
    state = _load_resume_state(tmp_path, fp)
    assert state == (3, {0: 120, 1: 240})


@pytest.mark.parametrize(
    ("label", "changed"),
    [
        ("a different subject set", {"subjects": ["s1", "s3"]}),
        ("a different bucket count", {"buckets": 16}),
        ("a different source list", {"sources": ("a", "b", "c")}),
    ],
)
def test_a_changed_run_invalidates_the_checkpoint(
    label: str, changed: dict[str, object], tmp_path: Path
) -> None:
    """`sid_idx % num_buckets` decides which file a subject's calls live in, and
    `sid_idx` is a position in the subject list. Resuming across any of these
    would append calls under indices meaning something else -- two runs mixed
    into one cohort, with nothing to show for it."""
    original = _fp(["s1", "s2"])
    _write_resume_state(tmp_path, original, 2, {0: 64}, [])
    other = _fp(
        changed.get("subjects", ["s1", "s2"]),  # type: ignore[arg-type]
        changed.get("buckets", BUCKETS),  # type: ignore[arg-type]
        changed.get("sources", ("a", "b")),  # type: ignore[arg-type]
    )
    assert _load_resume_state(tmp_path, other) is None, f"{label} was accepted"


def test_an_absent_checkpoint_means_start_over(tmp_path: Path) -> None:
    assert _load_resume_state(tmp_path, _fp(["s1"])) is None


@pytest.mark.parametrize(
    "content",
    ["", "not json at all", "[]", '{"version": 999}', '{"version": 1}'],
)
def test_an_unusable_checkpoint_means_start_over(content: str, tmp_path: Path) -> None:
    """Every malformed case has to fall back to a clean run. Appending to state
    we cannot interpret is the one outcome worse than redoing the work."""
    (tmp_path / _CHECKPOINT_NAME).write_text(content, encoding="utf-8")
    assert _load_resume_state(tmp_path, _fp(["s1"])) is None


def test_the_checkpoint_is_written_atomically(tmp_path: Path) -> None:
    """A crash during the write must leave the previous checkpoint readable, not
    a truncated file that invalidates hours of work."""
    fp = _fp(["s1"])
    _write_resume_state(tmp_path, fp, 1, {0: 10}, [])
    first = _load_resume_state(tmp_path, fp)
    _write_resume_state(tmp_path, fp, 2, {0: 20}, [])
    assert first == (1, {0: 10})
    assert _load_resume_state(tmp_path, fp) == (2, {0: 20})
    assert not list(tmp_path.glob("*.tmp")), "a temporary file was left behind"


def test_the_checkpoint_records_which_shards_are_reusable(tmp_path: Path) -> None:
    fp = _fp(["s1"])
    shards = [tmp_path / "cat_0000.tsv.gz", tmp_path / "cat_0001.tsv.gz"]
    _write_resume_state(tmp_path, fp, 2, {0: 1}, shards)
    blob = json.loads((tmp_path / _CHECKPOINT_NAME).read_text(encoding="utf-8"))
    assert blob["catalog_shards"] == ["cat_0000.tsv.gz", "cat_0001.tsv.gz"]
