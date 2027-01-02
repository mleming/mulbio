"""A wrong S3 prefix must not look like a network failure.

The message this replaces was:

    RuntimeError: Could not list VCF objects for release 'nygc_30x_grch38' under
    ('1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/', ...)
    in s3://1000genomes (None).

`(None)` is the last exception, and it is `None` precisely when nothing went
wrong: both prefixes listed cleanly and simply held no `.vcf.gz`. The wording
("Could not list") points at connectivity, which is the one thing that was fine.
These tests pin the three outcomes apart and check that the report names what the
bucket actually holds, which is what identifies a moved release.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_downloader() -> Any:
    path = REPO_ROOT / "datasets" / "1000_genomes" / "1_download.py"
    spec = importlib.util.spec_from_file_location("kgp_download_diag", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kgp_download_diag"] = mod
    spec.loader.exec_module(mod)
    return mod


def _listing(keys: list[str], subdirs: tuple[str, ...] = ()) -> bytes:
    """An S3 ListObjectsV2 response carrying `keys` and `subdirs`."""
    contents = "".join(
        f"<Contents><Key>{k}</Key><Size>10</Size><ETag>&quot;abc&quot;</ETag></Contents>"
        for k in keys
    )
    commons = "".join(f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in subdirs)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<IsTruncated>false</IsTruncated>{contents}{commons}</ListBucketResult>"
    ).encode()


class _Resp:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _fake_s3(dl: Any, monkeypatch: pytest.MonkeyPatch, router) -> None:
    """Route every urlopen through `router(prefix) -> bytes | Exception`."""
    import urllib.parse

    def fake_urlopen(req: Any, timeout: float = 0) -> _Resp:
        query = urllib.parse.urlparse(req.full_url).query
        prefix = urllib.parse.parse_qs(query).get("prefix", [""])[0]
        result = router(prefix)
        if isinstance(result, Exception):
            raise result
        return _Resp(result)

    monkeypatch.setattr(dl.urllib.request, "urlopen", fake_urlopen)


def test_an_empty_prefix_is_named_as_nonexistent(monkeypatch: pytest.MonkeyPatch) -> None:
    """The exact shape of the reported failure: clean listings, no VCFs."""
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]
    _fake_s3(dl, monkeypatch, lambda prefix: _listing([]))

    with pytest.raises(RuntimeError) as err:
        dl.resolve_release_objects(spec)

    msg = str(err.value)
    assert "listed 0 objects" in msg
    assert "this prefix does not exist" in msg
    # The old message blamed the network; the new one must not.
    assert "no request failed" in msg


def test_the_report_names_what_the_parent_actually_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A moved release is identified by what sits beside it, so list the siblings."""
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]

    def router(prefix: str) -> bytes:
        if prefix.endswith("20220422_3202_phased_SNV_INDEL_SV/"):
            return _listing([])
        return _listing([], subdirs=(prefix + "20250101_new_phased_panel/",))

    _fake_s3(dl, monkeypatch, router)
    with pytest.raises(RuntimeError) as err:
        dl.resolve_release_objects(spec)
    assert "20250101_new_phased_panel" in str(err.value)


def test_objects_without_vcfs_report_what_was_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A populated-but-wrong prefix must show its suffixes, not a bare count."""
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]
    _fake_s3(
        dl,
        monkeypatch,
        lambda prefix: _listing([prefix + "README.md", prefix + "manifest.txt"]),
    )
    with pytest.raises(RuntimeError) as err:
        dl.resolve_release_objects(spec)
    msg = str(err.value)
    assert "no .vcf.gz" in msg
    assert ".md" in msg and ".txt" in msg


def test_a_real_network_failure_is_still_reported_as_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The diagnosis must not paper over the case the old message assumed."""
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]
    _fake_s3(dl, monkeypatch, lambda prefix: OSError("connection refused"))

    with pytest.raises(RuntimeError) as err:
        dl.resolve_release_objects(spec)
    msg = str(err.value)
    assert "request failed" in msg
    assert "connection refused" in msg
    assert "no request failed" not in msg


def test_a_prefix_that_does_hold_vcfs_still_resolves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The success path must be untouched: first prefix with VCFs wins."""
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]
    first = spec.candidate_prefixes[0]
    _fake_s3(
        dl,
        monkeypatch,
        lambda prefix: _listing(
            [prefix + "1kGP_high_coverage_Illumina.chr22.filtered.vcf.gz"]
        ),
    )
    resolved, objs = dl.resolve_release_objects(spec)
    assert resolved == first
    assert len(objs) == 1 and objs[0].filename.endswith(".vcf.gz")


# --- recovering from a bucket reorganisation --------------------------------


def _tree_router(tree: dict[str, tuple[list[str], list[str]]]):
    """Serve a canned bucket: prefix -> (subdirs, keys)."""

    def router(prefix: str) -> bytes:
        dirs, keys = tree.get(prefix, ([], []))
        return _listing(keys, tuple(dirs))

    return router


# The layout the probe found on 2027-01-01, shifted to a date stamp that is NOT in
# `candidate_prefixes`. That is the point: these tests must exercise the discovery
# search, so the tree must not contain a declared prefix. Using the real stamp here
# would silently test the candidate list instead the moment it gets added.
_MOVED_TREE = {
    "1000G_2504_high_coverage/working/": (
        [
            "1000G_2504_high_coverage/working/20260815_3202_phased/",
            "1000G_2504_high_coverage/working/20260815_3202_raw_GT_with_annot/",
        ],
        [],
    ),
    "1000G_2504_high_coverage/working/20260815_3202_phased/": (
        [],
        ["1000G_2504_high_coverage/working/20260815_3202_phased/chr1.phased.vcf.gz"],
    ),
    "1000G_2504_high_coverage/working/20260815_3202_raw_GT_with_annot/": (
        [],
        ["1000G_2504_high_coverage/working/20260815_3202_raw_GT_with_annot/chr1.raw.vcf.gz"],
    ),
}


def test_discovery_finds_the_release_after_it_moved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The declared prefixes are dead; the run must still proceed."""
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]
    _fake_s3(dl, monkeypatch, _tree_router(_MOVED_TREE))

    resolved, objs = dl.resolve_release_objects(spec)
    assert resolved == "1000G_2504_high_coverage/working/20260815_3202_phased/"
    assert objs and all(o.filename.endswith(".vcf.gz") for o in objs)


def test_discovery_prefers_phased_over_raw_genotypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both directories hold VCFs; the phased callset is the one this project wants."""
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]
    _fake_s3(dl, monkeypatch, _tree_router(_MOVED_TREE))

    ranked = dl.discover_release_prefixes(spec)
    assert ranked[0][0].endswith("20260815_3202_phased/")
    assert any(p.endswith("20260815_3202_raw_GT_with_annot/") for p, _ in ranked)


def test_discovery_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """`discover=False` must still raise the diagnostic error, not silently recover."""
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]
    _fake_s3(dl, monkeypatch, _tree_router(_MOVED_TREE))

    with pytest.raises(RuntimeError) as err:
        dl.resolve_release_objects(spec, discover=False)
    assert "listed 0 objects" in str(err.value)


def test_an_explicit_prefix_wins_and_is_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--prefix` bypasses the search, but a prefix with no VCFs fails loudly."""
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]
    _fake_s3(dl, monkeypatch, _tree_router(_MOVED_TREE))

    good = "1000G_2504_high_coverage/working/20260815_3202_phased/"
    resolved, objs = dl.resolve_release_objects(spec, override_prefix=good.rstrip("/"))
    assert resolved == good and objs

    with pytest.raises(RuntimeError, match="no .vcf.gz"):
        dl.resolve_release_objects(
            spec, override_prefix="1000G_2504_high_coverage/working/"
        )


def test_discovery_does_not_mask_a_total_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If every request fails, the error must say so rather than report an empty bucket."""
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]
    _fake_s3(dl, monkeypatch, lambda prefix: OSError("connection refused"))

    with pytest.raises(RuntimeError) as err:
        dl.resolve_release_objects(spec)
    assert "request failed" in str(err.value)


def test_the_confirmed_prefix_resolves_without_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`20201028_3202_phased/` was confirmed live, so it must resolve from the
    declared candidates alone -- no search, even with discovery disabled."""
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_snv_indel"]
    confirmed = "1000G_2504_high_coverage/working/20201028_3202_phased/"
    assert confirmed in spec.candidate_prefixes
    # Removed from the SNV+INDEL+SV release: that panel is on the EBI mirror, and
    # this callset carries no structural variants.
    assert confirmed not in dl.RELEASES["nygc_30x_grch38"].candidate_prefixes

    _fake_s3(
        dl,
        monkeypatch,
        _tree_router({confirmed: ([], [confirmed + "chr22.phased.vcf.gz"])}),
    )
    resolved, objs = dl.resolve_release_objects(spec, discover=False)
    assert resolved == confirmed and objs


def test_discovery_stops_rather_than_walking_a_huge_subtree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Depth is not a bound: a directory-per-sample tree is thousands of requests.

    This is the shape that made the first diagnostic probe look like it had hung.
    """
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]
    root = spec.discovery_root
    wide = {root: ([f"{root}sample_{i:04d}/" for i in range(500)], [])}
    for i in range(500):
        sub = f"{root}sample_{i:04d}/"
        wide[sub] = ([f"{sub}inner/"], [])

    calls: list[str] = []

    def counting_router(prefix: str) -> bytes:
        calls.append(prefix)
        dirs, keys = wide.get(prefix, ([], []))
        return _listing(keys, tuple(dirs))

    _fake_s3(dl, monkeypatch, counting_router)
    found = dl.discover_release_prefixes(spec, max_prefixes=10)
    assert found == []
    # Two list calls per prefix visited: objects, then sub-directories.
    assert len(calls) <= 20, f"made {len(calls)} calls despite the ceiling"
    assert len(set(calls)) <= 10, f"visited {len(set(calls))} prefixes despite the ceiling"


def test_missing_metadata_is_reported_not_silent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plan with no `.panel` must say so while the download can still be redirected.

    `2_preprocess --unrelated-only` needs that file, and used to discover its
    absence only after the VCFs had finished downloading.
    """
    dl = _load_downloader()
    phased = dl.RELEASES["nygc_30x_grch38"].candidate_prefixes[0]
    tree = {
        phased: (
            [],
            [
                phased + f"1kGP_high_coverage_Illumina.chr{c}.filtered.vcf.gz"
                for c in (1, 2)
            ],
        )
    }
    _fake_s3(dl, monkeypatch, _tree_router(tree))
    monkeypatch.setattr(dl, "head_s3_key_https", lambda key, timeout_sec=20.0: None)

    rc = dl.main(["--dry-run", "--dest", str(tmp_path), "--chroms", "1", "2"])
    assert rc == 0
    assert "none of the release's metadata keys resolved" in capsys.readouterr().err


# --- already-downloaded cohorts, and mirror-before-discovery -----------------


def _bgzf_stub(path: Path) -> None:
    """Write a file that passes `verify_bgzf_and_size`'s framing check."""
    eof = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")
    path.write_bytes(b"\x1f\x8b" + b"x" * 64 + eof)


def test_a_complete_local_cohort_skips_the_download(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """22 autosomes already on disk under the EBI panel's naming, not S3's."""
    dl = _load_downloader()
    raw = tmp_path / "1_raw"
    raw.mkdir()
    for c in range(1, 23):
        _bgzf_stub(
            raw
            / f"1kGP_high_coverage_Illumina.chr{c}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
        )

    def explode(*args: object, **kwargs: object) -> None:
        raise AssertionError("network contacted despite a complete local cohort")

    monkeypatch.setattr(dl, "list_s3_prefix_https", explode)
    monkeypatch.setattr(dl, "list_ebi_prefix_https", explode)
    assert dl.main(["--dest", str(raw)]) == 0
    assert "already present" in capsys.readouterr().out


def test_a_zero_byte_local_file_counts_as_missing(tmp_path: Path) -> None:
    """The 0-byte files a failed run leaves behind must not satisfy the check."""
    dl = _load_downloader()
    raw = tmp_path / "1_raw"
    raw.mkdir()
    _bgzf_stub(raw / "1kGP_high_coverage_Illumina.chr1.filtered.vcf.gz")
    (raw / "1kGP_high_coverage_Illumina.chr2.filtered.vcf.gz").write_bytes(b"")
    covered, missing = dl.local_chromosome_coverage(raw, ["1", "2"])
    assert missing == ["2"] and set(covered) == {"1"}


def test_the_declared_mirror_beats_a_discovered_sibling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discovery must not serve a different callset when a mirror is declared.

    `20201028_3202_raw_GT_with_annot/` holds 50 non-empty VCFs of unphased raw
    GATK genotypes. Ranked ahead of the EBI mirror it would stand in for the
    phased SNV+INDEL+SV panel, which is a silent change of dataset.
    """
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]
    assert spec.ebi_mirror_prefix

    raw_gt = spec.discovery_root + "20201028_3202_raw_GT_with_annot/"
    tree = {
        spec.discovery_root: ([raw_gt], []),
        raw_gt: ([], [raw_gt + "chr1.recalibrated_variants.vcf.gz"]),
    }
    _fake_s3(dl, monkeypatch, _tree_router(tree))
    monkeypatch.setattr(
        dl,
        "list_ebi_prefix_https",
        lambda prefix, timeout_sec=30.0: [
            dl.S3ObjectInfo(
                key=prefix + "1kGP_high_coverage_Illumina.chr1.filtered.vcf.gz",
                size=0,
                url="https://example.invalid/x",
            )
        ],
    )
    # main passes allow_mirror=(args.prefix is None); mirror the same here.
    resolved, objs = dl.resolve_release_objects(spec, allow_mirror=True)
    assert resolved == spec.ebi_mirror_prefix
    assert "recalibrated_variants" not in " ".join(o.filename for o in objs)


# --- cross-release substitution, and the zero-size skip ----------------------


class _StopDownload(Exception):
    """Raised from a stubbed `ensure_local_space` to prove the skip was not taken."""


def test_discovery_refuses_to_substitute_another_releases_callset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discovery searches for a moved path, not for a stand-in dataset.

    `nygc_30x_grch38` is the SNV+INDEL+SV panel. The 20201028 callset is
    shapeit2-duohmm phased SNV+INDEL with no structural variants, and it lives in
    the bucket under its own release. Before this guard, a probe that found only
    20201028 would hand it back with a reassuring "Using it." -- the run would
    then train on a different callset than the one named, with nothing in the log
    saying so.
    """
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]
    other = dl.RELEASES["nygc_30x_snv_indel"]
    foreign = other.candidate_prefixes[0]

    # Declared prefixes list clean but empty; the only VCFs anywhere are the
    # other release's.
    tree = {
        foreign: ([], [foreign + f"CCDG_chr{c}.shapeit2-duohmm-phased.vcf.gz" for c in (1, 2)])
    }
    _fake_s3(dl, monkeypatch, _tree_router(tree))
    monkeypatch.setattr(
        dl, "discover_release_prefixes", lambda _spec, **_kw: [(foreign, 2)]
    )

    with pytest.raises(RuntimeError) as excinfo:
        dl.resolve_release_objects(spec)

    message = str(excinfo.value)
    assert foreign in message
    assert "nygc_30x_snv_indel" in message
    assert "not substituted automatically" in message
    # It must say how to get the data deliberately, not just refuse.
    assert "--release nygc_30x_snv_indel" in message


def test_discovery_still_accepts_a_genuinely_moved_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guard must reject only another release's path, not every discovery.

    Without this, the fix above would turn a working recovery path into a hard
    failure whenever the bucket is reorganised.
    """
    dl = _load_downloader()
    spec = dl.RELEASES["nygc_30x_grch38"]
    moved = "1000G_2504_high_coverage/working/20990101_3202_relocated/"
    assert not any(
        moved in r.candidate_prefixes for r in dl.RELEASES.values()
    ), "the test prefix must belong to no release"

    keys = [moved + f"1kGP_high_coverage_Illumina.chr{c}.filtered.vcf.gz" for c in (1, 2)]
    _fake_s3(dl, monkeypatch, _tree_router({moved: ([], keys)}))
    monkeypatch.setattr(dl, "discover_release_prefixes", lambda _spec, **_kw: [(moved, 2)])

    prefix, objects = dl.resolve_release_objects(spec)
    assert prefix == moved
    assert len(objects) == 2


def test_a_sizeless_listing_does_not_authorize_a_skip(tmp_path: Path) -> None:
    """A listing that reports size 0 is missing information, not a match.

    The old guard read `obj.size == 0 or <sizes match>`, so a sizeless listing
    short-circuited to "already verified" and then ran `verify_bgzf_and_size`
    against the local file. A user whose listing came back sizeless was told
    their *file* was truncated -- the one thing the evidence did not show.
    """
    dl = _load_downloader()
    dest = tmp_path / "chr1.vcf.gz"
    _bgzf_stub(dest)

    calls: list[str] = []
    # If the skip branch is taken, the function returns before reaching here.
    dl_ensure = dl.ensure_local_space

    def tracking_ensure(*args: Any, **kwargs: Any) -> Any:
        calls.append("ensure")
        raise _StopDownload

    dl.ensure_local_space = tracking_ensure  # type: ignore[attr-defined]
    try:
        obj = dl.S3ObjectInfo(key="x/chr1.vcf.gz", size=0, url="https://example/chr1.vcf.gz")
        with pytest.raises(_StopDownload):
            dl.download_s3_object(obj, dest, backend="https", min_free_gb=0.0)
    finally:
        dl.ensure_local_space = dl_ensure  # type: ignore[attr-defined]

    assert calls == ["ensure"], "a sizeless listing must not short-circuit to SKIP"


def test_a_matching_size_still_skips(tmp_path: Path) -> None:
    """The fix must not turn every re-run into a re-download."""
    dl = _load_downloader()
    dest = tmp_path / "chr1.vcf.gz"
    _bgzf_stub(dest)
    size = dest.stat().st_size

    obj = dl.S3ObjectInfo(key="x/chr1.vcf.gz", size=size, url="https://example/chr1.vcf.gz")
    assert dl.download_s3_object(obj, dest, backend="https", min_free_gb=0.0) is False
