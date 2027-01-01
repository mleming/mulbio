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
