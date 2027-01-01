"""Unit tests for chromosome-sharded HF CADD downloads and Tabix/gzip lookup paths."""
from __future__ import annotations

import gzip
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from mulbio.data.genomics_utils import hash_variant_id
from mulbio.hub import download_cadd_chrom_from_hf
from mulbio.inputs import _resolve_rare_cadd_vectors

# ---------------------------------------------------------------------------
# 1. download_cadd_chrom_from_hf tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("chrom_in", "expected_stem"),
    [
        (22, "chr22"),
        (23, "chrX"),
        (24, "chrY"),
        ("chr1", "chr1"),
        ("X", "chrX"),
    ],
)
def test_download_cadd_chrom_from_hf_fetches_gz_and_tbi(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    chrom_in: int | str,
    expected_stem: str,
) -> None:
    calls: list[tuple[str, str, str]] = []

    def fake_hf_hub_download(
        *,
        repo_id: str,
        filename: str,
        repo_type: str,
        **_kwargs: Any,
    ) -> str:
        calls.append((repo_id, filename, repo_type))
        out = tmp_path / Path(filename).name
        out.write_bytes(b"stub")
        return str(out)

    monkeypatch.setattr("mulbio.hub.hf_hub_download", fake_hf_hub_download)

    gz_p, tbi_p = download_cadd_chrom_from_hf(chrom_in, spec="hf:mulbio/cadd-grch38-v1.7")
    assert gz_p.name == f"{expected_stem}.tsv.gz"
    assert tbi_p is not None and tbi_p.name == f"{expected_stem}.tsv.gz.tbi"
    assert calls == [
        ("mulbio/cadd-grch38-v1.7", f"bgzip/{expected_stem}.tsv.gz", "dataset"),
        ("mulbio/cadd-grch38-v1.7", f"bgzip/{expected_stem}.tsv.gz.tbi", "dataset"),
    ]


def test_download_cadd_chrom_from_hf_handles_missing_tbi(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fake_hf_hub_download(*, filename: str, **_kwargs: Any) -> str:
        if filename.endswith(".tbi"):
            raise FileNotFoundError("no tbi")
        out = tmp_path / Path(filename).name
        out.write_bytes(b"stub")
        return str(out)

    monkeypatch.setattr("mulbio.hub.hf_hub_download", fake_hf_hub_download)

    gz_p, tbi_p = download_cadd_chrom_from_hf(22, spec="hf:mulbio/cadd-grch38-v1.7")
    assert gz_p.name == "chr22.tsv.gz"
    assert tbi_p is None


def test_download_cadd_chrom_from_hf_falls_back_to_model_repo(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen_types: list[str] = []

    def fake_hf_hub_download(*, filename: str, repo_type: str, **_kwargs: Any) -> str:
        seen_types.append(repo_type)
        if repo_type == "dataset":
            raise RuntimeError("dataset not found")
        out = tmp_path / Path(filename).name
        out.write_bytes(b"stub")
        return str(out)

    monkeypatch.setattr("mulbio.hub.hf_hub_download", fake_hf_hub_download)

    gz_p, tbi_p = download_cadd_chrom_from_hf(1, spec="hf:mulbio/cadd-grch38-v1.7")
    assert gz_p.name == "chr1.tsv.gz"
    assert tbi_p is not None
    assert "dataset" in seen_types and "model" in seen_types


def test_download_cadd_chrom_from_hf_raises_when_all_repo_types_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_hf_hub_download(**_kwargs: Any) -> str:
        raise RuntimeError("404 not found")

    monkeypatch.setattr("mulbio.hub.hf_hub_download", fake_hf_hub_download)

    with pytest.raises(RuntimeError, match="Failed to fetch CADD shard"):
        download_cadd_chrom_from_hf(1, spec="hf:mulbio/cadd-grch38-v1.7")


# ---------------------------------------------------------------------------
# 2. _resolve_rare_cadd_vectors: TabixFile + gzip fallback + HF on-demand
# ---------------------------------------------------------------------------


def test_resolve_rare_cadd_vectors_uses_tabix_when_tbi_present(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Create dummy .tsv.gz and .tbi files (gzip content intentionally empty so
    # this test only passes if TabixFile is actually used).
    gz_path = tmp_path / "chr22.tsv.gz"
    tbi_path = tmp_path / "chr22.tsv.gz.tbi"
    with gzip.open(gz_path, "wt", encoding="ascii") as fh:
        fh.write("#Chrom\tPos\tRef\tAlt\tRawScore\tPHRED\n")
    tbi_path.write_bytes(b"TBI\x01")

    fetch_calls: list[tuple[str, int, int]] = []

    class FakeTabixFile:
        def __init__(self, filename: str, index: str | None = None) -> None:
            self.filename = filename
            self.index = index
            self.contigs = ["22"]

        def fetch(self, contig: str, start: int, end: int) -> list[str]:
            fetch_calls.append((contig, start, end))
            if contig == "22" and start == 43451445 and end == 43451446:
                return ["22\t43451446\tG\tA\t3.20\t31.5"]
            return []

        def __enter__(self) -> FakeTabixFile:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    fake_pysam = types.ModuleType("pysam")
    fake_pysam.TabixFile = FakeTabixFile  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pysam", fake_pysam)

    vh = hash_variant_id(22, 43451446, "G", "A")
    vec = _resolve_rare_cadd_vectors(
        [(vh, 22, 43451446, "G", "A")],
        deltas_pt=None,
        cadd_path=gz_path,
        ntv3_dim=None,
    )
    assert vec is not None
    assert vec.shape == (1, 3)
    assert float(vec[0, 0]) == pytest.approx(1.0)  # cadd.present
    assert fetch_calls == [("22", 43451445, 43451446)]


def test_resolve_rare_cadd_vectors_gzip_streaming_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # No .tbi file -> forces the streaming gzip fallback path.
    gz_path = tmp_path / "chr1.tsv.gz"
    with gzip.open(gz_path, "wt", encoding="ascii") as fh:
        fh.write("## CADD GRCh38-v1.7\n")
        fh.write("#Chrom\tPos\tRef\tAlt\tRawScore\tPHRED\n")
        fh.write("1\t10001\tA\tG\t0.51\t12.4\n")

    # Ensure pysam is not accidentally invoked even if installed
    monkeypatch.setitem(sys.modules, "pysam", None)  # type: ignore[arg-type]

    vh_hit = hash_variant_id(1, 10001, "A", "G")
    vh_miss = hash_variant_id(1, 99999, "C", "T")
    vec = _resolve_rare_cadd_vectors(
        [(vh_hit, 1, 10001, "A", "G"), (vh_miss, 1, 99999, "C", "T")],
        deltas_pt=None,
        cadd_path=gz_path,
        ntv3_dim=None,
    )
    assert vec is not None
    assert vec.shape == (2, 3)
    assert float(vec[0, 0]) == pytest.approx(1.0)  # hit -> cadd.present == 1
    assert float(vec[1, 0]) == pytest.approx(0.0)  # miss -> zeros


def test_resolve_rare_cadd_vectors_fetches_hf_shard_on_demand(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    gz_path = tmp_path / "chr22.tsv.gz"
    with gzip.open(gz_path, "wt", encoding="ascii") as fh:
        fh.write("#Chrom\tPos\tRef\tAlt\tRawScore\tPHRED\n")
        fh.write("22\t43451446\tG\tA\t3.20\t31.5\n")

    requested_chroms: list[int | str] = []

    def fake_download_chrom(chrom: int | str, spec: str = "hf", **_kwargs: Any) -> tuple[Path, Path | None]:
        requested_chroms.append(chrom)
        return gz_path, None

    monkeypatch.delenv("MULBIO_CADD_HF_DISABLE", raising=False)
    monkeypatch.setenv("MULBIO_CADD_CACHE_DIR", str(tmp_path / "empty_cache"))
    monkeypatch.setattr("mulbio.hub.download_cadd_chrom_from_hf", fake_download_chrom)

    vh = hash_variant_id(22, 43451446, "G", "A")
    vec = _resolve_rare_cadd_vectors(
        [(vh, 22, 43451446, "G", "A")],
        deltas_pt=None,
        cadd_path=None,
        ntv3_dim=None,
    )
    assert requested_chroms == [22]
    assert vec is not None
    assert vec.shape == (1, 3)
    assert float(vec[0, 0]) == pytest.approx(1.0)
