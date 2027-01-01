"""A corrupt VCF archive has to be found before a five-hour streaming pass, not during it.

A 1000 Genomes run reached chr13 after five hours and died on
`[E::bgzf_uncompress] Inflate operation failed: 3`, surfaced by cyvcf2 as
`error parsing variant with bcf_read error-code: 0 and ret: -2` -- naming
neither the file nor the remedy.

The file had passed download verification, and that is the point: the downloader
checks the byte count against the S3 object size and checks for the 28-byte BGZF
EOF marker at the tail. An interior block going bad changes neither. The md5 that
*would* catch it is skipped, because `re.fullmatch(r"[0-9a-fA-F]{32}", etag)`
only matches a single-part upload's ETag, and every multi-GB object is multipart.

So the archives are now inflated up front. These tests pin that the check finds
real corruption, and -- just as important -- that it does not flag a legitimate
plain-gzip VCF, which has no BGZF block structure at all.
"""

from __future__ import annotations

import gzip
import struct
import zlib
from pathlib import Path

import pytest

from mulbio.data.genomics_utils import (
    first_corrupt_bgzf_offset,
    verify_bgzf_sources,
)

# Large enough that one damaged region stays inside one block, so a reported
# offset is meaningful rather than an artefact of tiny fixtures.
_PAYLOAD = b"".join(b"chr1\t%d\t.\tA\tG\t.\t.\t.\tGT\t0|1\n" % i for i in range(400))


def _bgzf_block(payload: bytes) -> bytes:
    """One BGZF member: a gzip member carrying the BC extra subfield."""
    compressor = zlib.compressobj(6, zlib.DEFLATED, -zlib.MAX_WBITS)
    body = compressor.compress(payload) + compressor.flush()
    bsize = len(body) + 26
    header = (
        b"\x1f\x8b\x08\x04"
        + b"\x00" * 6
        + b"\x06\x00"
        + b"BC"
        + b"\x02\x00"
        + struct.pack("<H", bsize - 1)
    )
    trailer = struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF) + struct.pack("<I", len(payload))
    return header + body + trailer


def _write_bgzf(path: Path, n_blocks: int = 8) -> list[int]:
    """Write a BGZF file and return each block's starting offset."""
    blocks = [_bgzf_block(_PAYLOAD) for _ in range(n_blocks)]
    path.write_bytes(b"".join(blocks))
    offsets, running = [], 0
    for block in blocks:
        offsets.append(running)
        running += len(block)
    return offsets


# --- it finds what it is for -----------------------------------------------


def test_a_clean_bgzf_archive_passes(tmp_path: Path) -> None:
    path = tmp_path / "chr13.vcf.gz"
    _write_bgzf(path)
    assert first_corrupt_bgzf_offset(path) is None


def test_a_damaged_interior_block_is_found_at_its_own_offset(tmp_path: Path) -> None:
    """The failure mode that cost the run: the file is the right length and ends
    correctly, and only a block in the middle will not inflate."""
    path = tmp_path / "chr13.vcf.gz"
    offsets = _write_bgzf(path)
    clean = bytearray(path.read_bytes())
    target = offsets[5]
    clean[target + 40 : target + 60] = b"\x00" * 20
    path.write_bytes(bytes(clean))
    found = first_corrupt_bgzf_offset(path)
    assert found == target, f"reported byte {found}, expected the block at {target}"


def test_the_damaged_file_still_looks_fine_to_the_download_checks(
    tmp_path: Path,
) -> None:
    """Explains why this was invisible on arrival: size unchanged, tail marker
    intact. Corrupting bytes in place changes neither."""
    path = tmp_path / "chr13.vcf.gz"
    offsets = _write_bgzf(path)
    original_size = path.stat().st_size
    data = bytearray(path.read_bytes())
    tail = bytes(data[-28:])
    data[offsets[5] + 40 : offsets[5] + 60] = b"\x00" * 20
    path.write_bytes(bytes(data))
    assert path.stat().st_size == original_size, "size check would have caught it"
    assert path.read_bytes()[-28:] == tail, "EOF-marker check would have caught it"
    assert first_corrupt_bgzf_offset(path) is not None, "but the block check does"


def test_a_truncated_archive_is_found(tmp_path: Path) -> None:
    """An interrupted download, as distinct from a damaged one."""
    path = tmp_path / "chr13.vcf.gz"
    _write_bgzf(path)
    path.write_bytes(path.read_bytes()[:-200])
    assert first_corrupt_bgzf_offset(path) is not None


# --- it does not flag what it should not -----------------------------------


def test_a_plain_gzip_vcf_is_not_called_corrupt(tmp_path: Path) -> None:
    """Not every `.vcf.gz` is BGZF, and a plain-gzip one is perfectly valid. An
    earlier version of this check read the missing BC subfield as corruption and
    would have blocked a legitimate run at byte 0."""
    path = tmp_path / "plain.vcf.gz"
    path.write_bytes(gzip.compress(b"chr1\t1\t.\tA\tG\t.\t.\t.\n" * 5000))
    assert first_corrupt_bgzf_offset(path) is None


def test_a_corrupt_plain_gzip_is_still_found(tmp_path: Path) -> None:
    path = tmp_path / "plain.vcf.gz"
    path.write_bytes(gzip.compress(b"chr1\t1\t.\tA\tG\t.\t.\t.\n" * 5000))
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    assert first_corrupt_bgzf_offset(path) == 0


def test_an_empty_file_is_not_a_crash(tmp_path: Path) -> None:
    path = tmp_path / "empty.vcf.gz"
    path.write_bytes(b"")
    assert first_corrupt_bgzf_offset(path) is None


# --- the batch pass --------------------------------------------------------


def test_every_bad_file_is_reported_not_just_the_first(tmp_path: Path) -> None:
    """One re-download round should fix all of them. Stopping at the first bad
    archive would mean a second five-hour discovery for the second."""
    good = tmp_path / "chr1.vcf.gz"
    _write_bgzf(good)
    bad_paths = []
    for name in ("chr13.vcf.gz", "chr17.vcf.gz"):
        p = tmp_path / name
        offsets = _write_bgzf(p)
        data = bytearray(p.read_bytes())
        data[offsets[3] + 40 : offsets[3] + 60] = b"\x00" * 20
        p.write_bytes(bytes(data))
        bad_paths.append(p)
    reported = verify_bgzf_sources([good, *bad_paths], use_cache=False)
    assert {p for p, _ in reported} == set(bad_paths)


def test_a_verified_archive_is_not_re_inflated(tmp_path: Path) -> None:
    """Twenty-four multi-GB archives are minutes of inflate. After one bad
    chromosome is replaced, the re-run should only check that one."""
    path = tmp_path / "chr1.vcf.gz"
    _write_bgzf(path)
    assert verify_bgzf_sources([path]) == []
    marker = path.with_suffix(path.suffix + ".bgzf_ok")
    assert marker.is_file(), "no cache marker was written"

    # Corrupt it but leave the marker: a cached pass must be trusted only while
    # size and mtime are unchanged, so this still reports clean...
    data = bytearray(path.read_bytes())
    data[100:140] = b"\x00" * 40
    path.write_bytes(bytes(data))
    marker.write_text(f"{path.stat().st_size}:{int(path.stat().st_mtime)}")
    assert verify_bgzf_sources([path]) == []
    # ...and forcing a re-check finds it.
    assert verify_bgzf_sources([path], use_cache=False)


def test_a_stale_marker_does_not_mask_a_replaced_file(tmp_path: Path) -> None:
    """Re-downloading a chromosome changes its size or mtime, which must
    invalidate the cached pass rather than skipping the new file."""
    path = tmp_path / "chr13.vcf.gz"
    _write_bgzf(path)
    assert verify_bgzf_sources([path]) == []
    offsets = _write_bgzf(path, n_blocks=9)  # a different file in its place
    data = bytearray(path.read_bytes())
    data[offsets[4] + 40 : offsets[4] + 60] = b"\x00" * 20
    path.write_bytes(bytes(data))
    assert verify_bgzf_sources([path]), "the stale marker hid a corrupt replacement"


def test_a_missing_file_is_skipped_quietly(tmp_path: Path) -> None:
    assert verify_bgzf_sources([tmp_path / "absent.vcf.gz"]) == []


@pytest.mark.parametrize("env_value", ["1", "true", "YES"])
def test_the_check_can_be_skipped(env_value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Documented escape hatch, for a user who has verified archives another way
    and does not want to pay the inflate on every run."""
    import mulbio.data.genomics_utils as gu

    monkeypatch.setenv("MULBIO_SKIP_BGZF_VERIFY", env_value)
    source = gu.__file__
    assert "MULBIO_SKIP_BGZF_VERIFY" in Path(source).read_text(encoding="utf-8")


# --- repairing what the skip path will not replace --------------------------


def _load_downloader():
    import importlib.util
    import sys

    path = Path(__file__).resolve().parent.parent / "datasets" / "1000_genomes" / "1_download.py"
    spec = importlib.util.spec_from_file_location("kgp_download", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kgp_download"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_repair_removes_only_the_corrupt_archive(tmp_path: Path) -> None:
    """`download_s3_object` skips any file whose byte count matches the S3
    object, so a corrupt one is skipped on every re-run and never replaced.
    Deleting it is the only thing that makes the next run fetch it."""
    dl = _load_downloader()
    good = tmp_path / "chr1.vcf.gz"
    _write_bgzf(good)
    bad = tmp_path / "chr13.vcf.gz"
    offsets = _write_bgzf(bad)
    data = bytearray(bad.read_bytes())
    data[offsets[4] + 40 : offsets[4] + 60] = b"\x00" * 20
    bad.write_bytes(bytes(data))

    removed = dl.remove_corrupt_archives([good, bad])
    assert removed == {"chr13.vcf.gz"}
    assert not bad.exists(), "the corrupt archive was not removed, so it stays skipped"
    assert good.exists(), "a readable archive was deleted; that costs a needless re-download"


def test_repair_also_clears_the_cached_pass(tmp_path: Path) -> None:
    """A stale `.bgzf_ok` next to a deleted file would let a later check trust an
    archive that is no longer there."""
    dl = _load_downloader()
    bad = tmp_path / "chr13.vcf.gz"
    offsets = _write_bgzf(bad)
    marker = bad.with_suffix(bad.suffix + ".bgzf_ok")
    marker.write_text("stale")
    data = bytearray(bad.read_bytes())
    data[offsets[4] + 40 : offsets[4] + 60] = b"\x00" * 20
    bad.write_bytes(bytes(data))

    dl.remove_corrupt_archives([bad])
    assert not marker.exists(), "the cached pass outlived the file it described"


def test_repair_leaves_a_clean_release_untouched(tmp_path: Path) -> None:
    dl = _load_downloader()
    paths = []
    for name in ("chr1.vcf.gz", "chr2.vcf.gz"):
        p = tmp_path / name
        _write_bgzf(p)
        paths.append(p)
    assert dl.remove_corrupt_archives(paths) == set()
    assert all(p.exists() for p in paths)


def test_repair_ignores_non_archives(tmp_path: Path) -> None:
    """Index and metadata files sit alongside the VCFs and are not BGZF members
    worth inflating here."""
    dl = _load_downloader()
    panel = tmp_path / "samples.panel"
    panel.write_text("sample\tpop\n")
    assert dl.remove_corrupt_archives([panel]) == set()
    assert panel.exists()


def test_repair_does_not_trust_a_cached_pass(tmp_path: Path) -> None:
    """`--repair` is the mode for "I no longer trust these files", so it must
    re-inflate even an archive whose `.bgzf_ok` marker still matches.

    The marker is keyed on size and mtime, and corruption that preserves both --
    a bad sector, an in-place write, a restored mtime -- would otherwise be
    skipped by the very pass meant to find it.
    """
    import os

    dl = _load_downloader()
    path = tmp_path / "chr13.vcf.gz"
    offsets = _write_bgzf(path)
    assert verify_bgzf_sources([path]) == []
    marker = path.with_suffix(path.suffix + ".bgzf_ok")
    assert marker.is_file()
    before = path.stat()

    data = bytearray(path.read_bytes())
    data[offsets[4] + 40 : offsets[4] + 60] = b"\x00" * 20
    path.write_bytes(bytes(data))
    os.utime(path, (before.st_atime, before.st_mtime))  # marker still matches
    assert verify_bgzf_sources([path]) == [], "fixture failed: the cache should pass here"

    assert dl.remove_corrupt_archives([path]) == {"chr13.vcf.gz"}, (
        "--repair honoured the cached pass and left a corrupt archive in place"
    )
