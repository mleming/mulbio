"""Fill the per-variant functional slot from precomputed annotation tables.

The genomic trunk gives a variant seen often enough a learned token id, and routes
a rarer one to the ID-free stream to be carried by a functional vector instead.
That vector is `base_ntv3_deltas`, keyed by `allele_hash`. When it is absent the
trunk computes `rare_set_token + ntv3_proj(0)`, and `ntv3_proj` opens with a
LayerNorm, so a zero vector produces the layer's own bias -- the same constant for
every variant. Every rare variant in the cohort then shares one embedding and the
ID-free stream carries no per-variant information at all.

This module fills that slot from annotation tables somebody else has already
computed -- CADD, conservation, consequence, allele frequency -- rather than from
model inference over a reference genome. The tensor the trunk consumes is the
same either way; only the cost of producing it differs.

Two design points worth stating, because both are places this silently goes wrong.

**Matching is on the full allele, never on position.** A coordinate query returns
every allele recorded at that position, and taking the first one assigns another
variant's score. Ref and alt must both match, and a source that only covers SNVs
must refuse indels rather than score them from the wrong row.

**Presence is a feature, not a sentinel.** The trunk decides a variant has a
functional vector with `deltas.abs().amax(dim=-1) > 1e-6`, so a variant whose
annotations are genuinely near zero -- a synonymous, unconserved SNV -- would be
read as unannotated and collapse back to the shared vector. Every source
therefore contributes an explicit presence dimension, placed first, so that
"looked up and found nothing of note" is distinguishable from "never looked up".
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mulbio.data.genomics_utils import CHROM_TO_ID, hash_variant_id

# Below this share of catalog variants matched, a source is almost certainly
# mis-specified rather than merely sparse: the wrong genome build, the wrong
# column names, or a chromosome naming convention that did not normalise.
DEFAULT_MIN_HIT_RATE = 0.05


# --- what a source looks like ----------------------------------------------


@dataclass(frozen=True)
class NumericColumn:
    """One numeric feature read straight out of a source column."""

    name: str
    column: str
    #: Values this source writes to mean "no value"; matched after stripping.
    missing_tokens: frozenset[str] = frozenset({"", ".", "NA", "NaN", "nan", "NULL"})


@dataclass(frozen=True)
class CategoricalColumn:
    """One categorical feature, expanded to a one-hot block plus an `other` slot."""

    name: str
    column: str
    categories: tuple[str, ...]

    @property
    def width(self) -> int:
        return len(self.categories) + 1

    def index_of(self, value: str) -> int:
        v = value.strip()
        for i, c in enumerate(self.categories):
            if v == c:
                return i
        return len(self.categories)


@dataclass(frozen=True)
class AnnotationSource:
    """A coordinate-sorted, gzipped TSV of per-variant or per-position values.

    `ref_column`/`alt_column` absent marks a position-only track (conservation,
    say), which matches on coordinate alone. `snv_only` is for tables such as
    CADD's whole-genome SNV file that contain no indels: without it an indel
    silently takes the score of whatever SNV shares its coordinate.
    """

    name: str
    path: Path
    chrom_column: str
    pos_column: str
    ref_column: str | None = None
    alt_column: str | None = None
    numeric: tuple[NumericColumn, ...] = ()
    categorical: tuple[CategoricalColumn, ...] = ()
    snv_only: bool = False
    comment_prefix: str = "##"
    header_prefix: str = "#"

    @property
    def allele_aware(self) -> bool:
        return self.ref_column is not None and self.alt_column is not None

    @property
    def feature_names(self) -> list[str]:
        """Presence first, so an annotated variant is never an all-zero vector."""
        names = [f"{self.name}.present"]
        names += [f"{self.name}.{c.name}" for c in self.numeric]
        for c in self.categorical:
            names += [f"{self.name}.{c.name}={v}" for v in c.categories]
            names.append(f"{self.name}.{c.name}=other")
        return names

    @property
    def width(self) -> int:
        return 1 + len(self.numeric) + sum(c.width for c in self.categorical)


def source_from_dict(raw: Mapping[str, Any]) -> AnnotationSource:
    """Build one source from its JSON description, naming what is missing."""
    for required in ("name", "path", "chrom_column", "pos_column"):
        if required not in raw:
            raise ValueError(f"source spec is missing {required!r}: {dict(raw)}")
    return AnnotationSource(
        name=str(raw["name"]),
        path=Path(str(raw["path"])),
        chrom_column=str(raw["chrom_column"]),
        pos_column=str(raw["pos_column"]),
        ref_column=raw.get("ref_column"),
        alt_column=raw.get("alt_column"),
        numeric=tuple(
            NumericColumn(name=str(c["name"]), column=str(c["column"]))
            for c in raw.get("numeric", [])
        ),
        categorical=tuple(
            CategoricalColumn(
                name=str(c["name"]),
                column=str(c["column"]),
                categories=tuple(str(v) for v in c["categories"]),
            )
            for c in raw.get("categorical", [])
        ),
        snv_only=bool(raw.get("snv_only", False)),
    )


def load_source_specs(path: Path) -> list[AnnotationSource]:
    """Read a JSON list of source descriptions."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path} should hold a JSON list of source specs")
    return [source_from_dict(d) for d in raw]


def cadd_source(path: Path) -> AnnotationSource:
    """CADD's `whole_genome_SNVs.tsv.gz`: `#Chrom Pos Ref Alt RawScore PHRED`."""
    return AnnotationSource(
        name="cadd",
        path=Path(path),
        chrom_column="Chrom",
        pos_column="Pos",
        ref_column="Ref",
        alt_column="Alt",
        numeric=(NumericColumn("phred", "PHRED"), NumericColumn("raw", "RawScore")),
        snv_only=True,
    )


# --- the catalog ------------------------------------------------------------


@dataclass
class VariantCatalog:
    """`unique_variants.tsv.gz`, held column-wise and indexed by coordinate.

    Row order is the file's own, so the output is reproducible; `_order` maps a
    chromosome's position-sorted view back to those row numbers.
    """

    allele_hash: np.ndarray
    chrom_id: np.ndarray
    pos: np.ndarray
    ref: list[str]
    alt: list[str]
    _by_chrom: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.allele_hash.shape[0])

    def _index(self, chrom: int) -> tuple[np.ndarray, np.ndarray]:
        """`(sorted positions, row numbers)` for one chromosome, built on demand."""
        if chrom not in self._by_chrom:
            rows = np.flatnonzero(self.chrom_id == chrom)
            order = rows[np.argsort(self.pos[rows], kind="stable")]
            self._by_chrom[chrom] = (self.pos[order], order)
        return self._by_chrom[chrom]

    def rows_at(self, chrom: int, position: int) -> np.ndarray:
        """Every catalog row at one coordinate. Multi-allelic sites give several."""
        positions, order = self._index(chrom)
        lo = int(np.searchsorted(positions, position, side="left"))
        hi = int(np.searchsorted(positions, position, side="right"))
        return order[lo:hi]


def load_variant_catalog(path: Path, *, verify_hashes: bool = True) -> VariantCatalog:
    """Read `unique_variants.tsv.gz`.

    `verify_hashes` recomputes `hash_variant_id` from the row's own coordinate and
    alleles and refuses on disagreement. The hash is the only key tying this table
    to the tensors the trunk reads, so a catalog written by a different hashing
    convention would otherwise produce a file that loads, matches nothing, and
    looks exactly like a cohort with no annotations.
    """
    hashes: list[int] = []
    chroms: list[int] = []
    positions: list[int] = []
    refs: list[str] = []
    alts: list[str] = []

    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        missing = {"allele_hash", "chrom", "pos", "ref", "alt"} - set(
            reader.fieldnames or []
        )
        if missing:
            raise ValueError(
                f"{path} is missing catalog column(s) {sorted(missing)}; "
                f"found {reader.fieldnames}"
            )
        for line_no, row in enumerate(reader, start=2):
            try:
                vh = int(row["allele_hash"])
                raw_c = str(row["chrom"]).strip()
                chrom_norm = int(raw_c) if raw_c.isdigit() else normalize_chrom(raw_c)
                if chrom_norm is None:
                    raise ValueError(f"unrecognised chromosome {raw_c!r}")
                chrom = chrom_norm
                pos = int(row["pos"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{path}:{line_no} is not a catalog row: {exc}"
                ) from exc
            ref, alt = row["ref"].strip().upper(), row["alt"].strip().upper()
            if verify_hashes:
                expected = hash_variant_id(chrom, pos, ref, alt)
                if expected != vh:
                    raise ValueError(
                        f"{path}:{line_no} allele_hash {vh} does not match "
                        f"hash_variant_id({chrom}, {pos}, {ref!r}, {alt!r}) = {expected}. "
                        "The catalog was written with a different hashing convention, "
                        "so nothing it produces would reach the trunk."
                    )
            hashes.append(vh)
            chroms.append(chrom)
            positions.append(pos)
            refs.append(ref)
            alts.append(alt)

    return VariantCatalog(
        allele_hash=np.asarray(hashes, dtype=np.uint64),
        chrom_id=np.asarray(chroms, dtype=np.int16),
        pos=np.asarray(positions, dtype=np.int64),
        ref=refs,
        alt=alts,
    )


# --- reading a source -------------------------------------------------------


def normalize_chrom(value: str) -> int | None:
    """Map a source's chromosome label into the catalog's integer space.

    Sources disagree -- `1`, `chr1`, `CHR1`, `MT` against `chrM` -- and a mismatch
    produces zero hits rather than an error, which reads as "this cohort has no
    annotations" instead of "the labels did not line up".
    """
    v = value.strip()
    if not v:
        return None
    # `CHROM_TO_ID` already carries both bare and `chr`-prefixed spellings, plus
    # X/Y/M/MT and the rCRS accessions, so only case and an upper-case prefix are
    # left to normalise here.
    hit = CHROM_TO_ID.get(v)
    if hit is not None:
        return int(hit)
    hit = CHROM_TO_ID.get(v.upper().removeprefix("CHR"))
    return int(hit) if hit is not None else None


def _open_text(path: Path) -> Any:
    if str(path).endswith((".gz", ".bgz")):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return open(path, encoding="utf-8", newline="")


def iter_source_rows(source: AnnotationSource) -> Iterator[dict[str, str]]:
    """Yield the source's rows, skipping `##` metadata and honouring its header."""
    with _open_text(source.path) as fh:
        header: list[str] | None = None
        for raw in fh:
            line = raw.rstrip("\n").rstrip("\r")
            if not line:
                continue
            if header is None:
                if line.startswith(source.comment_prefix):
                    continue
                if line.startswith(source.header_prefix):
                    line = line[len(source.header_prefix) :]
                header = line.split("\t")
                continue
            if line.startswith(source.comment_prefix):
                continue
            cols = line.split("\t")
            if len(cols) < len(header):
                cols = cols + [""] * (len(header) - len(cols))
            yield dict(zip(header, cols, strict=False))
        if header is None:
            raise ValueError(f"{source.path} has no header row")


def _parse_number(raw: str, col: NumericColumn) -> float | None:
    v = raw.strip()
    if v in col.missing_tokens:
        return None
    try:
        out = float(v)
    except ValueError:
        return None
    return out if math.isfinite(out) else None


# --- matching ---------------------------------------------------------------


@dataclass
class SourceReport:
    """What one source contributed, for the run's sidecar and for the guards."""

    name: str
    rows_read: int = 0
    rows_matched: int = 0
    variants_hit: int = 0
    skipped_unknown_chrom: int = 0
    skipped_indel: int = 0
    skipped_allele_mismatch: int = 0

    @property
    def hit_rate(self) -> float:
        return 0.0


@dataclass
class AnnotationResult:
    features: np.ndarray
    feature_names: list[str]
    reports: list[SourceReport]
    catalog_size: int

    def hit_rate(self, name: str) -> float:
        rep = next(r for r in self.reports if r.name == name)
        return rep.variants_hit / self.catalog_size if self.catalog_size else 0.0


def annotate_catalog(
    catalog: VariantCatalog, sources: Sequence[AnnotationSource]
) -> AnnotationResult:
    """Match every source against the catalog and assemble the feature matrix."""
    widths = [s.width for s in sources]
    offsets: list[int] = []
    running = 0
    for w in widths:
        offsets.append(running)
        running += w
    features = np.zeros((len(catalog), running), dtype=np.float32)
    names: list[str] = []
    for s in sources:
        names.extend(s.feature_names)
    reports: list[SourceReport] = []

    for source, base in zip(sources, offsets, strict=True):
        report = SourceReport(name=source.name)
        seen_rows: set[int] = set()
        for row in iter_source_rows(source):
            report.rows_read += 1
            try:
                chrom_raw = row[source.chrom_column]
                pos_raw = row[source.pos_column]
            except KeyError as exc:
                raise ValueError(
                    f"{source.path} has no column {exc}; its header is "
                    f"{sorted(row)} -- check the source spec's column names"
                ) from exc
            chrom = normalize_chrom(chrom_raw)
            if chrom is None:
                report.skipped_unknown_chrom += 1
                continue
            try:
                position = int(pos_raw)
            except (TypeError, ValueError):
                continue

            candidate_rows = catalog.rows_at(chrom, position)
            if candidate_rows.size == 0:
                continue

            # `snv_only` is a statement about what the source describes, so it is
            # applied to the catalog variant, not to the source row. For an
            # allele-aware source exact matching already excludes indels -- an
            # indel's alleles never equal an SNV's -- but applying the rule here
            # too keeps the skip counts honest about why a row went unused, which
            # is what the hit-rate guard reads when a run looks wrong.
            if source.snv_only:
                snv_rows = [
                    int(r)
                    for r in candidate_rows
                    if len(catalog.ref[int(r)]) == 1 and len(catalog.alt[int(r)]) == 1
                ]
                if len(snv_rows) != len(candidate_rows):
                    report.skipped_indel += len(candidate_rows) - len(snv_rows)
                if not snv_rows:
                    continue
                candidate_rows = np.asarray(snv_rows, dtype=np.int64)

            if source.allele_aware:
                src_ref = row[str(source.ref_column)].strip().upper()
                src_alt = row[str(source.alt_column)].strip().upper()
                matched = [
                    int(r)
                    for r in candidate_rows
                    if catalog.ref[int(r)] == src_ref and catalog.alt[int(r)] == src_alt
                ]
                if not matched:
                    report.skipped_allele_mismatch += 1
                    continue
            else:
                # A position-only track says nothing about alleles, so it applies
                # to every allele at the coordinate.
                matched = [int(r) for r in candidate_rows]

            report.rows_matched += 1
            for r in matched:
                features[r, base] = 1.0
                col = base + 1
                for num in source.numeric:
                    value = _parse_number(row.get(num.column, ""), num)
                    if value is not None:
                        features[r, col] = value
                    col += 1
                for cat in source.categorical:
                    features[r, col + cat.index_of(row.get(cat.column, ""))] = 1.0
                    col += cat.width
                seen_rows.add(r)
        report.variants_hit = len(seen_rows)
        reports.append(report)

    return AnnotationResult(
        features=features,
        feature_names=names,
        reports=reports,
        catalog_size=len(catalog),
    )


# --- scaling ----------------------------------------------------------------


def standardize_features(
    features: np.ndarray, feature_names: Sequence[str]
) -> tuple[np.ndarray, dict[str, Any]]:
    """Put every numeric feature on a comparable scale, robustly.

    CADD phred runs 0-99, conservation about -20 to +10, allele frequency 0 to 1.
    Left raw, the LayerNorm that opens `ntv3_proj` normalises across dimensions
    within one variant, so the largest-magnitude annotation dominates and the
    others are noise around it.

    Median and MAD rather than mean and standard deviation: these distributions
    are long-tailed by construction (CADD exists to make a few variants extreme),
    and a handful of outliers would otherwise set the scale for everything.

    Only values actually present take part in the statistics -- an absent
    annotation is left at zero, which after centring must stay a statement about
    absence rather than a fabricated median. Presence and one-hot columns are
    already 0/1 and are passed through untouched.
    """
    out = features.copy()
    stats: dict[str, Any] = {}
    for j, name in enumerate(feature_names):
        if name.endswith(".present") or "=" in name:
            continue
        present_col = _presence_column_for(j, feature_names)
        mask = features[:, present_col] > 0.5 if present_col is not None else None
        values = features[mask, j] if mask is not None else features[:, j]
        values = values[np.isfinite(values)]
        if values.size == 0:
            stats[name] = {"median": 0.0, "scale": 1.0, "n": 0}
            continue
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        # 1.4826 * MAD estimates the standard deviation of a normal distribution;
        # the floor keeps a constant feature from dividing by zero.
        scale = max(1.4826 * mad, 1e-6)
        if mask is not None:
            out[mask, j] = (features[mask, j] - median) / scale
        else:
            out[:, j] = (features[:, j] - median) / scale
        stats[name] = {"median": median, "scale": scale, "n": int(values.size)}
    return out, stats


def _presence_column_for(j: int, names: Sequence[str]) -> int | None:
    """The presence column of the block `j` belongs to (each block leads with one)."""
    prefix = names[j].split(".", 1)[0]
    for i in range(j, -1, -1):
        if names[i] == f"{prefix}.present":
            return i
    return None


# --- the deliverable --------------------------------------------------------


def build_variant_feature_lookup(
    catalog: VariantCatalog, features: np.ndarray, *, dtype: torch.dtype = torch.float16
) -> dict[int, torch.Tensor]:
    """`{allele_hash: vector}`, exactly the mapping the grammar compiler expects.

    Variants no source matched are left out rather than written as zeros: the
    trunk treats an all-zero vector as "no functional information", which is what
    an unmatched variant honestly is, and omitting it keeps the file to the
    variants that carry something.
    """
    lookup: dict[int, torch.Tensor] = {}
    any_present = features.any(axis=1)
    for row in np.flatnonzero(any_present):
        vh = int(catalog.allele_hash[row])
        lookup[vh] = torch.from_numpy(features[row].copy()).to(dtype)
    return lookup


def check_hit_rates(
    result: AnnotationResult, *, min_hit_rate: float = DEFAULT_MIN_HIT_RATE
) -> list[str]:
    """Flag sources that matched implausibly little of the catalog.

    A source covering every SNV in the genome should match nearly every SNV in
    the catalog. A near-zero hit rate is the signature of the wrong genome build
    or a chromosome naming mismatch, neither of which raises on its own.
    """
    problems: list[str] = []
    for rep in result.reports:
        rate = result.hit_rate(rep.name)
        if rate < min_hit_rate:
            problems.append(
                f"{rep.name}: matched {rep.variants_hit:,} of {result.catalog_size:,} "
                f"catalog variants ({rate:.2%}, below {min_hit_rate:.0%}). Read "
                f"{rep.rows_read:,} rows; skipped {rep.skipped_unknown_chrom:,} on "
                f"unknown chromosome, {rep.skipped_indel:,} as indels, "
                f"{rep.skipped_allele_mismatch:,} on allele mismatch. Usually the "
                f"wrong genome build, or chromosome labels that did not normalise."
            )
    return problems


def write_sidecar(
    path: Path,
    *,
    dataset: str,
    build: str,
    result: AnnotationResult,
    stats: dict[str, Any],
    sources: Iterable[AnnotationSource],
    written: int,
) -> None:
    """Record how the file was made, beside it.

    Not inside it: the compiler takes `k_dim` from the first value of the loaded
    mapping, so a metadata entry sharing that dict would be read as a variant's
    feature vector.
    """
    path.write_text(
        json.dumps(
            {
                "dataset": dataset,
                "genome_build": build,
                "feature_names": result.feature_names,
                "feature_dim": len(result.feature_names),
                "catalog_variants": result.catalog_size,
                "variants_written": written,
                "sources": [
                    {
                        "name": s.name,
                        "path": str(s.path),
                        "snv_only": s.snv_only,
                        "allele_aware": s.allele_aware,
                    }
                    for s in sources
                ],
                "per_source": [
                    {
                        "name": r.name,
                        "rows_read": r.rows_read,
                        "rows_matched": r.rows_matched,
                        "variants_hit": r.variants_hit,
                        "hit_rate": result.hit_rate(r.name),
                        "skipped_unknown_chrom": r.skipped_unknown_chrom,
                        "skipped_indel": r.skipped_indel,
                        "skipped_allele_mismatch": r.skipped_allele_mismatch,
                    }
                    for r in result.reports
                ],
                "scaling": stats,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


# --- automatic CADD download & local lookup cache ---------------------------

CADD_DEFAULT_VERSION = "v1.7"
CADD_DOWNLOAD_BASE = "https://kircherlab.bihealth.org/download/CADD"
CADD_DOWNLOAD_FALLBACK = "https://krishna.gs.washington.edu/download/CADD"
CADD_REST_API_BASE = "https://cadd.bihealth.org/api/v1.0"

#: Upstream CADD v1.7 file registry `(filename, expected_md5_or_None, approx_gb)`.
CADD_UPSTREAM_FILES: dict[tuple[str, str], tuple[str, str | None, float]] = {
    ("GRCh38", "snv"): ("whole_genome_SNVs.tsv.gz", "88577a55f1cd519d44e0f415ba248eb9", 81.5),
    ("GRCh38", "indel"): ("gnomad.genomes.r4.0.indel.tsv.gz", "4b9c685c96d396af4d001c2f7dd9d8f9", 1.2),
    ("GRCh37", "snv"): ("whole_genome_SNVs.tsv.gz", None, 79.4),
    ("GRCh37", "indel"): ("gnomad.genomes.r4.0.indel.tsv.gz", None, 1.1),
}

CADD_AUTO_SPECS = frozenset({"auto", "auto:snv", "auto:indel", "auto:subset", "auto:api"})


def is_cadd_auto_spec(spec: str | Path | None) -> bool:
    if spec is None:
        return False
    s = str(spec).strip().lower()
    return s in CADD_AUTO_SPECS or s == "hf" or s.startswith("hf:")


def default_cadd_cache_dir() -> Path:
    import os

    override = os.environ.get("MULBIO_CADD_CACHE_DIR") or os.environ.get("MULBIO_CACHE_DIR")
    if override:
        base = Path(override).expanduser().resolve()
        return base if base.name == "cadd" else (base / "cadd")
    return Path.home() / ".cache" / "mulbio" / "cadd"


def _normalize_cadd_build(genome_build: str) -> str:
    b = genome_build.strip().upper()
    if b in ("GRCH38", "HG38"):
        return "GRCh38"
    if b in ("GRCH37", "HG19"):
        return "GRCh37"
    raise ValueError(
        f"Unsupported genome build {genome_build!r} for automatic CADD lookup; "
        "expected 'GRCh38' or 'GRCh37'."
    )


def _md5_file_stream(path: Path) -> str:
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _download_resumable_cadd_file(
    url: str,
    dest: Path,
    *,
    expected_md5: str | None = None,
    required_gb: float = 0.0,
    min_free_gb: float = 25.0,
) -> Path:
    """Download `url` to `dest` with byte-level resume (`.part`) and optional MD5 check."""
    import shutil
    import subprocess
    import urllib.request

    if dest.is_file() and dest.stat().st_size > 1024:
        if not expected_md5 or _md5_file_stream(dest) == expected_md5.lower():
            return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(dest.parent).free / (1024**3)
    if required_gb > 0 and (free_gb - required_gb) < min_free_gb:
        raise RuntimeError(
            f"[DISK GUARDRAIL] Downloading CADD table {dest.name} (~{required_gb:.1f} GB) into "
            f"{dest.parent} ({free_gb:.1f} GB free) would drop below the {min_free_gb:.1f} GB floor. "
            "Use `--cadd auto:subset` (or `--annotate-cadd auto:subset`) to fetch & cache only "
            "your cohort's catalog variants instead of the 81.5 GB whole-genome file."
        )

    part = dest.parent / f".part_{dest.name}"
    wget_bin = shutil.which("wget")
    if wget_bin is not None:
        cmd = [
            wget_bin,
            "-c",
            "--retry-connrefused",
            "--waitretry=5",
            "--tries=10",
            "-O",
            str(part),
            url,
        ]
        subprocess.run(cmd, check=True)
    else:
        existing = part.stat().st_size if part.is_file() else 0
        headers = {"User-Agent": "mulbio-cadd-cache/0.1"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=180) as resp:
            code = getattr(resp, "status", 200)
            mode = "ab" if (existing > 0 and code == 206) else "wb"
            with open(part, mode) as out_fh:
                shutil.copyfileobj(resp, out_fh, length=8 * 1024 * 1024)

    if expected_md5:
        got = _md5_file_stream(part)
        if got != expected_md5.lower():
            part.unlink(missing_ok=True)
            raise RuntimeError(
                f"MD5 mismatch on {dest.name}: expected {expected_md5.lower()}, got {got}"
            )
    part.replace(dest)
    return dest


def _read_cached_subset_tsv(cache_tsv: Path) -> dict[tuple[str, int, str, str], tuple[str, str]]:
    """Load `(chrom, pos, ref, alt) -> (raw_score, phred)` from local subset cache TSV."""
    entries: dict[tuple[str, int, str, str], tuple[str, str]] = {}
    if not cache_tsv.is_file():
        return entries
    with gzip.open(cache_tsv, "rt", encoding="utf-8", newline="") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) >= 6:
                entries[(cols[0], int(cols[1]), cols[2].upper(), cols[3].upper())] = (
                    cols[4],
                    cols[5],
                )
    return entries


def _write_cached_subset_tsv(
    cache_tsv: Path,
    build: str,
    version: str,
    entries: Mapping[tuple[str, int, str, str], tuple[str, str]],
) -> Path:
    cache_tsv.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_tsv.parent / f".tmp_{cache_tsv.name}"
    ordered = sorted(
        entries.items(),
        key=lambda kv: (normalize_chrom(kv[0][0]) or 999, kv[0][1], kv[0][2], kv[0][3]),
    )
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as fh:
        fh.write(f"## CADD {build}-{version} MulBio local subset lookup cache\n")
        fh.write("#Chrom\tPos\tRef\tAlt\tRawScore\tPHRED\n")
        for (c_s, pos_i, ref_s, alt_s), (raw_s, phred_s) in ordered:
            fh.write(f"{c_s}\t{pos_i}\t{ref_s}\t{alt_s}\t{raw_s}\t{phred_s}\n")
    tmp.replace(cache_tsv)
    return cache_tsv


def _populate_cadd_subset_cache(
    *,
    catalog_path: Path,
    cache_tsv: Path,
    build: str,
    version: str,
    remote_snv_url: str,
    api_base: str = CADD_REST_API_BASE,
    api_max_variants: int = 5000,
    api_pause_sec: float = 0.12,
) -> Path:
    """Fetch & cache CADD scores strictly for uncached SNVs in `catalog_path`."""
    import shutil
    import subprocess
    import time
    import urllib.error
    import urllib.request

    cat = load_variant_catalog(catalog_path, verify_hashes=False)
    existing = _read_cached_subset_tsv(cache_tsv)

    id_to_bare = {
        **{i: str(i) for i in range(1, 23)},
        23: "X",
        24: "Y",
        25: "MT",
    }
    needed: list[tuple[str, int, str, str]] = []
    for i in range(len(cat)):
        ref_s, alt_s = cat.ref[i], cat.alt[i]
        if len(ref_s) != 1 or len(alt_s) != 1:
            continue
        c_str = id_to_bare.get(int(cat.chrom_id[i]))
        if not c_str:
            continue
        key = (c_str, int(cat.pos[i]), ref_s, alt_s)
        if key not in existing:
            needed.append(key)

    needed = sorted(set(needed), key=lambda k: (normalize_chrom(k[0]) or 999, k[1], k[2], k[3]))
    if not needed:
        if not cache_tsv.is_file():
            _write_cached_subset_tsv(cache_tsv, build, version, existing)
        print(f"[CADD-CACHE] All {len(existing):,} catalog SNV(s) already cached in {cache_tsv}")
        return cache_tsv

    tabix_bin = shutil.which("tabix")
    fetched_new = 0

    if tabix_bin is not None and remote_snv_url.startswith(("http://", "https://", "file://")):
        # Stream remote tabix range queries in batches of 250 regions without pulling 81.5 GB
        regions = sorted({f"{c}:{p}-{p}" for c, p, _, _ in needed})
        needed_set = set(needed)
        print(
            f"[CADD-CACHE] Querying {len(needed):,} uncached SNV(s) across {len(regions):,} loci "
            f"via tabix -> {remote_snv_url}"
        )
        batch_sz = 250
        for b0 in range(0, len(regions), batch_sz):
            chunk_regs = regions[b0 : b0 + batch_sz]
            proc = subprocess.run(
                [tabix_bin, remote_snv_url, *chunk_regs],
                cwd=str(cache_tsv.parent),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                for ln in proc.stdout.splitlines():
                    cols = ln.split("\t")
                    if len(cols) >= 6:
                        k = (cols[0].removeprefix("chr"), int(cols[1]), cols[2].upper(), cols[3].upper())
                        if k in needed_set and k not in existing:
                            existing[k] = (cols[4], cols[5])
                            fetched_new += 1
        needed = [k for k in needed if k not in existing]

    if needed:
        if len(needed) > api_max_variants:
            raise RuntimeError(
                f"Cohort has {len(needed):,} uncached SNVs (above the {api_max_variants:,}-variant "
                "polite CADD REST API cap) and `tabix` is not installed on PATH. Either install "
                "`tabix` (`apt-get install tabix` / `brew install htslib`) for fast indexed range "
                "streaming, or pass `--cadd auto` to download the offline whole-genome CADD file."
            )
        ver_tag = f"{build}-{version}"
        print(
            f"[CADD-CACHE] Querying {len(needed):,} uncached SNV(s) via CADD REST API ({ver_tag})..."
        )
        for idx, (c_str, pos_i, ref_s, alt_s) in enumerate(needed, start=1):
            url = f"{api_base.rstrip('/')}/{ver_tag}/{c_str}:{pos_i}_{ref_s}_{alt_s}"
            req = urllib.request.Request(
                url, headers={"Accept": "application/json", "User-Agent": "mulbio-cadd-cache/0.1"}
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(payload, list):
                    for item in payload:
                        if not isinstance(item, dict):
                            continue
                        r_ref = str(item.get("Ref") or item.get("ref") or "").upper()
                        r_alt = str(item.get("Alt") or item.get("alt") or "").upper()
                        raw_v = item.get("RawScore", item.get("raw"))
                        phr_v = item.get("PHRED", item.get("phred"))
                        if r_ref == ref_s and r_alt == alt_s and raw_v is not None and phr_v is not None:
                            existing[(c_str, pos_i, ref_s, alt_s)] = (str(raw_v), str(phr_v))
                            fetched_new += 1
                            break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                pass
            if idx < len(needed) and api_pause_sec > 0:
                time.sleep(api_pause_sec)

    _write_cached_subset_tsv(cache_tsv, build, version, existing)
    print(
        f"[CADD-CACHE] Cached +{fetched_new:,} new SNV score(s) ({len(existing):,} total) -> {cache_tsv}"
    )
    return cache_tsv


def ensure_cadd_table(
    spec: str | Path,
    *,
    genome_build: str,
    catalog_path: Path | None = None,
    cache_dir: Path | None = None,
    version: str = CADD_DEFAULT_VERSION,
    base_url: str = CADD_DOWNLOAD_BASE,
    api_base: str = CADD_REST_API_BASE,
    min_free_gb: float = 25.0,
) -> AnnotationSource:
    """Resolve a local CADD path or download/cache an `"auto"` CADD v1.7 lookup table.

    Accepted `spec` values:
      - Local file path (`/path/to/whole_genome_SNVs.tsv.gz`): used directly.
      - `"auto"` or `"auto:snv"`: downloads & caches CADD whole-genome SNVs (+ `.tbi`)
        into `~/.cache/mulbio/cadd/<build>-<version>/whole_genome_SNVs.tsv.gz`.
      - `"auto:indel"`: downloads & caches precomputed gnomAD v4 indel scores (~1.2 GB)
        with `snv_only=False`.
      - `"auto:subset"` or `"auto:api"`: builds/updates a compact cohort-scoped TSV
        (`cached_lookup_SNVs.tsv.gz`) strictly for the SNVs in `catalog_path` via
        remote `tabix` or the CADD REST API, avoiding an 81.5 GB download.
    """
    raw_spec = str(spec).strip()
    low_spec = raw_spec.lower()
    if low_spec == "hf" or low_spec.startswith("hf:"):
        from mulbio.hub import download_cadd_from_hf

        hf_path = download_cadd_from_hf(raw_spec, cache_dir=cache_dir)
        return cadd_source(hf_path)
    if low_spec not in CADD_AUTO_SPECS:
        local_p = Path(raw_spec).expanduser()
        return cadd_source(local_p)

    norm_build = _normalize_cadd_build(genome_build)
    root = (Path(cache_dir).expanduser().resolve() if cache_dir else default_cadd_cache_dir()) / f"{norm_build}-{version}"
    root.mkdir(parents=True, exist_ok=True)

    if low_spec in ("auto:subset", "auto:api"):
        if catalog_path is None or not Path(catalog_path).is_file():
            raise ValueError(
                f"CADD mode {raw_spec!r} requires an existing `unique_variants.tsv.gz` catalog_path."
            )
        snv_fname, _, _ = CADD_UPSTREAM_FILES[(norm_build, "snv")]
        remote_snv = f"{base_url.rstrip('/')}/{version}/{norm_build}/{snv_fname}"
        subset_tsv = root / "cached_lookup_SNVs.tsv.gz"
        _populate_cadd_subset_cache(
            catalog_path=Path(catalog_path),
            cache_tsv=subset_tsv,
            build=norm_build,
            version=version,
            remote_snv_url=remote_snv,
            api_base=api_base,
        )
        return cadd_source(subset_tsv)

    part = "indel" if low_spec == "auto:indel" else "snv"
    fname, exp_md5, approx_gb = CADD_UPSTREAM_FILES[(norm_build, part)]
    if version != CADD_DEFAULT_VERSION:
        exp_md5 = None

    file_url = f"{base_url.rstrip('/')}/{version}/{norm_build}/{fname}"
    dest_tsv = root / fname
    print(f"[CADD-CACHE] Ensuring CADD {norm_build}-{version} ({part}) -> {dest_tsv}")
    try:
        _download_resumable_cadd_file(
            file_url,
            dest_tsv,
            expected_md5=exp_md5,
            required_gb=approx_gb,
            min_free_gb=min_free_gb,
        )
    except Exception as primary_err:
        if base_url.rstrip("/") == CADD_DOWNLOAD_FALLBACK.rstrip("/"):
            raise
        fallback_url = f"{CADD_DOWNLOAD_FALLBACK.rstrip('/')}/{version}/{norm_build}/{fname}"
        print(f"[CADD-CACHE] Primary mirror failed ({primary_err}); retrying UW fallback -> {fallback_url}")
        file_url = fallback_url
        _download_resumable_cadd_file(
            file_url,
            dest_tsv,
            expected_md5=exp_md5,
            required_gb=approx_gb,
            min_free_gb=min_free_gb,
        )
    # Also fetch the small (~2.6 MB) tabix `.tbi` index best-effort for fast locus queries
    tbi_dest = Path(f"{dest_tsv}.tbi")
    if not tbi_dest.is_file():
        try:
            _download_resumable_cadd_file(
                f"{file_url}.tbi", tbi_dest, expected_md5=None, required_gb=0.01, min_free_gb=0.1
            )
        except Exception:
            pass

    src = cadd_source(dest_tsv)
    if part == "indel":
        return AnnotationSource(
            name="cadd_indel",
            path=dest_tsv,
            chrom_column=src.chrom_column,
            pos_column=src.pos_column,
            ref_column=src.ref_column,
            alt_column=src.alt_column,
            numeric=src.numeric,
            snv_only=False,
        )
    return src
