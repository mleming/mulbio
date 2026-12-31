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
                chrom = int(row["chrom"])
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
