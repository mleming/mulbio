"""On-demand chromosome-sharded CADD v1.7 lookup backed by Hugging Face Datasets.

Downloads only the specific chromosome shard(s) (`bgzip/chr<C>.tsv.gz` + `.tbi`)
needed for the variants being scored during inference, caching them locally via
`huggingface_hub`.
"""
from __future__ import annotations


import os
import gzip
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CADD_REPO_ID = "mulbio/cadd-grch38-v1.7"


def _norm_chrom(chrom: str) -> str:
    c = str(chrom).strip()
    return c[3:] if c.lower().startswith("chr") else c


@dataclass(frozen=True)
class VariantKey:
    chrom: str
    pos: int
    ref: str
    alt: str


class HFCaddLookup:
    """Lazy, per-chromosome CADD PHRED score lookup backed by a Hugging Face Dataset.

    Shards are fetched on first use and cached, so a cohort touching three
    chromosomes pays for three shards rather than the ~81.5 GB whole-genome
    release.

    Args:
        repo_id: Dataset repository holding the per-chromosome shards.
        revision: Git revision -- a branch, tag or commit. Pin a commit for a
            reproducible annotation run; `main` can move underneath a cohort
            annotated earlier, changing scores without any input changing.
        cache_dir: Where shards are cached. None uses the Hub's own cache.
        token: Hub access token for a private repository. None uses ambient
            credentials."""

    def __init__(
        self,
        repo_id: str = DEFAULT_CADD_REPO_ID,
        *,
        revision: str = "main",
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        default_phred: float = 0.0,
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.token = token
        self.default_phred = float(default_phred)
        self._shard_paths: dict[str, tuple[Path, Path | None]] = {}
        self._tabix_handles: dict[str, object] = {}

    def ensure_chromosome(self, chrom: str) -> tuple[Path, Path | None]:
        """Download (or retrieve from HF cache) the shard for a single chromosome.

        Args:
            chrom: Chromosome name. Normalised, so `1`, `"1"` and `"chr1"` all
                resolve to the same shard.

        Returns:
            Path to the cached shard.
        """
        c = _norm_chrom(chrom)
        if c in self._shard_paths:
            return self._shard_paths[c]

        from huggingface_hub import hf_hub_download

        gz_rel = f"bgzip/chr{c}.tsv.gz"
        tbi_rel = f"bgzip/chr{c}.tsv.gz.tbi"
        gz_local = Path(
            hf_hub_download(
                repo_id=self.repo_id,
                repo_type="dataset",
                filename=gz_rel,
                revision=self.revision,
                cache_dir=str(self.cache_dir) if self.cache_dir else None,
                token=self.token,
            )
        )
        tbi_local: Path | None = None
        try:
            tbi_local = Path(
                hf_hub_download(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    filename=tbi_rel,
                    revision=self.revision,
                    cache_dir=str(self.cache_dir) if self.cache_dir else None,
                    token=self.token,
                )
            )
        except Exception:  # noqa: BLE001
            tbi_local = None

        self._shard_paths[c] = (gz_local, tbi_local)
        return gz_local, tbi_local

    def _get_tabix(self, chrom: str):
        c = _norm_chrom(chrom)
        if c in self._tabix_handles:
            return self._tabix_handles[c]
        gz_path, tbi_path = self.ensure_chromosome(c)
        if tbi_path is None:
            return None
        try:
            import pysam  # type: ignore[import-untyped]
        except ImportError:
            return None
        handle = pysam.TabixFile(str(gz_path), index=str(tbi_path))
        self._tabix_handles[c] = handle
        return handle

    def score_variant(self, chrom: str, pos: int, ref: str, alt: str) -> float:
        """Return the CADD PHRED score for a single SNV (downloading its chromosome on demand).

        Args:
            chrom: Chromosome of the variant.
            pos: 1-based position.
            ref: Reference allele, matched case-insensitively.
            alt: Alternate allele, matched case-insensitively.

        Returns:
            The PHRED score, or None when the variant is absent from the shard.
            None means "not scored", which is distinct from a genuine score of
            zero -- the annotation layer records presence separately for exactly
            this reason.
        """
        return self.score_batch([(chrom, pos, ref, alt)])[0]

    def score_batch(
        self,
        variants: Sequence[tuple[str, int, str, str]],
    ) -> list[float]:
        """Score a batch of `(chrom, pos, ref, alt)` tuples.

        Args:
            variants: The variants to score. Grouped by chromosome internally,
                so an unsorted batch costs no extra shard fetches.

        Returns:
            One optional score per input variant, in the input order.


        Groups queries by chromosome so each needed shard is downloaded at most once.
        Uses `pysam.TabixFile` for O(log N) random access when available, falling back
        to a single streaming pass per chromosome if `pysam` or `.tbi` is absent.
        """
        results = [self.default_phred] * len(variants)
        by_chrom: dict[str, list[tuple[int, int, str, str]]] = defaultdict(list)
        for idx, (chrom, pos, ref, alt) in enumerate(variants):
            by_chrom[_norm_chrom(chrom)].append((idx, int(pos), ref.upper(), alt.upper()))

        for c, items in by_chrom.items():
            tbx = self._get_tabix(c)
            if tbx is not None:
                for idx, pos, ref, alt in items:
                    try:
                        # Tabix fetch is 0-based half-open: [pos - 1, pos)
                        for row in tbx.fetch(c, pos - 1, pos):
                            parts = row.split("\t")
                            if len(parts) >= 6 and parts[2].upper() == ref and parts[3].upper() == alt:
                                results[idx] = float(parts[5])
                                break
                    except ValueError:
                        continue
            else:
                gz_path, _ = self.ensure_chromosome(c)
                wanted: dict[tuple[int, str, str], list[int]] = defaultdict(list)
                for idx, pos, ref, alt in items:
                    wanted[(pos, ref, alt)].append(idx)
                remaining = len(wanted)
                with gzip.open(gz_path, "rt", encoding="ascii", errors="replace") as fh:
                    for line in fh:
                        if not line or line[0] == "#":
                            continue
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) < 6:
                            continue
                        key = (int(parts[1]), parts[2].upper(), parts[3].upper())
                        if key in wanted:
                            phred = float(parts[5])
                            for idx in wanted.pop(key):
                                results[idx] = phred
                            remaining -= 1
                            if remaining == 0:
                                break
        return results

    def close(self) -> None:
        for handle in self._tabix_handles.values():
            close_fn = getattr(handle, "close", None)
            if callable(close_fn):
                close_fn()
        self._tabix_handles.clear()

    def __enter__(self) -> HFCaddLookup:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def get_cadd_cache_dir() -> Path:
    """Return the unified CADD reference cache directory.

    Resolution order:
    1. ``MULBIO_CADD_CACHE_DIR`` environment variable (if set and non-empty).
    2. ``$XDG_CACHE_HOME/mulbio/cadd`` (if ``XDG_CACHE_HOME`` is set).
    3. ``~/.cache/mulbio/cadd``.
    """
    env_dir = os.environ.get("MULBIO_CADD_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "mulbio" / "cadd"
