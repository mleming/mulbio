#!/usr/bin/env python3
"""Download MIMIC-IV v3.1 (and optional MIMIC-IV-Note v2.2) into datasets/mimic_iv/1_raw."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

DATASETS_DIR = Path(__file__).resolve().parents[1]
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

from _download_utils import cohort_raw_dir, download_wget_mirror  # noqa: E402

MIMIC_IV_URL = "https://physionet.org/files/mimiciv/3.1/"
MIMIC_NOTE_URL = "https://physionet.org/files/mimic-iv-note/2.2/"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=None, help="Override datasets/mimic_iv/1_raw.")
    parser.add_argument("--user", default=None, help="PhysioNet username if ~/.netrc is not set.")
    parser.add_argument("--include-notes", action="store_true", help="Also pull MIMIC-IV-Note v2.2.")
    parser.add_argument("--notes-only", action="store_true", help="Only pull MIMIC-IV-Note v2.2.")
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA256SUMS.txt verification.")
    args = parser.parse_args()

    raw_dir = cohort_raw_dir(__file__, args.dest)

    if not args.notes_only:
        download_wget_mirror(
            url=MIMIC_IV_URL,
            dest_dir=raw_dir,
            user=args.user,
            verify_checksums=not args.no_verify,
            manifest_tag="mimiciv_3.1",
        )

    if args.include_notes or args.notes_only:
        download_wget_mirror(
            url=MIMIC_NOTE_URL,
            dest_dir=raw_dir,
            user=args.user,
            verify_checksums=not args.no_verify,
            manifest_tag="mimic_iv_note_2.2",
        )


if __name__ == "__main__":
    main()