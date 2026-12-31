#!/usr/bin/env python3
"""Download eICU-CRD v2.0 (or open demo v2.0.1) into datasets/eicu/1_raw."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

DATASETS_DIR = Path(__file__).resolve().parents[1]
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

from _download_utils import cohort_raw_dir, download_wget_mirror  # noqa: E402

EICU_FULL_URL = "https://physionet.org/files/eicu-crd/2.0/"
EICU_DEMO_URL = "https://physionet.org/files/eicu-crd-demo/2.0.1/"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest", type=Path, default=None, help="Override datasets/eicu/1_raw."
    )
    parser.add_argument(
        "--user", default=None, help="PhysioNet username if ~/.netrc is not set."
    )
    parser.add_argument(
        "--demo", action="store_true", help="Pull open-access eICU-CRD Demo v2.0.1."
    )
    parser.add_argument(
        "--no-verify", action="store_true", help="Skip SHA256SUMS.txt verification."
    )
    args = parser.parse_args()

    raw_dir = cohort_raw_dir(__file__, args.dest)
    url = EICU_DEMO_URL if args.demo else EICU_FULL_URL
    download_wget_mirror(
        url=url,
        dest_dir=raw_dir,
        requires_auth=not args.demo,
        user=args.user,
        verify_checksums=not args.no_verify,
    )


if __name__ == "__main__":
    main()
