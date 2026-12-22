"""Template ETL script preparing OASIS-3 / ABIDE 3D T1w NIfTI scans for ImagingJEPA pretraining."""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Skull-strip, MNI-register, and chunk NIfTI scans for MulBio.")
    parser.add_argument("--bids-dir", type=Path, required=True, help="Local BIDS / OASIS / ABIDE root folder.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output tensor directory.")
    args = parser.parse_args()
    print(f"[MulBio Neuro ETL] Processing NIfTI volumes in {args.bids_dir} -> {args.output_dir}")


if __name__ == "__main__":
    main()
