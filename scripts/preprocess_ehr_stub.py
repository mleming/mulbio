"""Template ETL script converting local credentialed MIMIC-IV / eICU tables into EHRSequenceDataset shards.

Note: Raw credentialed PhysioNet data is governed by DUA and must NEVER be committed to git or uploaded publicly.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert local MIMIC-IV / eICU CSVs to MulBio event tensors.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Local directory holding DUA-governed tables.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Local scratch directory for processed shards.")
    args = parser.parse_args()
    print(f"[MulBio EHR ETL] Reading {args.input_dir} -> Writing tokenized sequences to {args.output_dir}")


if __name__ == "__main__":
    main()
