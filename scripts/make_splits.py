"""Assign every DENTEX image to a split: python scripts/make_splits.py"""

import argparse
from pathlib import Path

import pandas as pd

from dental_vision.data.dentex import Subset, load_subset
from dental_vision.data.splits import make_splits

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/interim/dentex")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/interim/manifest.csv")
    parser.add_argument("--same-patient", type=Path, default=ROOT / "splits/same_patient.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "splits/dentex.csv")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    splits = make_splits(
        pd.read_csv(args.manifest),
        pd.read_csv(args.same_patient),
        load_subset(args.data_dir, Subset.DISEASE),
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    splits.to_csv(args.out, index=False, lineterminator="\n")
    print(pd.crosstab(splits["subset"], splits["split"]))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
