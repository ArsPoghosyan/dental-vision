"""Fingerprint all DENTEX images and link duplicates: python scripts/build_manifest.py"""

import argparse
from pathlib import Path

from dental_vision.data.dentex import Subset, load_subset
from dental_vision.data.manifest import build_manifest, subset_overlap

INTERIM_DIR = Path(__file__).resolve().parents[1] / "data" / "interim"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=INTERIM_DIR / "dentex")
    parser.add_argument("--out", type=Path, default=INTERIM_DIR / "manifest.csv")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    records = [record for subset in Subset for record in load_subset(args.data_dir, subset)]
    manifest = build_manifest(records, workers=args.workers)
    manifest.to_csv(args.out, index=False, lineterminator="\n")

    print(f"{len(manifest)} images, {manifest['group'].nunique()} distinct X-rays")
    print(f"\nDistinct X-rays shared between subsets:\n{subset_overlap(manifest)}")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
