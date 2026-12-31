"""Extract the downloaded DENTEX archives: python scripts/extract_data.py [--force]"""

import argparse
import logging
import sys
from pathlib import Path
from zipfile import BadZipFile

from dental_vision.data.extract import ExtractionError, extract_dentex

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DATA_DIR / "raw" / "DENTEX")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "interim" / "dentex")
    parser.add_argument("--force", action="store_true", help="rebuild existing directories")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        extract_dentex(args.raw_dir, args.out_dir, force=args.force)
    except (ExtractionError, BadZipFile) as error:
        logging.error("extraction failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
