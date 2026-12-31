"""One row per DENTEX image, with duplicates linked into groups.

The subsets reuse X-rays under unrelated file names, so identity has to come from the pixels.
Images of one group must never be separated by a train/validation/test split.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from dental_vision.data.dentex import XrayRecord

PHASH_SIDE = 16  # Produces 256 bits. All panoramics look alike, so 64 bits separate them poorly.

# Largest perceptual-hash distance, in bits, still treated as the same X-ray. Measured on 300
# DENTEX images: recompression, resizing, brightness and contrast changes and 1% crops move the
# hash by at most 38 bits. The closest pair showing different patients is 46 bits apart.
MAX_NEAR_DUPLICATE_DISTANCE = 40


@dataclass(frozen=True, slots=True)
class Fingerprint:
    pixel_sha256: str
    phash: str


def fingerprint(path: Path) -> Fingerprint:
    """Hash decoded grayscale pixels, so file format and metadata make no difference."""
    with Image.open(path) as image:
        gray = image.convert("L")
    digest = hashlib.sha256(f"{gray.width}x{gray.height}:".encode())
    digest.update(gray.tobytes())
    return Fingerprint(digest.hexdigest(), str(imagehash.phash(gray, hash_size=PHASH_SIDE)))


def build_manifest(records: Sequence[XrayRecord], *, workers: int = 8) -> pd.DataFrame:
    """Fingerprint every X-ray and assign it a duplicate group.

    ``workers`` counts processes, which measured twice as fast as threads; 1 stays in-process.
    """
    paths = [record.image_path for record in records]
    if workers == 1:
        prints = [fingerprint(path) for path in paths]
    else:
        with ProcessPoolExecutor(workers) as pool:
            prints = list(pool.map(fingerprint, paths, chunksize=16))
    return pd.DataFrame(
        {
            "subset": [str(record.subset) for record in records],
            "file_name": [record.image_path.name for record in records],
            "width": [record.width for record in records],
            "height": [record.height for record in records],
            "pixel_sha256": [p.pixel_sha256 for p in prints],
            "phash": [p.phash for p in prints],
            "group": group_duplicates(prints),
        }
    )


def group_duplicates(
    prints: Sequence[Fingerprint], *, max_distance: int = MAX_NEAR_DUPLICATE_DISTANCE
) -> list[str]:
    """Return a group id per image; images linked by a chain of matches share a group.

    The id comes from the group's smallest pixel hash, so it does not depend on input order.
    """
    phash_by_pixels = {p.pixel_sha256: p.phash for p in prints}
    distinct = sorted(phash_by_pixels)
    bits = np.array(
        [np.frombuffer(bytes.fromhex(phash_by_pixels[sha]), np.uint8) for sha in distinct]
    )

    parent = list(range(len(distinct)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(distinct)):
        distances = np.bitwise_count(bits[i] ^ bits[i + 1 :]).sum(axis=1)
        for offset in np.flatnonzero(distances <= max_distance):
            low, high = sorted((root(i), root(i + 1 + int(offset))))
            parent[high] = low

    group_of = {sha: distinct[root(i)][:12] for i, sha in enumerate(distinct)}
    return [group_of[p.pixel_sha256] for p in prints]


def subset_overlap(manifest: pd.DataFrame) -> pd.DataFrame:
    """Count the groups present in each pair of subsets; the diagonal is each subset's own."""
    order = manifest["subset"].unique()
    present = pd.crosstab(manifest["group"], manifest["subset"]).gt(0).astype(int)[order]
    return present.T.dot(present).rename_axis(index=None, columns=None)
