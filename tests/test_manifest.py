from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageEnhance

from dental_vision.data.dentex import Subset, XrayRecord
from dental_vision.data.manifest import (
    PHASH_SIDE,
    Fingerprint,
    build_manifest,
    fingerprint,
    group_duplicates,
    subset_overlap,
)


def scan(seed: int) -> Image.Image:
    """A smooth random image; unlike noise, it survives resizing the way an X-ray does."""
    coarse = np.random.default_rng(seed).integers(0, 256, (24, 48), dtype=np.uint8)
    return Image.fromarray(coarse).resize((480, 240), Image.Resampling.BICUBIC)


def save(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def record(subset: Subset, path: Path) -> XrayRecord:
    with Image.open(path) as image:
        return XrayRecord(subset, path, *image.size, annotations=None)


def with_bits_set(count: int, sha: str) -> Fingerprint:
    total = PHASH_SIDE**2
    return Fingerprint(sha, f"{(1 << count) - 1:0{total // 4}x}")


def test_pixel_hash_ignores_file_format_and_colour_mode(tmp_path):
    png = fingerprint(save(scan(0), tmp_path / "a.png"))
    bmp = fingerprint(save(scan(0).convert("RGB"), tmp_path / "b.bmp"))
    assert png == bmp


def test_pixel_hash_includes_the_shape(tmp_path):
    wide = fingerprint(save(Image.new("L", (40, 10)), tmp_path / "wide.png"))
    tall = fingerprint(save(Image.new("L", (10, 40)), tmp_path / "tall.png"))
    assert wide.pixel_sha256 != tall.pixel_sha256


@pytest.mark.parametrize(
    "edit",
    [
        lambda image: image.resize((240, 120)),
        lambda image: ImageEnhance.Brightness(image).enhance(1.1),
    ],
    ids=["resized", "brighter"],
)
def test_edited_copies_share_a_group_but_other_images_do_not(tmp_path, edit):
    original, copy, other = (
        fingerprint(save(image, tmp_path / f"{i}.png"))
        for i, image in enumerate([scan(0), edit(scan(0)), scan(1)])
    )
    assert original.pixel_sha256 != copy.pixel_sha256
    groups = group_duplicates([original, copy, other])
    assert groups[0] == groups[1] != groups[2]


def test_distance_limit_is_inclusive():
    prints = [with_bits_set(0, "a"), with_bits_set(5, "b")]
    assert len(set(group_duplicates(prints, max_distance=5))) == 1
    assert len(set(group_duplicates(prints, max_distance=4))) == 2


def test_matches_are_chained():
    ends_only = [with_bits_set(0, "a"), with_bits_set(8, "c")]
    linked = [*ends_only, with_bits_set(4, "b")]
    assert len(set(group_duplicates(ends_only, max_distance=4))) == 2
    assert len(set(group_duplicates(linked, max_distance=4))) == 1


def test_group_ids_do_not_depend_on_order():
    prints = [with_bits_set(n, sha) for n, sha in [(0, "d"), (2, "b"), (90, "c"), (91, "a")]]
    forward = group_duplicates(prints, max_distance=4)
    backward = group_duplicates(prints[::-1], max_distance=4)
    assert forward == backward[::-1] == ["b", "b", "a", "a"]


def test_manifest_links_copies_across_subsets(tmp_path):
    records = [
        record(Subset.ENUMERATION, save(scan(0), tmp_path / "enumeration/train_7.png")),
        record(Subset.ENUMERATION, save(scan(1), tmp_path / "enumeration/train_8.png")),
        record(Subset.TEST, save(scan(0), tmp_path / "test/test_3.png")),
    ]
    manifest = build_manifest(records, workers=1)

    assert list(manifest["file_name"]) == ["train_7.png", "train_8.png", "test_3.png"]
    assert manifest["group"][0] == manifest["group"][2] != manifest["group"][1]
    overlap = subset_overlap(manifest)
    assert overlap.loc["enumeration", "enumeration"] == 2
    assert overlap.loc["enumeration", "test"] == 1
