"""Typed, validated access to the extracted DENTEX dataset.

The subsets are labelled at different depths (quadrant, tooth, finding) and number their
classes differently: class 0 is quadrant 2 in the quadrant subset but quadrant 1 elsewhere.
Class ids are therefore always resolved through each file's own category table.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from PIL import Image

from dental_vision.data.fdi import QUADRANTS, to_fdi


class LabelError(ValueError):
    """A label file is inconsistent with itself or with the images it describes."""


class Subset(StrEnum):
    QUADRANT = "quadrant"
    ENUMERATION = "enumeration"
    DISEASE = "disease"
    UNLABELLED = "unlabelled"
    VALIDATION = "validation"
    TEST = "test"


class Finding(StrEnum):
    CARIES = "Caries"
    DEEP_CARIES = "Deep Caries"
    PERIAPICAL_LESION = "Periapical Lesion"
    IMPACTED = "Impacted"


@dataclass(frozen=True, slots=True)
class Box:
    """Pixel box given by its top-left and bottom-right corners."""

    x1: float
    y1: float
    x2: float
    y2: float

    def is_valid_in(self, width: int, height: int) -> bool:
        return 0 <= self.x1 < self.x2 <= width and 0 <= self.y1 < self.y2 <= height


@dataclass(frozen=True, slots=True)
class Annotation:
    """One labelled region. ``tooth`` (FDI) and ``finding`` are None if the subset lacks them.

    A tooth with several findings has one annotation per finding.
    """

    box: Box
    quadrant: int
    tooth: int | None = None
    finding: Finding | None = None


@dataclass(frozen=True, slots=True)
class XrayRecord:
    """One X-ray. ``annotations`` is None if labels are unavailable, () if none were drawn."""

    subset: Subset
    image_path: Path
    width: int
    height: int
    annotations: tuple[Annotation, ...] | None


@dataclass(frozen=True)
class _ClassField:
    id_key: str
    table_key: str


@dataclass(frozen=True)
class _Schema:
    quadrant: _ClassField
    position: _ClassField | None = None
    finding: _ClassField | None = None


_LEVELS = tuple(_ClassField(f"category_id_{i}", f"categories_{i}") for i in (1, 2, 3))

# Subsets missing here load without annotations. That includes the test set on purpose: its
# labels stay sealed, and no code reads them, until models and thresholds are frozen.
_SCHEMAS = {
    Subset.QUADRANT: _Schema(_ClassField("category_id", "categories")),
    Subset.ENUMERATION: _Schema(*_LEVELS[:2]),
    Subset.DISEASE: _Schema(*_LEVELS),
    Subset.VALIDATION: _Schema(*_LEVELS),
}


def load_subset(root: Path, subset: Subset) -> list[XrayRecord]:
    """Load one subset from the output of ``extract_dentex``, sorted by file name.

    Raises ``LabelError`` if labels and images disagree or any annotation is invalid.
    """
    sizes = _read_image_sizes(root / subset / "images")
    schema = _SCHEMAS.get(subset)
    annotations = _load_annotations(root / subset / "labels", schema, sizes) if schema else {}
    return [
        XrayRecord(subset, path, width, height, annotations.get(path.name))
        for path, (width, height) in sorted(sizes.items())
    ]


def _read_image_sizes(image_dir: Path) -> dict[Path, tuple[int, int]]:
    sizes = {}
    for path in image_dir.iterdir():
        with Image.open(path) as image:  # Reads the header only, not the pixels.
            sizes[path] = image.size
    if not sizes:
        raise LabelError(f"{image_dir} contains no images")
    return sizes


def _load_annotations(
    label_dir: Path, schema: _Schema, sizes: dict[Path, tuple[int, int]]
) -> dict[str, tuple[Annotation, ...]]:
    label_files = list(label_dir.glob("*.json"))
    if len(label_files) != 1:
        raise LabelError(f"expected one label file in {label_dir}, found {len(label_files)}")
    try:
        raw = json.loads(label_files[0].read_text(encoding="utf-8"))
        return _parse(raw, schema, {path.name: size for path, size in sizes.items()})
    except KeyError as error:
        raise LabelError(f"{label_files[0].name}: missing key {error}") from error
    except ValueError as error:
        raise LabelError(f"{label_files[0].name}: {error}") from error


def _parse(
    raw: dict[str, Any], schema: _Schema, sizes: dict[str, tuple[int, int]]
) -> dict[str, tuple[Annotation, ...]]:
    images = {image["id"]: image for image in raw["images"]}
    _check_images(raw["images"], sizes)
    decoder = _Decoder(raw, schema)

    by_image: dict[int, list[Annotation]] = defaultdict(list)
    for item in raw["annotations"]:
        if item["image_id"] not in images:
            raise ValueError(f"annotation {item['id']} refers to unknown image {item['image_id']}")
        annotation = decoder.decode(item)
        width, height = sizes[images[item["image_id"]]["file_name"]]
        if not annotation.box.is_valid_in(width, height):
            raise ValueError(f"annotation {item['id']} has an invalid box {item['bbox']}")
        by_image[item["image_id"]].append(annotation)

    return {image["file_name"]: tuple(by_image[id_]) for id_, image in images.items()}


def _check_images(images: list[dict[str, Any]], sizes: dict[str, tuple[int, int]]) -> None:
    for key in ("id", "file_name"):
        if repeated := _repeated(image[key] for image in images):
            raise ValueError(f"image {key} used more than once: {repeated[0]!r}")
    if difference := {image["file_name"] for image in images} ^ sizes.keys():
        raise ValueError(
            f"{len(difference)} images are only on disk or only in the labels, "
            f"first: {min(difference)!r}"
        )
    for image in images:
        if (image["width"], image["height"]) != sizes[image["file_name"]]:
            raise ValueError(f"{image['file_name']}: labelled size differs from the image")


def _repeated(values: Iterable[Any]) -> list[Any]:
    return [value for value, count in Counter(values).items() if count > 1]


class _Decoder:
    """Turns raw annotations into typed ones using the category tables of one label file."""

    def __init__(self, raw: dict[str, Any], schema: _Schema) -> None:
        self._schema = schema
        self._names = {
            field.id_key: {row["id"]: str(row["name"]) for row in raw[field.table_key]}
            for field in (schema.quadrant, schema.position, schema.finding)
            if field is not None
        }

    def decode(self, item: dict[str, Any]) -> Annotation:
        x, y, width, height = item["bbox"]
        quadrant = int(self._name(item, self._schema.quadrant))
        if quadrant not in QUADRANTS:
            raise ValueError(f"annotation {item['id']} has unknown quadrant {quadrant}")
        tooth = finding = None
        if self._schema.position:
            tooth = to_fdi(quadrant, int(self._name(item, self._schema.position)))
        if self._schema.finding:
            finding = Finding(self._name(item, self._schema.finding))
        return Annotation(Box(x, y, x + width, y + height), quadrant, tooth, finding)

    def _name(self, item: dict[str, Any], field: _ClassField) -> str:
        names, class_id = self._names[field.id_key], item[field.id_key]
        if class_id not in names:
            raise ValueError(f"annotation {item['id']} has unknown {field.id_key} {class_id}")
        return names[class_id]
