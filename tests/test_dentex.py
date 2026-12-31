import json
from pathlib import Path

import pytest
from PIL import Image

from dental_vision.data.dentex import Annotation, Box, Finding, LabelError, Subset, load_subset
from dental_vision.data.extract import SEALED_DIR

WIDTH, HEIGHT = 40, 20


def categories(*names: str) -> list[dict]:
    return [{"id": i, "name": name} for i, name in enumerate(names)]


def disease_labels() -> dict:
    """Two X-rays: a.png has two findings on tooth 36, b.png has no annotations."""
    tooth_36 = {"image_id": 1, "bbox": [5, 4, 10, 8], "category_id_1": 2, "category_id_2": 5}
    return {
        "images": [
            {"id": 1, "file_name": "a.png", "width": WIDTH, "height": HEIGHT},
            {"id": 2, "file_name": "b.png", "width": WIDTH, "height": HEIGHT},
        ],
        "annotations": [
            {"id": 1, **tooth_36, "category_id_3": 1},
            {"id": 2, **tooth_36, "category_id_3": 2},
        ],
        "categories_1": categories("1", "2", "3", "4"),
        "categories_2": categories("1", "2", "3", "4", "5", "6", "7", "8"),
        "categories_3": categories("Impacted", "Caries", "Periapical Lesion", "Deep Caries"),
    }


def write_subset(root: Path, subset: Subset, labels: dict | None, images=("a.png", "b.png")):
    image_dir = root / subset / "images"
    image_dir.mkdir(parents=True)
    for name in images:
        Image.new("L", (WIDTH, HEIGHT)).save(image_dir / name)
    if labels is not None:
        label_dir = root / subset / "labels"
        label_dir.mkdir()
        (label_dir / "labels.json").write_text(json.dumps(labels), encoding="utf-8")


def test_loads_typed_annotations(tmp_path):
    write_subset(tmp_path, Subset.DISEASE, disease_labels())
    first, second = load_subset(tmp_path, Subset.DISEASE)

    box = Box(5, 4, 15, 12)
    assert first.image_path.name == "a.png"
    assert (first.width, first.height) == (WIDTH, HEIGHT)
    assert first.annotations == (
        Annotation(box, quadrant=3, tooth=36, finding=Finding.CARIES),
        Annotation(box, quadrant=3, tooth=36, finding=Finding.PERIAPICAL_LESION),
    )
    assert second.annotations == ()


def test_class_ids_are_decoded_by_name_not_by_order(tmp_path):
    labels = {
        "images": [{"id": 1, "file_name": "a.png", "width": WIDTH, "height": HEIGHT}],
        "annotations": [{"id": 1, "image_id": 1, "bbox": [0, 0, 5, 5], "category_id": 0}],
        "categories": categories("2", "1", "3", "4"),
    }
    write_subset(tmp_path, Subset.QUADRANT, labels, images=["a.png"])
    [record] = load_subset(tmp_path, Subset.QUADRANT)
    assert record.annotations == (Annotation(Box(0, 0, 5, 5), quadrant=2),)


def test_unlabelled_xrays_are_distinct_from_xrays_without_annotations(tmp_path):
    write_subset(tmp_path, Subset.UNLABELLED, labels=None)
    assert all(r.annotations is None for r in load_subset(tmp_path, Subset.UNLABELLED))


def test_test_set_never_exposes_its_labels(tmp_path):
    write_subset(tmp_path, Subset.TEST, disease_labels())
    write_subset(tmp_path / SEALED_DIR, Subset.TEST, disease_labels())
    assert all(r.annotations is None for r in load_subset(tmp_path, Subset.TEST))


def _set(section: str, key: str, value):
    def mutate(labels: dict) -> None:
        labels[section][0][key] = value

    return mutate


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_set("annotations", "image_id", 99), "unknown image 99"),
        (_set("annotations", "category_id_1", 9), "unknown category_id_1 9"),
        (_set("annotations", "bbox", [35, 4, 10, 8]), "invalid box"),
        (_set("annotations", "bbox", [5, 4, 0, 8]), "invalid box"),
        (_set("images", "file_name", "c.png"), "only on disk or only in the labels"),
        (_set("images", "file_name", "b.png"), "used more than once"),
        (_set("images", "id", 2), "used more than once"),
        (_set("images", "width", WIDTH + 1), "size differs"),
        (_set("categories_3", "name", "Crown"), "Crown"),
        (lambda labels: labels.pop("categories_2"), "missing key 'categories_2'"),
    ],
)
def test_rejects_inconsistent_labels(tmp_path, mutate, message):
    labels = disease_labels()
    if message == "Crown":
        labels["annotations"][0]["category_id_3"] = 0
    mutate(labels)
    write_subset(tmp_path, Subset.DISEASE, labels)
    with pytest.raises(LabelError, match=message):
        load_subset(tmp_path, Subset.DISEASE)
