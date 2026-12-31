from pathlib import Path

import pandas as pd
import pytest

from dental_vision.data.dentex import Annotation, Box, Finding, Subset, XrayRecord
from dental_vision.data.splits import LeakageError, check_splits, make_splits

SPLITS_DIR = Path(__file__).resolve().parents[1] / "splits"
PAIR_COLUMNS = ["subset_a", "file_a", "subset_b", "file_b"]
NO_PAIRS = pd.DataFrame(columns=PAIR_COLUMNS)


def images(*rows: tuple[str, str, str], column: str = "group") -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["subset", "file_name", column])


def pairs(*rows: tuple[str, str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def diagnosed(file_name: str, *findings: Finding) -> XrayRecord:
    annotations = tuple(Annotation(Box(0, 0, 1, 1), 1, 11, finding) for finding in findings)
    return XrayRecord(Subset.DISEASE, Path(file_name), 10, 10, annotations)


def split_by_file(splits: pd.DataFrame) -> dict[str, str]:
    return dict(zip(splits["file_name"], splits["split"], strict=True))


def test_copies_of_evaluation_images_leave_the_training_set():
    manifest = images(
        ("enumeration", "copy_of_test.png", "a"),
        ("test", "test.png", "a"),
        ("quadrant", "copy_of_val.png", "b"),
        ("validation", "val.png", "b"),
        ("enumeration", "free.png", "c"),
    )
    splits = make_splits(manifest, NO_PAIRS, [], validation_fraction=0)
    assert split_by_file(splits) == {
        "copy_of_test.png": "test",
        "test.png": "test",
        "copy_of_val.png": "validation",
        "val.png": "validation",
        "free.png": "train",
    }


def test_known_patient_follows_the_evaluation_image():
    manifest = images(("disease", "visit_1.png", "b"), ("test", "visit_2.png", "a"))
    same_patient = pairs(("disease", "visit_1.png", "test", "visit_2.png"))
    splits = make_splits(manifest, same_patient, [diagnosed("visit_1.png")])
    assert set(splits["split"]) == {"test"}
    assert splits["group"].nunique() == 1


def test_validation_gets_its_share_of_rare_findings():
    common = [diagnosed(f"common_{i}.png", Finding.CARIES) for i in range(80)]
    rare = [
        diagnosed(f"rare_{i}.png", Finding.CARIES, Finding.PERIAPICAL_LESION) for i in range(20)
    ]
    records = common + rare
    names = [record.image_path.name for record in records]
    manifest = images(*(("disease", name, name) for name in names))

    splits = make_splits(manifest, NO_PAIRS, records, validation_fraction=0.15)
    held_out = splits.loc[splits["split"] == "validation", "file_name"]
    assert held_out.str.startswith("rare").sum() == 3
    assert held_out.str.startswith("common").sum() == 12


def test_unlabelled_images_are_not_spent_on_validation():
    manifest = images(*(("unlabelled", f"{i}.png", str(i)) for i in range(20)))
    splits = make_splits(manifest, NO_PAIRS, [], validation_fraction=0.5)
    assert set(splits["split"]) == {"train"}


def test_result_depends_only_on_the_seed():
    manifest = images(*(("quadrant", f"{i}.png", f"{i:02}") for i in range(40)))
    first = split_by_file(make_splits(manifest, NO_PAIRS, [], seed=0))
    reordered = split_by_file(make_splits(manifest[::-1], NO_PAIRS, [], seed=0))
    other_seed = split_by_file(make_splits(manifest, NO_PAIRS, [], seed=1))
    assert first == reordered
    assert first != other_seed


def test_unknown_image_in_same_patient_list_is_rejected():
    with pytest.raises(ValueError, match="unknown image"):
        make_splits(
            images(("disease", "a.png", "a")), pairs(("disease", "a.png", "test", "typo.png")), []
        )


@pytest.mark.parametrize(
    ("rows", "same_patient", "message"),
    [
        ([("quadrant", "1", "a", "train"), ("disease", "2", "a", "validation")], NO_PAIRS, "span"),
        ([("quadrant", "1", "a", "train"), ("quadrant", "1", "a", "train")], NO_PAIRS, "once"),
        ([("quadrant", "1", "a", "holdout")], NO_PAIRS, "unknown split"),
        ([("test", "1", "a", "train")], NO_PAIRS, "official test"),
        ([("validation", "1", "a", "train")], NO_PAIRS, "official validation"),
        (
            [("quadrant", "1", "a", "train"), ("quadrant", "2", "b", "test")],
            pairs(("quadrant", "1", "quadrant", "2")),
            "same patient",
        ),
    ],
)
def test_check_detects_leakage(rows, same_patient, message):
    splits = pd.DataFrame(rows, columns=["subset", "file_name", "group", "split"])
    with pytest.raises(LeakageError, match=message):
        check_splits(splits, same_patient)


def test_committed_splits_are_complete_and_leak_free():
    splits = pd.read_csv(SPLITS_DIR / "dentex.csv")
    check_splits(splits, pd.read_csv(SPLITS_DIR / "same_patient.csv"))
    assert splits["subset"].value_counts().to_dict() == {
        "unlabelled": 1571,
        "disease": 705,
        "quadrant": 693,
        "enumeration": 634,
        "test": 250,
        "validation": 50,
    }
