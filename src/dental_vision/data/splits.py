"""One leakage-free train/validation/test assignment shared by every DENTEX task.

Splitting is done per group: all copies of an X-ray, plus X-rays known to show the same
patient. A copy of a test X-ray found in a training subset therefore becomes test data too.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from enum import StrEnum

import numpy as np
import pandas as pd

from dental_vision.data.dentex import Finding, Subset, XrayRecord
from dental_vision.data.disjoint_sets import DisjointSets

LABELLED_TRAINING_SUBSETS = (Subset.QUADRANT, Subset.ENUMERATION, Subset.DISEASE)


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


# Official evaluation subsets keep their role. Test comes first: it wins if a group has both.
_PINNED = ((Subset.TEST, Split.TEST), (Subset.VALIDATION, Split.VALIDATION))


class LeakageError(ValueError):
    """Images that must stay together were assigned to different splits."""


def make_splits(
    manifest: pd.DataFrame,
    same_patient: pd.DataFrame,
    disease_records: Iterable[XrayRecord],
    *,
    validation_fraction: float = 0.15,
    seed: int = 0,
) -> pd.DataFrame:
    """Assign every image in the manifest to a split.

    The official validation set is extended by ``validation_fraction`` of the remaining
    labelled groups, sampled per stratum so that rare findings are represented.
    """
    splits = manifest[["subset", "file_name"]].copy()
    splits["group"] = merge_same_patient(manifest, same_patient)
    subsets_of = splits.groupby("group")["subset"].agg(frozenset)

    split_of = {
        group: next((split for subset, split in _PINNED if subset in subsets), Split.TRAIN)
        for group, subsets in subsets_of.items()
    }
    candidates = [
        group
        for group, subsets in subsets_of.items()
        if split_of[group] is Split.TRAIN and not subsets.isdisjoint(LABELLED_TRAINING_SUBSETS)
    ]
    strata = _stratify(candidates, subsets_of, _findings_by_group(splits, disease_records))
    for group in _sample(strata, validation_fraction, seed):
        split_of[group] = Split.VALIDATION

    splits["split"] = [str(split_of[group]) for group in splits["group"]]
    check_splits(splits, same_patient)
    return splits


def merge_same_patient(manifest: pd.DataFrame, same_patient: pd.DataFrame) -> list[str]:
    """Return each image's duplicate group after joining the groups of known patients."""
    group_of = _by_image(manifest, "group")
    sets = DisjointSets()
    for a, b in _image_pairs(same_patient):
        if unknown := {a, b} - group_of.keys():
            raise ValueError(f"same-patient list names an unknown image: {min(unknown)}")
        sets.union(group_of[a], group_of[b])
    return [sets.find(group) for group in manifest["group"]]


def check_splits(splits: pd.DataFrame, same_patient: pd.DataFrame) -> None:
    """Raise ``LeakageError`` if a group, patient or official evaluation set is broken up."""
    if splits.duplicated(["subset", "file_name"]).any():
        raise LeakageError("an image is listed more than once")
    if unknown := set(splits["split"]) - set(Split):
        raise LeakageError(f"unknown split names: {sorted(unknown)}")

    splits_per_group = splits.groupby("group")["split"].nunique()
    if broken := list(splits_per_group.index[splits_per_group > 1]):
        raise LeakageError(f"{len(broken)} groups span several splits, first: {broken[0]}")

    split_of = _by_image(splits, "split")
    for a, b in _image_pairs(same_patient):
        if split_of[a] != split_of[b]:
            raise LeakageError(f"same patient in different splits: {a} and {b}")

    for subset, expected in _PINNED:
        if (splits.loc[splits["subset"] == subset, "split"] != expected).any():
            raise LeakageError(f"official {subset} images were moved out of {expected}")


def _by_image(frame: pd.DataFrame, column: str) -> dict[tuple[str, str], str]:
    return dict(
        zip(zip(frame["subset"], frame["file_name"], strict=True), frame[column], strict=True)
    )


def _image_pairs(same_patient: pd.DataFrame) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    return [
        ((row.subset_a, row.file_a), (row.subset_b, row.file_b))
        for row in same_patient.itertuples()
    ]


def _findings_by_group(
    splits: pd.DataFrame, disease_records: Iterable[XrayRecord]
) -> dict[str, set[Finding]]:
    group_of = _by_image(splits, "group")
    findings: dict[str, set[Finding]] = {}
    for record in disease_records:
        group = group_of[str(record.subset), record.image_path.name]
        found = {a.finding for a in record.annotations or () if a.finding is not None}
        findings.setdefault(group, set()).update(found)
    return findings


def _stratify(
    groups: list[str],
    subsets_of: Mapping[str, frozenset[str]],
    findings_of: Mapping[str, set[Finding]],
) -> dict[tuple[str, bool], list[str]]:
    """Bucket groups by their rarest finding and by whether their teeth are numbered.

    An X-ray usually has several findings. Filing it under the rarest one is what keeps the
    share of rare findings under control; common ones balance out by their numbers.
    """
    frequency = Counter(f for group in groups for f in findings_of.get(group, ()))
    strata: dict[tuple[str, bool], list[str]] = {}
    for group in sorted(groups):
        if group not in findings_of:
            label = "not diagnosed"
        elif not findings_of[group]:
            label = "no finding"
        else:
            label = min(findings_of[group], key=lambda finding: (frequency[finding], finding))
        strata.setdefault((label, Subset.ENUMERATION in subsets_of[group]), []).append(group)
    return strata


def _sample(strata: Mapping[tuple[str, bool], list[str]], fraction: float, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for key in sorted(strata):
        groups = strata[key]
        chosen.extend(rng.permutation(groups)[: round(fraction * len(groups))].tolist())
    return chosen
