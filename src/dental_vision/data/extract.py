"""Verified extraction of the DENTEX archives into a uniform directory layout.

Every leaf directory in the output is all-or-nothing: files are written to a ``.partial``
sibling and renamed into place only once every member has been read and its CRC checked.
A directory that exists under its final name is therefore always complete.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from zipfile import ZipFile, ZipInfo

logger = logging.getLogger(__name__)

# Test-set labels live here. Only the final evaluation may read from this directory.
SEALED_DIR = "sealed"


class ExtractionError(RuntimeError):
    """The archives or an existing output directory do not match the expected layout."""


@dataclass(frozen=True)
class FileGroup:
    """Files of one type in one archive directory, extracted to one output directory."""

    source: str
    suffix: str
    target: str
    count: int

    def matches(self, path: PurePosixPath) -> bool:
        return str(path.parent) == self.source and path.suffix.lower() == self.suffix


@dataclass(frozen=True)
class ArchiveSpec:
    filename: str
    groups: tuple[FileGroup, ...]


@dataclass(frozen=True)
class LooseFile:
    """A file distributed next to the archives rather than inside one."""

    filename: str
    target: str


DENTEX_ARCHIVES = (
    ArchiveSpec(
        "training_data.zip",
        (
            FileGroup("training_data/quadrant/xrays", ".png", "quadrant/images", 693),
            FileGroup("training_data/quadrant", ".json", "quadrant/labels", 1),
            FileGroup(
                "training_data/quadrant_enumeration/xrays", ".png", "enumeration/images", 634
            ),
            FileGroup("training_data/quadrant_enumeration", ".json", "enumeration/labels", 1),
            FileGroup(
                "training_data/quadrant-enumeration-disease/xrays", ".png", "disease/images", 705
            ),
            FileGroup("training_data/quadrant-enumeration-disease", ".json", "disease/labels", 1),
            FileGroup("training_data/unlabelled/xrays", ".png", "unlabelled/images", 1571),
        ),
    ),
    ArchiveSpec(
        "validation_data.zip",
        (
            FileGroup(
                "validation_data/quadrant_enumeration_disease/xrays",
                ".png",
                "validation/images",
                50,
            ),
        ),
    ),
    ArchiveSpec(
        "test_data.zip",
        (
            FileGroup("disease/input", ".png", "test/images", 250),
            FileGroup("disease/label", ".json", f"{SEALED_DIR}/test/labels", 250),
        ),
    ),
)

DENTEX_LOOSE_FILES = (LooseFile("validation_triple.json", "validation/labels"),)


def extract_dentex(
    raw_dir: Path,
    out_dir: Path,
    *,
    archives: Sequence[ArchiveSpec] = DENTEX_ARCHIVES,
    loose_files: Sequence[LooseFile] = DENTEX_LOOSE_FILES,
    force: bool = False,
) -> None:
    """Extract every archive, skipping output directories that are already complete.

    Raises ``ExtractionError`` if an input is missing, an archive has unexpected contents, or
    an existing output directory differs from its archive and ``force`` is not set.
    """
    inputs = [raw_dir / item.filename for item in (*archives, *loose_files)]
    if missing := [path.name for path in inputs if not path.is_file()]:
        raise ExtractionError(f"missing from {raw_dir}: {', '.join(missing)}")

    for spec in archives:
        with ZipFile(raw_dir / spec.filename) as archive:
            for group, members in plan_archive(archive.infolist(), spec).items():
                _extract_group(archive, members, out_dir / group.target, force=force)

    for loose in loose_files:
        _copy_loose_file(raw_dir / loose.filename, out_dir / loose.target, force=force)


def plan_archive(members: Sequence[ZipInfo], spec: ArchiveSpec) -> dict[FileGroup, list[ZipInfo]]:
    """Assign each archive member to a group, rejecting anything the spec does not explain."""
    plan: dict[FileGroup, list[ZipInfo]] = {group: [] for group in spec.groups}
    unexpected = []

    for member in members:
        if member.is_dir():
            continue
        path = PurePosixPath(member.filename)
        if not _is_safe(path):
            raise ExtractionError(f"{spec.filename}: unsafe path {member.filename!r}")
        if _is_junk(path):
            logger.info("%s: ignoring %s", spec.filename, member.filename)
            continue
        group = next((g for g in spec.groups if g.matches(path)), None)
        if group is None:
            unexpected.append(member.filename)
        else:
            plan[group].append(member)

    if unexpected:
        raise ExtractionError(
            f"{spec.filename}: {len(unexpected)} unexpected files, first: {unexpected[0]!r}"
        )
    for group, matched in plan.items():
        # Case-folded because Windows and macOS would silently overwrite A.png with a.png.
        unique = {PurePosixPath(m.filename).name.casefold() for m in matched}
        if len(unique) != len(matched):
            raise ExtractionError(f"{spec.filename}: duplicate file names in {group.source}")
        if len(matched) != group.count:
            raise ExtractionError(
                f"{spec.filename}: expected {group.count} {group.suffix} files in "
                f"{group.source}, found {len(matched)}"
            )
    return plan


def _is_safe(path: PurePosixPath) -> bool:
    # PureWindowsPath also catches drive letters and backslashes, which POSIX paths allow.
    windows = PureWindowsPath(path)
    return not (path.is_absolute() or windows.anchor or ".." in windows.parts)


def _is_junk(path: PurePosixPath) -> bool:
    return any(part.startswith(".") or part == "__MACOSX" for part in path.parts)


def _extract_group(
    archive: ZipFile, members: Sequence[ZipInfo], target: Path, *, force: bool
) -> None:
    sizes = {PurePosixPath(m.filename).name: m.file_size for m in members}
    if _is_complete(target, sizes, force=force):
        logger.info("%s: already complete, skipping", target)
        return
    logger.info("%s: extracting %d files", target, len(members))
    with _staged(target) as staging:
        for member in members:
            # Reading a member to the end makes zipfile verify its CRC.
            with (
                archive.open(member) as source,
                (staging / PurePosixPath(member.filename).name).open("wb") as sink,
            ):
                shutil.copyfileobj(source, sink, length=1024 * 1024)


def _copy_loose_file(source: Path, target: Path, *, force: bool) -> None:
    if _is_complete(target, {source.name: source.stat().st_size}, force=force):
        logger.info("%s: already complete, skipping", target)
        return
    with _staged(target) as staging:
        shutil.copyfile(source, staging / source.name)


def _is_complete(target: Path, expected_sizes: dict[str, int], *, force: bool) -> bool:
    if force or not target.exists():
        return False
    actual_sizes = {path.name: path.stat().st_size for path in target.iterdir()}
    if actual_sizes != expected_sizes:
        raise ExtractionError(
            f"{target} was modified after extraction; rerun with --force to rebuild it"
        )
    return True


@contextmanager
def _staged(target: Path) -> Iterator[Path]:
    """Yield a scratch directory that replaces ``target`` only if the block succeeds."""
    staging = target.with_name(f"{target.name}.partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    yield staging
    if target.exists():
        shutil.rmtree(target)
    staging.rename(target)
