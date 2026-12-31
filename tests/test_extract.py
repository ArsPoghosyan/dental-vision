import shutil
from pathlib import Path
from zipfile import BadZipFile, ZipFile, ZipInfo

import pytest

from dental_vision.data.extract import (
    DENTEX_ARCHIVES,
    SEALED_DIR,
    ArchiveSpec,
    ExtractionError,
    FileGroup,
    LooseFile,
    extract_dentex,
    plan_archive,
)

SPEC = ArchiveSpec(
    "a.zip",
    (
        FileGroup("root/xrays", ".png", "subset/images", 2),
        FileGroup("root", ".json", "subset/labels", 1),
    ),
)
LOOSE = LooseFile("extra.json", "extra/labels")
FILES = {
    "root/xrays/0.png": b"first image",
    "root/xrays/1.png": b"second image",
    "root/labels.json": b"{}",
}


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    write_zip(raw, FILES)
    (raw / LOOSE.filename).write_bytes(b"[]")
    return raw


def write_zip(raw: Path, files: dict[str, bytes]) -> None:
    with ZipFile(raw / SPEC.filename, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)


def extract(raw: Path, out: Path, **kwargs) -> None:
    extract_dentex(raw, out, archives=[SPEC], loose_files=[LOOSE], **kwargs)


def contents(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


EXPECTED = {
    "subset/images/0.png": b"first image",
    "subset/images/1.png": b"second image",
    "subset/labels/labels.json": b"{}",
    "extra/labels/extra.json": b"[]",
}


def test_extracts_into_uniform_layout(raw_dir, tmp_path):
    extract(raw_dir, tmp_path / "out")
    assert contents(tmp_path / "out") == EXPECTED


def test_ignores_hidden_and_macos_files(raw_dir, tmp_path):
    junk = {
        "root/xrays/.ipynb_checkpoints/0-checkpoint.png": b"stray",
        "__MACOSX/root/xrays/0.png": b"stray",
    }
    write_zip(raw_dir, FILES | junk)
    extract(raw_dir, tmp_path / "out")
    assert contents(tmp_path / "out") == EXPECTED


def test_second_run_does_not_rewrite(raw_dir, tmp_path, monkeypatch):
    extract(raw_dir, tmp_path / "out")

    def fail(*args, **kwargs):
        raise AssertionError("complete directories must not be rewritten")

    monkeypatch.setattr(shutil, "copyfileobj", fail)
    monkeypatch.setattr(shutil, "copyfile", fail)
    extract(raw_dir, tmp_path / "out")


def test_interrupted_run_is_not_mistaken_for_complete(raw_dir, tmp_path, monkeypatch):
    out = tmp_path / "out"
    real_copy = shutil.copyfileobj
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        real_copy(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfileobj", interrupted)
        with pytest.raises(KeyboardInterrupt):
            extract(raw_dir, out)
    assert not (out / "subset/images").exists()

    extract(raw_dir, out)
    assert contents(out) == EXPECTED


def test_modified_output_needs_force(raw_dir, tmp_path):
    out = tmp_path / "out"
    extract(raw_dir, out)
    (out / "subset/images/0.png").unlink()

    with pytest.raises(ExtractionError, match="--force"):
        extract(raw_dir, out)
    extract(raw_dir, out, force=True)
    assert contents(out) == EXPECTED


def test_corrupt_archive_leaves_no_output(raw_dir, tmp_path):
    path = raw_dir / SPEC.filename
    path.write_bytes(path.read_bytes().replace(b"second image", b"SECOND image"))
    with pytest.raises(BadZipFile):
        extract(raw_dir, tmp_path / "out")
    assert not (tmp_path / "out/subset/images").exists()


def test_missing_input_is_reported_before_extracting(raw_dir, tmp_path):
    (raw_dir / LOOSE.filename).unlink()
    with pytest.raises(ExtractionError, match="extra.json"):
        extract(raw_dir, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (["root/xrays/0.png", "root/labels.json"], "expected 2"),
        ([*FILES, "root/xrays/2.png"], "expected 2"),
        ([*FILES, "root/notes.txt"], "unexpected"),
        ([*FILES, "root/xrays/../../evil.png"], "unsafe"),
        ([*FILES, "/root/xrays/evil.png"], "unsafe"),
        ([*FILES, "C:/evil.png"], "unsafe"),
        (["root/xrays/a.png", "root/xrays/A.png", "root/labels.json"], "duplicate"),
    ],
)
def test_plan_rejects_archives_that_do_not_match_the_spec(names, message):
    with pytest.raises(ExtractionError, match=message):
        plan_archive([ZipInfo(name) for name in names], SPEC)


def test_dentex_test_labels_are_only_extracted_to_the_sealed_directory():
    test_archive = next(a for a in DENTEX_ARCHIVES if a.filename == "test_data.zip")
    label_targets = [g.target for g in test_archive.groups if g.suffix == ".json"]
    assert label_targets == [f"{SEALED_DIR}/test/labels"]


def test_dentex_targets_are_unique():
    targets = [g.target for a in DENTEX_ARCHIVES for g in a.groups]
    assert len(targets) == len(set(targets))
