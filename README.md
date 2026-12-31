# dental-vision

[![CI](https://github.com/ArsPoghosyan/dental-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/ArsPoghosyan/dental-vision/actions/workflows/ci.yml)

Finding and numbering teeth in panoramic X-rays and flagging likely findings, in PyTorch. 3D intraoral scans come next.

**Status:** the DENTEX data layer is done; no models yet.

| Stage | Data | State |
| --- | --- | --- |
| Verified extraction, typed label reader, duplicate detection, leakage-tested splits | DENTEX | Done |
| Finding classifier | DENTEX | Next |
| Tooth detector, end-to-end pipeline | DENTEX | Planned |
| Per-vertex tooth segmentation (PointNet, DGCNN) | Teeth3DS+ | Planned |

## Data notes

- **The subsets overlap heavily.** The 3,903 files hold 2,870 distinct X-rays, reused under unrelated file names. 95 of the 250 test X-rays and 20 of the 50 validation X-rays also appear in other subsets, so training on those as released leaks evaluation images. [One split](splits/dentex.csv) is shared by all tasks: every copy of an X-ray follows its evaluation image, and CI fails if a group is broken up.
- **Class ids differ between DENTEX label files.** Id 0 is quadrant 2 in the quadrant subset and quadrant 1 elsewhere, so ids are resolved by category name. Decoding by position would swap the patient's left and right.
- **An unannotated tooth is not a healthy tooth.** In the 705 diagnosis X-rays, every annotated box carries a finding; other teeth are simply unmarked.
- **Test labels stay sealed** in a separate directory that the data loader does not read.

## Reproduce

Python 3.12. The data takes about 27 GB of disk space.

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[dev]"
python scripts/download_data.py && python scripts/extract_data.py
python scripts/build_manifest.py && python scripts/make_splits.py
pytest
```

## License and limitations

The code is under the [MIT License](LICENSE); the data is not. [DENTEX](https://huggingface.co/datasets/ibrahimhamamci/DENTEX) is used under CC BY-NC-SA 4.0 and is not redistributed here. It has no patient IDs: three same-patient pairs were found by image matching and kept together, but others may remain. This is an educational project, not a diagnostic device.
