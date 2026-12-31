# dental-vision

[![CI](https://github.com/ArsPoghosyan/dental-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/ArsPoghosyan/dental-vision/actions/workflows/ci.yml)

Finding and numbering teeth in panoramic X-rays and flagging likely findings, in PyTorch. 3D intraoral scans come next.

**Status:** the data layer is done; models are in progress.

| Stage | Data | State |
| --- | --- | --- |
| Verified extraction, typed label reader | DENTEX | Done |
| Deduplicated, leakage-tested splits | DENTEX | Next |
| Finding classifier, tooth detector, end-to-end pipeline | DENTEX | Planned |
| Per-vertex tooth segmentation (PointNet, DGCNN) | Teeth3DS+ | Planned |

## Data notes

- **Class ids differ between DENTEX label files.** Id 0 is quadrant 2 in the quadrant subset and quadrant 1 elsewhere, so ids are resolved by category name. Decoding by position would swap the patient's left and right.
- **An unannotated tooth is not a healthy tooth.** In the 705 diagnosis X-rays, every annotated box carries a finding; other teeth are simply unmarked.
- **Test labels stay sealed** in a separate directory that the data loader does not read.

## Reproduce

Python 3.12. The data takes about 27 GB of disk space.

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[dev]"
python scripts/download_data.py && python scripts/extract_data.py
pytest
```

## License and limitations

The code is under the [MIT License](LICENSE); the data is not. [DENTEX](https://huggingface.co/datasets/ibrahimhamamci/DENTEX) is used under CC BY-NC-SA 4.0 and is not redistributed here. It has no patient IDs, so images of one patient cannot be linked. This is an educational project, not a diagnostic device.
