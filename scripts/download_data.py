from pathlib import Path

from huggingface_hub import snapshot_download

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

if __name__ == "__main__":
    snapshot_download(
        "ibrahimhamamci/DENTEX",
        repo_type="dataset",
        allow_patterns="DENTEX/*",
        local_dir=RAW_DIR,
    )
    print(f"DENTEX saved to {RAW_DIR / 'DENTEX'}")