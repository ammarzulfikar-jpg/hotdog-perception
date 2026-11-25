"""
Download only the camera videos + metadata of a LeRobot dataset from Hugging Face
(no hf.exe needed).

Usage:
  python tools/download_dataset.py andrewliu7273/so101_mustard_pick_and_place1_20261121_125236
  python tools/download_dataset.py <repo_id> --out data/my_folder
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("repo_id")
ap.add_argument("--out", default=None, help="default: data/<dataset name>")
args = ap.parse_args()

out = Path(args.out) if args.out else Path("data") / args.repo_id.split("/")[-1]
path = snapshot_download(
    repo_id=args.repo_id,
    repo_type="dataset",
    allow_patterns=["videos/*", "meta/*"],
    local_dir=out,
)
print(f"Downloaded to: {path}")
for d in sorted((out / "videos").glob("*")):
    print("  camera folder:", d.name)
