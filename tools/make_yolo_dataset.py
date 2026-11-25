"""
Turn an auto-label (or Roboflow export) folder into a YOLO training dataset,
split into train/val BY EPISODE so validation frames come from unseen episodes.

Input:  <src>/images/*.jpg, <src>/labels/*.txt   (YOLO-OBB format)
Output: <out>/images/{train,val}, <out>/labels/{train,val}, <out>/dataset.yaml

Usage:
  python tools/make_yolo_dataset.py --src data/autolabel --out data/yolo_bottles --val-episodes 11 12
"""
import argparse
import re
import shutil
from pathlib import Path

CLASSES = ["hot dog bun", "red bottle", "sausage", "yellow bottle", "plate"]

ap = argparse.ArgumentParser()
ap.add_argument("--src", nargs="+", default=["data/autolabel"],
                help="one or more labeled folders (e.g. overhead and wrist); files get the folder name as prefix")
ap.add_argument("--out", default="data/yolo_bottles")
ap.add_argument("--val-episodes", type=int, nargs="+", default=[11, 12])
ap.add_argument("--val-frac", type=float, default=0.2,
                help="for recordings without episodes: last fraction of frames goes to val")
args = ap.parse_args()

out = Path(args.out)
if out.exists():
    shutil.rmtree(out)
for split in ("train", "val"):
    (out / "images" / split).mkdir(parents=True)
    (out / "labels" / split).mkdir(parents=True)

n = {"train": 0, "val": 0}
multi = len(args.src) > 1
for s in args.src:
    src = Path(s)
    prefix = f"{src.name}_" if multi else ""
    imgs = sorted((src / "images").glob("*.jpg"))
    for k, img in enumerate(imgs):
        m = re.match(r"ep(\d+)_", img.name)
        if m:
            split = "val" if int(m.group(1)) in args.val_episodes else "train"
        else:  # continuous recording: hold out the last part so val frames are not near-copies
            split = "val" if k >= (1 - args.val_frac) * len(imgs) else "train"
        shutil.copy2(img, out / "images" / split / f"{prefix}{img.name}")
        lbl = src / "labels" / f"{img.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, out / "labels" / split / f"{prefix}{img.stem}.txt")
        n[split] += 1

(out / "dataset.yaml").write_text(
    f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
    + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
)
print(f"train: {n['train']} images, val: {n['val']} images (episodes {args.val_episodes})")
print(f"Dataset config: {out / 'dataset.yaml'}")
