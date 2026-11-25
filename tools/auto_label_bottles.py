"""
Auto-label the red and yellow bottles in overhead frames using color (HSV) masks.
Writes YOLO-OBB label files + a data.yaml so the folder can be uploaded to Roboflow,
plus preview images so you can eyeball the results.

Output folder layout (upload this whole folder to Roboflow):
  <out>/images/*.jpg        (copies of the frames)
  <out>/labels/*.txt        (one line per bottle: class x1 y1 x2 y2 x3 y3 x4 y4, normalized)
  <out>/data.yaml
  <out>/previews/*.jpg      (frames with the boxes drawn; do NOT upload)

Usage:
  python tools/auto_label_bottles.py --frames data/frames/overhead --out data/autolabel
  python tools/auto_label_bottles.py --frames data/frames/overhead --out data/autolabel --previews 40
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

# Class order = Roboflow's alphabetical order of your project classes
CLASSES = ["hot dog bun", "red bottle", "sausage", "yellow bottle"]
RED, YELLOW = 1, 3

# HSV ranges (OpenCV: H 0-179, S 0-255, V 0-255)
RED_RANGES = [((0, 110, 70), (9, 255, 255)), ((168, 110, 70), (179, 255, 255))]
YELLOW_RANGES = [((18, 70, 90), (40, 255, 255))]

MIN_AREA_FRAC = 0.006   # ignore blobs smaller than 0.6% of the image (wires, specks)


def color_mask(hsv, ranges):
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)    # remove thin wires / noise
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return m


def bottle_box(mask, img_area):
    """Rotated box around the largest blob (plus nearby big pieces split by an occluder)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = 1 + int(np.argmax(areas))
    if areas[big - 1] < MIN_AREA_FRAC * img_area:
        return None
    keep = lab == big
    # add other sizeable pieces (bottle split in two by the arm)
    for i in range(1, n):
        if i != big and stats[i, cv2.CC_STAT_AREA] > 0.25 * areas[big - 1]:
            keep |= lab == i
    pts = np.column_stack(np.nonzero(keep))[:, ::-1].astype(np.float32)  # (x, y)
    rect = cv2.minAreaRect(pts)
    return cv2.boxPoints(rect)  # 4x2


def clip_norm(box, w, h):
    box = box.copy()
    box[:, 0] = np.clip(box[:, 0], 0, w - 1) / w
    box[:, 1] = np.clip(box[:, 1], 0, h - 1) / h
    return box


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", default="data/autolabel")
    ap.add_argument("--previews", type=int, default=30, help="how many preview images to save")
    args = ap.parse_args()

    out = Path(args.out)
    for sub in ("images", "labels", "previews"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    frames = sorted(Path(args.frames).glob("*.jpg"))
    step = max(1, len(frames) // max(1, args.previews))
    counts = {"red": 0, "yellow": 0, "none": 0}

    for idx, f in enumerate(frames):
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
        lines, drawn = [], img.copy()
        for cls, ranges, color, key in [(RED, RED_RANGES, (0, 0, 255), "red"),
                                        (YELLOW, YELLOW_RANGES, (0, 255, 255), "yellow")]:
            box = bottle_box(color_mask(hsv, ranges), w * h)
            if box is None:
                continue
            counts[key] += 1
            nb = clip_norm(box, w, h)
            lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in nb.flatten()))
            cv2.polylines(drawn, [box.astype(np.int32)], True, color, 2)
            cv2.putText(drawn, CLASSES[cls], tuple(box[np.argmin(box[:, 1])].astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if not lines:
            counts["none"] += 1
        shutil.copy2(f, out / "images" / f.name)
        (out / "labels" / f"{f.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        if idx % step == 0:
            cv2.imwrite(str(out / "previews" / f.name), drawn)

    (out / "data.yaml").write_text(
        "names:\n" + "".join(f"  - {c}\n" for c in CLASSES) + f"nc: {len(CLASSES)}\n"
    )
    print(f"{len(frames)} frames: red found in {counts['red']}, yellow in {counts['yellow']}, "
          f"nothing in {counts['none']}")
    print(f"Labels in {out/'labels'}, previews in {out/'previews'}")


if __name__ == "__main__":
    main()
