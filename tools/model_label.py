"""
Label new footage with an already-trained YOLO-OBB model (model-assisted labeling).
Handy when the gripper blocks objects and the rule-based labeler struggles.

Usage:
  python tools/model_label.py --model runs/obb/runs/v3/weights/best.pt --video data/raw/session2/overhead.mp4 --out data/autolabel_s2 --fps 6
  python tools/model_label.py --model ... --video data/raw/session3/overhead.mp4 --out data/autolabel_s3 --fps 6

Output: <out>/images, <out>/labels (YOLO-OBB), <out>/previews, <out>/data.yaml
Only detections above --conf are written; one detection per class (the most confident).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--video", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--fps", type=float, default=6)
ap.add_argument("--conf", type=float, default=0.5)
ap.add_argument("--previews", type=int, default=40)
ap.add_argument("--keep-if-no-plate", action="store_true",
                help="by default frames where the plate isn't found are skipped (usually arm in the way)")
ap.add_argument("--no-sausage-fallback", action="store_true",
                help="disable the color-based sausage finder used when the model misses the sausage")
args = ap.parse_args()


def sausage_from_color(img, avoid_polys):
    """Find the pink-red sausage by color (works when it's in the bun / half under the gripper)."""
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    m = (((h <= 8) | (h >= 172)) & (s > 60) & (s < 150) & (v > 150)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA] / (H * W)
        if not 0.004 < a < 0.05:
            continue
        pts = np.column_stack(np.nonzero(lab == i))[:, ::-1].astype(np.float32)
        (cx, cy), (w, hh), ang = cv2.minAreaRect(pts)
        short, long_ = min(w, hh), max(w, hh)
        if short < 14 or not 1.6 < long_ / max(short, 1) < 6.5:
            continue
        if any(cv2.pointPolygonTest(p.astype(np.float32), (float(cx), float(cy)), False) >= 0
               for p in avoid_polys):
            continue  # it's part of the ketchup bottle
        if best is None or a > best[0]:
            best = (a, cv2.boxPoints(((cx, cy), (w, hh), ang)))
    return None if best is None else best[1]


def bun_from_color(img, plate_poly, extra_pts=None):
    """Bun = orange crust pixels inside the plate (+ sausage lying in it)."""
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    m = ((h >= 9) & (h <= 22) & (s > 70) & (v > 140)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    inside = np.zeros_like(m)
    cv2.fillPoly(inside, [plate_poly.astype(np.int32)], 1)
    pts = np.column_stack(np.nonzero(m & inside))[:, ::-1].astype(np.float32)
    if len(pts) < 0.01 * H * W:
        return None
    if extra_pts is not None:
        pts = np.vstack([pts, extra_pts.astype(np.float32)])
    rect = cv2.minAreaRect(pts)
    a = rect[1][0] * rect[1][1] / (H * W)
    plate_a = cv2.contourArea(plate_poly.astype(np.float32)) / (H * W)
    if not 0.2 * plate_a < a < 0.9 * plate_a:
        return None
    return cv2.boxPoints(rect)


SAUSAGE_ID = next((k for k, n in YOLO(args.model).names.items() if n == "sausage"), None)
KETCHUP_ID = next((k for k, n in YOLO(args.model).names.items() if n == "red bottle"), None)
BUN_ID = next((k for k, n in YOLO(args.model).names.items() if n == "hot dog bun"), None)
PLATE_ID = next((k for k, n in YOLO(args.model).names.items() if n == "plate"), None)

model = YOLO(args.model)
names = model.names
out = Path(args.out)
for sub in ("images", "labels", "previews"):
    (out / sub).mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(args.video)
vfps = cap.get(cv2.CAP_PROP_FPS) or 30
step = max(1, round(vfps / args.fps))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // step
pstep = max(1, total // max(1, args.previews))
tag = Path(args.video).parent.name
counts = {n: 0 for n in names.values()}
n_filled = 0
skipped = 0
i = k = 0
while True:
    ok, img = cap.read()
    if not ok:
        break
    if i % step:
        i += 1
        continue
    H, W = img.shape[:2]
    r = model.predict(img, conf=args.conf, verbose=False)[0]
    best = {}
    if r.obb is not None:
        for c, s, pts in zip(r.obb.cls.cpu().numpy(), r.obb.conf.cpu().numpy(),
                             r.obb.xyxyxyxy.cpu().numpy()):
            c = int(c)
            if c not in best or s > best[c][0]:
                best[c] = (s, pts.reshape(4, 2))
    filled = False
    if not args.no_sausage_fallback and SAUSAGE_ID is not None and SAUSAGE_ID not in best:
        avoid = [best[KETCHUP_ID][1]] if KETCHUP_ID in best else []
        box = sausage_from_color(img, avoid)
        if box is not None:
            best[SAUSAGE_ID] = (0.0, box)
            filled = True
    bun_filled = False
    if not args.no_sausage_fallback and BUN_ID is not None and BUN_ID not in best and PLATE_ID in best:
        extra = None
        if SAUSAGE_ID in best:
            sp = best[SAUSAGE_ID][1]
            c = sp.mean(axis=0)
            if cv2.pointPolygonTest(best[PLATE_ID][1].astype(np.float32), (float(c[0]), float(c[1])), False) >= 0:
                extra = sp
        box = bun_from_color(img, best[PLATE_ID][1], extra)
        if box is not None:
            best[BUN_ID] = (0.0, box)
            bun_filled = True
    if PLATE_ID is not None and PLATE_ID not in best and not args.keep_if_no_plate:
        skipped += 1
        i += 1
        continue
    lines, vis = [], img.copy()
    for c, (s, pts) in best.items():
        counts[names[c]] += 1
        nb = pts.copy()
        nb[:, 0] = np.clip(nb[:, 0], 0, W - 1) / W
        nb[:, 1] = np.clip(nb[:, 1], 0, H - 1) / H
        lines.append(f"{c} " + " ".join(f"{v:.6f}" for v in nb.flatten()))
        col = (255, 0, 255) if ((filled and c == SAUSAGE_ID) or (bun_filled and c == BUN_ID)) else (0, 255, 0)
        cv2.polylines(vis, [pts.astype(np.int32)], True, col, 2)
        cv2.putText(vis, f"{names[c]} {s:.2f}", tuple(pts[np.argmin(pts[:, 1])].astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    n_filled += filled + bun_filled
    name = f"{tag}_{i:05d}"
    cv2.imwrite(str(out / "images" / f"{name}.jpg"), img)
    (out / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    if k % pstep == 0:
        cv2.imwrite(str(out / "previews" / f"{name}.jpg"), vis)
    k += 1
    i += 1

(out / "data.yaml").write_text("names:\n" + "".join(f"  - {names[c]}\n" for c in sorted(names)) +
                               f"nc: {len(names)}\n")
print(f"{skipped} frames skipped (plate not found).")
print(f"{k} frames labeled ({n_filled} sausage/bun boxes filled in by the color finder). Found per class:")
for n, c in counts.items():
    print(f"  {n:14s} {c}")
