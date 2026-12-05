"""
Auto-label frames with OUTLINES (segmentation) for training YOLO-seg.

1. The current detector (v5, + the low-camera fixes from label_lowcam.py) finds each object's box.
2. FastSAM traces the object's exact outline inside each box.
3. The outline is saved as a YOLO-seg polygon label: "class x1 y1 x2 y2 ... xn yn" (0..1).

Usage:
  python tools/label_seg.py --frames data/frames_seg/dog --out data/seglabel_dog
  python tools/label_seg.py --frames data/frames_seg/mustard --out data/seglabel_mustard
  python tools/label_seg.py --frames data/frames_seg/ketchup --out data/seglabel_ketchup
Check data/seglabel_*/previews before training.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO, FastSAM

ap = argparse.ArgumentParser()
ap.add_argument("--frames", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default=str(Path(__file__).resolve().parents[1] / "perception" / "weights" / "best.pt"))
ap.add_argument("--conf", type=float, default=0.4)
ap.add_argument("--keep-all", action="store_true", help="don't skip frames without a plate")
ap.add_argument("--previews", type=int, default=40)
args = ap.parse_args()

model = YOLO(args.model)
names = model.names
ID = {n: k for k, n in names.items()}
BUN, KETCHUP, SAUSAGE, MUSTARD, PLATE = (ID["hot dog bun"], ID["red bottle"], ID["sausage"],
                                         ID["yellow bottle"], ID["plate"])
COLORS = {BUN: (80, 180, 230), KETCHUP: (0, 0, 255), SAUSAGE: (180, 105, 255),
          MUSTARD: (0, 220, 220), PLATE: (255, 255, 255)}


def poly_stats(hsv, pts):
    mk = np.zeros(hsv.shape[:2], np.uint8)
    cv2.fillPoly(mk, [pts.astype(np.int32)], 1)
    v = hsv[mk > 0]
    if len(v) == 0:
        return 0, -1
    sat = v[:, 1] > 60
    hue = float(np.median(v[sat, 0])) if sat.sum() > 20 else -1
    return float(np.median(v[:, 1])), hue


def inside(pts, x, y):
    return cv2.pointPolygonTest(pts.astype(np.float32), (float(x), float(y)), False) >= 0


def blobs(mask, H, W, amin, amax):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA] / (H * W)
        if amin < a < amax:
            pts = np.column_stack(np.nonzero(lab == i))[:, ::-1].astype(np.float32)
            yield a, cv2.minAreaRect(pts)


def ketchup_from_color(hsv, H, W):
    h, s, v = cv2.split(hsv)
    m = (((h <= 10) | (h >= 170)) & (s > 180) & (v > 100)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    best = None
    for a, rect in blobs(m, H, W, 0.01, 0.12):
        (cx, cy), (w, hh), ang = rect
        if min(w, hh) < 35 or max(w, hh) / max(min(w, hh), 1) < 1.5:
            continue
        if best is None or a > best[0]:
            best = (a, cv2.boxPoints(rect))
    return None if best is None else best[1]


def bun_from_color_noplate(hsv, H, W, avoid):
    """Bun without a detected plate: the biggest orange-crust blob on the table (plus pink sausage on it)."""
    h, s, v = cv2.split(hsv)
    crust = ((h >= 9) & (h <= 24) & (s > 70) & (v > 140)).astype(np.uint8)
    crust = cv2.morphologyEx(crust, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    crust = cv2.morphologyEx(crust, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    best = None
    for a, rect in blobs(crust, H, W, 0.008, 0.12):
        (cx, cy), (w, hh), ang = rect
        if cy < 0.2 * H or max(w, hh) / max(min(w, hh), 1) > 4:
            continue
        if any(inside(p, cx, cy) for p in avoid):
            continue
        if best is None or a > best[0]:
            best = (a, cv2.boxPoints(rect))
    return None if best is None else best[1]


def mustard_from_color(hsv, H, W):
    """Bright yellow bottle, incl. tilted in the gripper."""
    h, s, v = cv2.split(hsv)
    m = ((h >= 20) & (h <= 34) & (s > 170) & (v > 150)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    best = None
    for a, rect in blobs(m, H, W, 0.01, 0.15):
        (cx, cy), (w, hh), ang = rect
        if min(w, hh) < 30 or max(w, hh) / max(min(w, hh), 1) < 1.3:
            continue
        if best is None or a > best[0]:
            best = (a, cv2.boxPoints(rect))
    return None if best is None else best[1]


def sausage_from_color(hsv, H, W, avoid):
    h, s, v = cv2.split(hsv)
    m = (((h <= 12) | (h >= 170)) & (s > 70) & (s < 165) & (v > 120)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    best = None
    for a, rect in blobs(m, H, W, 0.003, 0.035):
        (cx, cy), (w, hh), ang = rect
        short, long_ = min(w, hh), max(w, hh)
        if cy < 0.42 * H or short < 14 or not 1.7 < long_ / max(short, 1) < 6.5:
            continue
        if any(inside(p, cx, cy) for p in avoid):
            continue
        if best is None or a > best[0]:
            best = (a, cv2.boxPoints(rect))
    return None if best is None else best[1]


def bun_from_color(hsv, plate_pts, extra, H, W):
    h, s, v = cv2.split(hsv)
    m = ((h >= 9) & (h <= 24) & (s > 70) & (v > 140)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    inside_m = np.zeros_like(m)
    cv2.fillPoly(inside_m, [plate_pts.astype(np.int32)], 1)
    pts = np.column_stack(np.nonzero(m & inside_m))[:, ::-1].astype(np.float32)
    if len(pts) < 0.005 * H * W:
        return None
    if extra is not None:
        pts = np.vstack([pts, extra.astype(np.float32)])
    rect = cv2.minAreaRect(pts)
    plate_a = cv2.contourArea(plate_pts.astype(np.float32))
    if not 0.2 * plate_a < rect[1][0] * rect[1][1] < 0.95 * plate_a:
        return None
    return cv2.boxPoints(rect)


def label(img):
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    r = model.predict(img, conf=args.conf, verbose=False)[0]
    best, src = {}, {}
    if r.obb is not None:
        for c, sc, pts in zip(r.obb.cls.cpu().numpy(), r.obb.conf.cpu().numpy(), r.obb.xyxyxyxy.cpu().numpy()):
            c, pts = int(c), pts.reshape(4, 2)
            s_med, hue = poly_stats(hsv, pts)
            if c == SAUSAGE and s_med > 180:
                c = KETCHUP                      # the ketchup bottle, not a sausage
            elif c == KETCHUP and s_med < 100:
                continue
            elif c == MUSTARD and (hue > 36 or s_med < 150):
                continue                         # green chair / washed-out blob
            if c not in best or sc > best[c][0]:
                best[c] = (sc, pts)
                src[c] = "model"
    if KETCHUP not in best:
        box = ketchup_from_color(hsv, H, W)
        if box is not None:
            best[KETCHUP], src[KETCHUP] = (0.0, box), "color"
    if MUSTARD not in best:
        box = mustard_from_color(hsv, H, W)
        if box is not None:
            best[MUSTARD], src[MUSTARD] = (0.0, box), "color"
    if SAUSAGE not in best:
        avoid = [best[KETCHUP][1]] if KETCHUP in best else []
        box = sausage_from_color(hsv, H, W, avoid)
        if box is not None:
            best[SAUSAGE], src[SAUSAGE] = (0.0, box), "color"
    if BUN not in best and PLATE in best:
        extra = None
        if SAUSAGE in best:
            c = best[SAUSAGE][1].mean(axis=0)
            if inside(best[PLATE][1], c[0], c[1]):
                extra = best[SAUSAGE][1]
        box = bun_from_color(hsv, best[PLATE][1], extra, H, W)
        if box is not None:
            best[BUN], src[BUN] = (0.0, box), "color"
    if BUN not in best and PLATE not in best:
        avoid = [best[k][1] for k in (KETCHUP, MUSTARD) if k in best]
        box = bun_from_color_noplate(hsv, H, W, avoid)
        if box is not None:
            best[BUN], src[BUN] = (0.0, box), "color"
    return best, src


sam = FastSAM("FastSAM-s.pt")


def outline(img, box_pts):
    """Exact outline of the object inside its box (FastSAM), as a polygon; falls back to the box."""
    H, W = img.shape[:2]
    x1, y1 = box_pts.min(0)
    x2, y2 = box_pts.max(0)
    pad = 4
    bb = [int(max(0, x1 - pad)), int(max(0, y1 - pad)), int(min(W - 1, x2 + pad)), int(min(H - 1, y2 + pad))]
    try:
        r = sam(img, bboxes=[bb], retina_masks=True, imgsz=640, conf=0.3, iou=0.8, verbose=False)[0]
        mk = r.masks.data[0].cpu().numpy() > 0.5
    except Exception:
        return box_pts, False
    # keep only mask pixels inside the (rotated) box, so neighbours don't leak in
    inside_m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(inside_m, [box_pts.astype(np.int32)], 1)
    mk = (mk & (inside_m > 0)).astype(np.uint8)
    box_area = cv2.contourArea(box_pts.astype(np.float32))
    if mk.sum() < 0.25 * box_area:  # outline too small to trust
        return box_pts, False
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).astype(np.float32)
    if len(c) < 3:
        return box_pts, False
    return c, True


out = Path(args.out)
for sub in ("images", "labels", "previews"):
    (out / sub).mkdir(parents=True, exist_ok=True)
frames = sorted(Path(args.frames).glob("*.jpg"))
pstep = max(1, len(frames) // max(1, args.previews))
counts = {n: 0 for n in names.values()}
skipped = outlined = boxed = 0
fp = Path(args.frames)
tag = fp.parent.name if fp.name in ("overhead", "wrist") else fp.name
for k, f in enumerate(frames):
    img = cv2.imread(str(f))
    H, W = img.shape[:2]
    best, src = label(img)
    if PLATE not in best and BUN not in best and not args.keep_all:
        skipped += 1
        continue
    lines, vis = [], img.copy()
    overlay = img.copy()
    for c, (sc, pts) in best.items():
        poly, ok = outline(img, pts)
        outlined += ok
        boxed += not ok
        counts[names[c]] += 1
        nb = poly.copy()
        nb[:, 0] = np.clip(nb[:, 0], 0, W - 1) / W
        nb[:, 1] = np.clip(nb[:, 1], 0, H - 1) / H
        lines.append(f"{c} " + " ".join(f"{v:.5f}" for v in nb.flatten()))
        cv2.fillPoly(overlay, [poly.astype(np.int32)], COLORS[c])
        m = cv2.moments(poly.astype(np.float32))
        if m["m00"] > 0:
            cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
            cv2.circle(vis, (cx, cy), 4, (0, 0, 0), -1)
            cv2.putText(vis, names[c] + ("" if ok else " (box)"), (cx + 6, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for c, (sc, pts) in best.items():
        poly, _ = outline(img, pts)
        cv2.polylines(vis, [poly.astype(np.int32)], True, (255, 0, 255), 2)
    name = f"{tag}_{f.name}"
    cv2.imwrite(str(out / "images" / name), img)
    (out / "labels" / (Path(name).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    if k % pstep == 0:
        cv2.imwrite(str(out / "previews" / name), vis)
    if k % 100 == 0:
        print(f"  {k}/{len(frames)}")

(out / "data.yaml").write_text("names:\n" + "".join(f"  - {names[c]}\n" for c in sorted(names)) + f"nc: {len(names)}\n")
print(f"{len(frames)} frames: {skipped} skipped (no plate or bun), {len(frames) - skipped} labeled; "
      f"{outlined} outlines, {boxed} fell back to boxes. Per class:")
for n, c in counts.items():
    print(f"  {n:14s} {c}")
