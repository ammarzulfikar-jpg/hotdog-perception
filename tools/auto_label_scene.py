"""
Auto-label the hot-dog scene (wood table setup) with FastSAM masks + simple rules.
Classes (IDs keep the old order so earlier bottle labels stay valid):
  0 hot dog bun, 1 red bottle (ketchup), 2 sausage, 3 yellow bottle (mustard), 4 plate

Usage:
  python tools/auto_label_scene.py --video data/raw/session1/overhead.mp4 --out data/autolabel_s1 --fps 6
  python tools/auto_label_scene.py --frames <folder of jpgs> --out data/autolabel_s1

Output: <out>/images, <out>/labels (YOLO-OBB), <out>/previews (with boxes), <out>/data.yaml
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["hot dog bun", "red bottle", "sausage", "yellow bottle", "plate"]
BUN, KETCHUP, SAUSAGE, MUSTARD, PLATE = 0, 1, 2, 3, 4
COLORS = {BUN: (80, 180, 230), KETCHUP: (0, 0, 255), SAUSAGE: (180, 105, 255),
          MUSTARD: (0, 220, 220), PLATE: (255, 255, 255)}


def mask_feats(mk, hsv, img_area, shape):
    ys, xs = np.nonzero(mk)
    area = len(xs)
    if area < 50:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    long_, short = max(w, h), max(1.0, min(w, h))
    cnts, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    hull_area = max(1.0, cv2.contourArea(cv2.convexHull(c)))
    vals = hsv[mk]
    hue = vals[:, 0].astype(np.int32)
    red_frac = np.mean((hue <= 15) | (hue >= 165))
    yel_frac = np.mean((hue >= 22) & (hue <= 50))
    H, W = shape
    return dict(mask=mk, area=area / img_area, elong=long_ / short, solidity=cv2.contourArea(c) / hull_area,
                s=float(np.median(vals[:, 1])), v=float(np.median(vals[:, 2])),
                red=red_frac, yel=yel_frac, cx=cx / W, cy=cy / H,
                fill=area / max(1.0, w * h), pts=pts)


def classify(f):
    """Rules tuned on the wood-table overhead footage. Bun is found later (inside the plate)."""
    a, el, sol = f["area"], f["elong"], f["solidity"]
    if a > 0.30 or a < 0.006:
        return None
    # sausage: red-pink, bright, elongated, small (check before ketchup)
    if f["red"] > 0.7 and f["v"] > 180 and 2.0 < el < 6.5 and 0.008 < a < 0.045 and sol > 0.9 \
            and (el > 2.7 or f["s"] < 120):
        return SAUSAGE
    # ketchup: strongly saturated red bottle
    if f["red"] > 0.8 and f["s"] > 120 and a > 0.015 and sol > 0.9 and el < 3.0:
        return KETCHUP
    # mustard: yellow-green bottle
    if f["yel"] > 0.6 and f["s"] > 65 and 0.015 < a < 0.12 and sol > 0.9 and el > 1.4:
        return MUSTARD
    # plate: big, round-ish, pale
    if 0.06 < a < 0.30 and el < 1.6 and f["s"] < 90 and sol > 0.9:
        return PLATE
    return None


def label_frame(model, img):
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    r = model(img, retina_masks=True, imgsz=640, conf=0.3, iou=0.8, verbose=False)[0]
    if r.masks is None:
        return []
    best, feats = {}, []
    for mk in r.masks.data.cpu().numpy().astype(bool):
        if mk.shape != (H, W):
            mk = cv2.resize(mk.astype(np.uint8), (W, H)).astype(bool)
        f = mask_feats(mk, hsv, H * W, (H, W))
        if f is None:
            continue
        feats.append(f)
        f["cls"] = classify(f)
    # pick classes in order of reliability; a later class may not reuse pixels of an earlier one
    for cls in (SAUSAGE, MUSTARD, PLATE, KETCHUP):
        cands = sorted([f for f in feats if f["cls"] == cls], key=lambda f: -f["area"])
        for f in cands:
            clash = any((f["mask"] & b["mask"]).sum() > 0.2 * b["mask"].sum()
                        for c, b in best.items() if c != PLATE and cls != PLATE)
            if not clash:
                best[cls] = f
                break
    # bun = bright compact mask sitting inside the plate, 25-85% of the plate's area
    if PLATE in best:
        p = best[PLATE]
        r_plate = np.sqrt(p["area"] / np.pi)  # radius in normalized units (approx)
        cands = [f for f in feats if f is not p
                 and 0.25 < f["area"] / p["area"] < 0.85
                 and np.hypot(f["cx"] - p["cx"], (f["cy"] - p["cy"]) * 0.75) < 0.6 * r_plate
                 and f["v"] > 190 and f["solidity"] > 0.85 and f["elong"] < 2.0]
        if cands:
            best[BUN] = max(cands, key=lambda f: f["area"])
    out = []
    for cls, f in best.items():
        box = cv2.boxPoints(cv2.minAreaRect(f["pts"]))
        out.append((cls, box))
    return out


def frames_from(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        vfps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, round(vfps / args.fps))
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % step == 0:
                yield f"{Path(args.video).parent.name}_{i:05d}", f
            i += 1
    else:
        for p in sorted(Path(args.frames).glob("*.jpg")):
            yield p.stem, cv2.imread(str(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--frames")
    ap.add_argument("--out", default="data/autolabel_s1")
    ap.add_argument("--fps", type=float, default=6)
    ap.add_argument("--previews", type=int, default=40)
    args = ap.parse_args()

    from ultralytics import FastSAM
    model = FastSAM("FastSAM-s.pt")
    out = Path(args.out)
    for sub in ("images", "labels", "previews"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    items = list(frames_from(args))
    step = max(1, len(items) // max(1, args.previews))
    counts = np.zeros(len(CLASSES), int)
    for k, (name, img) in enumerate(items):
        H, W = img.shape[:2]
        dets = label_frame(model, img)
        lines = []
        vis = img.copy()
        for cls, box in dets:
            counts[cls] += 1
            nb = box.copy()
            nb[:, 0] = np.clip(nb[:, 0], 0, W - 1) / W
            nb[:, 1] = np.clip(nb[:, 1], 0, H - 1) / H
            lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in nb.flatten()))
            cv2.polylines(vis, [box.astype(np.int32)], True, COLORS[cls], 2)
            cv2.putText(vis, CLASSES[cls], tuple(box[np.argmin(box[:, 1])].astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[cls], 2)
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), img)
        (out / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        if k % step == 0:
            cv2.imwrite(str(out / "previews" / f"{name}.jpg"), vis)
        if k % 50 == 0:
            print(f"  {k}/{len(items)} frames")
    (out / "data.yaml").write_text("names:\n" + "".join(f"  - {c}\n" for c in CLASSES) + f"nc: {len(CLASSES)}\n")
    print(f"{len(items)} frames labeled. Found per class:")
    for c, n in zip(CLASSES, counts):
        print(f"  {c:14s} {n}")


if __name__ == "__main__":
    main()
