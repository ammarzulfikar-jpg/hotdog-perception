"""
Live test of the perception module on a video file or a camera.

Usage:
  python tools/test_live.py --source data/<dataset>/videos/observation.images.overhead/chunk-000/file-000.mp4
  python tools/test_live.py --source 0            (webcam index)
  python tools/test_live.py --source 0 --weights runs/obb/runs/bottles_v1/weights/best.pt
Press q to quit.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception import Detector, get_object_poses, load_calibration  # noqa: E402

COLORS = {"red bottle": (0, 0, 255), "yellow bottle": (0, 220, 255),
          "sausage": (60, 60, 180), "hot dog bun": (80, 180, 230)}

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True)
ap.add_argument("--weights", default=None)
args = ap.parse_args()

det = Detector(args.weights) if args.weights else Detector()
calib = load_calibration()
src = int(args.source) if args.source.isdigit() else args.source
cap = cv2.VideoCapture(src)
print("device:", det.device, "| calibration:", "loaded" if calib else "none (pixel units)")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    for d in det.detect(frame):
        cv2.polylines(frame, [d["corners"].astype(np.int32)], True, COLORS.get(d["cls"], (0, 255, 0)), 2)
    poses = get_object_poses(frame, det, calib)
    y0 = 20
    for name, p in poses.items():
        txt = f"{name}: --" if p is None else \
            f"{name}: x={p['x']:.3f} y={p['y']:.3f} yaw={np.degrees(p['yaw']):.0f}deg {p['units']}" + \
            (" (stale)" if p["stale"] else "")
        cv2.putText(frame, txt, (8, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
        y0 += 18
    cv2.imshow("perception test (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
