"""
Record raw camera footage on your own laptop (no LeRobot needed) for training YOLO.

Step 1 - find which index is which camera (saves a snapshot per camera, then quits):
  python tools/record_cameras.py --list

Step 2 - record (live preview; press q to stop early):
  python tools/record_cameras.py --cams overhead=1 wrist=2 --seconds 60 --out data/raw/session1

Output: data/raw/session1/overhead.mp4, wrist.mp4  (640x480 @ 30 fps)
"""
import argparse
import platform
import time
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 640, 480, 30
BACKEND = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY


def open_cam(idx):
    cap = cv2.VideoCapture(idx, BACKEND)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    return cap


def list_cams(out):
    out.mkdir(parents=True, exist_ok=True)
    for i in range(6):
        cap = open_cam(i)
        if cap is None:
            continue
        for _ in range(10):          # let auto-exposure settle
            ok, frame = cap.read()
        cap.release()
        if ok:
            p = out / f"camera_{i}.jpg"
            cv2.imwrite(str(p), frame)
            print(f"camera {i}: OK -> snapshot {p}")
    print("Open the snapshots to see which index is overhead / wrist.")


def record(cams, seconds, out):
    out.mkdir(parents=True, exist_ok=True)
    caps, writers = {}, {}
    for name, idx in cams.items():
        cap = open_cam(idx)
        if cap is None:
            raise SystemExit(f"Could not open camera {idx} ({name})")
        caps[name] = cap
        writers[name] = cv2.VideoWriter(str(out / f"{name}.mp4"),
                                        cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    print(f"Recording {list(cams)} for {seconds}s - move the objects around! (q = stop)")
    t0, n = time.time(), 0
    while time.time() - t0 < seconds:
        tiles = []
        for name, cap in caps.items():
            ok, frame = cap.read()
            if not ok:
                frame = np.zeros((H, W, 3), np.uint8)
            frame = cv2.resize(frame, (W, H))
            writers[name].write(frame)
            tile = frame.copy()
            cv2.putText(tile, name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            tiles.append(tile)
        n += 1
        left = seconds - (time.time() - t0)
        preview = cv2.resize(np.hstack(tiles), None, fx=0.6, fy=0.6)
        cv2.putText(preview, f"REC {left:4.0f}s", (10, preview.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("recording (q to stop)", preview)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    for c in caps.values():
        c.release()
    for w in writers.values():
        w.release()
    cv2.destroyAllWindows()
    dur = time.time() - t0
    print(f"Saved to {out}  ({n} frames in {dur:.0f}s = {n / dur:.1f} fps actual)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--cams", nargs="+", default=[], help="name=index pairs, e.g. overhead=1 wrist=2")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--out", default="data/raw/session1")
    a = ap.parse_args()
    if a.list:
        list_cams(Path("data/raw/camera_check"))
    else:
        cams = {k: int(v) for k, v in (c.split("=") for c in a.cams)}
        if not cams:
            raise SystemExit("Give cameras, e.g. --cams overhead=1 wrist=2 (run --list first)")
        record(cams, a.seconds, Path(a.out))
