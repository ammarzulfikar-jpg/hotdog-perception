"""
Step 3: add YOLO object positions to a LeRobot dataset as `observation.environment_state`.

For every frame of every episode it runs the YOLO model on the overhead image.
With the outline model (YOLO-seg, v6+) it stores 22 numbers per frame: for each object its outline
center x, y, visible area and seen flag, plus the sausage's angle (see STATE_NAMES_SEG).
With the older box model (OBB) it stores 17 numbers:
  sausage  x, y, cos(2*angle), sin(2*angle), seen
  bun      x, y, seen
  mustard  x, y, seen      (yellow bottle)
  ketchup  x, y, seen      (red bottle)
  plate    x, y, seen
x, y are normalized to 0..1 (image width/height). seen = 1 if detected this frame, else 0
(then x, y keep the last known value in that episode). No calibration needed.

Usage (in the LeRobot environment, with the perception package installed):
  python tools/add_yolo_state.py --repo-id andrewliu7273/so101_hotdog_sausage_to_bun
  python tools/add_yolo_state.py --repo-id andrewliu7273/so101_hotdog_sausage_to_bun --push
Options:
  --root        local folder of the dataset (default: LeRobot's cache; downloaded if missing)
  --out-repo-id name of the new dataset (default: <repo-id>_yolo)
  --out-root    where to write it (default: LeRobot's cache)
  --model       YOLO weights (default: perception/weights/best.pt)
  --camera      camera key (default: observation.images.overhead)
"""
import argparse
import json
import sys
import types
from pathlib import Path

# This step never talks to the motors. Replace LeRobot's motor library (rustypot), which Windows
# Smart App Control may block, with an empty stand-in so the dataset code can load.
if "rustypot" not in sys.modules:
    try:
        import rustypot  # noqa: F401
    except ImportError:
        import importlib.machinery
        _stub = types.ModuleType("rustypot")
        _stub.__spec__ = importlib.machinery.ModuleSpec("rustypot", None)
        sys.modules["rustypot"] = _stub

import cv2
import numpy as np

# ---- v1: box model (OBB), 17 numbers -------------------------------------------------
STATE_NAMES = [
    "sausage.x", "sausage.y", "sausage.cos2a", "sausage.sin2a", "sausage.seen",
    "bun.x", "bun.y", "bun.seen",
    "mustard.x", "mustard.y", "mustard.seen",
    "ketchup.x", "ketchup.y", "ketchup.seen",
    "plate.x", "plate.y", "plate.seen",
]
SLOTS = {"sausage": (0, True), "hot dog bun": (5, False), "yellow bottle": (8, False),
         "red bottle": (11, False), "plate": (14, False)}

# ---- v2: outline model (YOLO-seg), 22 numbers -------------------------------------------
# x, y = center of the object's outline (0..1); area = visible outline area as a fraction of the
# image x 10 (drops when the gripper covers it); seen = 1 if found this frame.
OBJECTS = [("sausage", "sausage", True), ("bun", "hot dog bun", False), ("mustard", "yellow bottle", False),
           ("ketchup", "red bottle", False), ("plate", "plate", False)]
STATE_NAMES_SEG = []
for _short, _cls, _ang in OBJECTS:
    STATE_NAMES_SEG += [f"{_short}.x", f"{_short}.y"] + ([f"{_short}.cos2a", f"{_short}.sin2a"] if _ang else []) \
        + [f"{_short}.area", f"{_short}.seen"]
FEATURE = "observation.environment_state"
# classes whose outline (mask) scored poorly in training: use the detection box instead
BOX_ONLY = {"plate"}


def is_seg(model):
    return getattr(model, "task", "") == "segment"


class StateTracker:
    """Turns YOLO results into a fixed list of numbers, holding last-known positions.
    Box model -> 17 numbers (v1). Outline model -> 22 numbers (v2)."""

    def __init__(self, model, conf=0.5):
        self.model, self.conf = model, conf
        self.names = model.names
        self.seg = is_seg(model)
        self.state_names = STATE_NAMES_SEG if self.seg else STATE_NAMES
        self.reset()

    def reset(self):
        self.last = np.zeros(len(self.state_names), np.float32)

    def __call__(self, frame_bgr):
        return self._seg(frame_bgr) if self.seg else self._obb(frame_bgr)

    # ---- v1
    def _obb(self, frame_bgr):
        H, W = frame_bgr.shape[:2]
        r = self.model.predict(frame_bgr, conf=self.conf, verbose=False)[0]
        best = {}
        if r.obb is not None:
            for (cx, cy, w, h, ang), c, s in zip(r.obb.xywhr.cpu().numpy(), r.obb.cls.cpu().numpy(),
                                                 r.obb.conf.cpu().numpy()):
                name = self.names[int(c)]
                if name in SLOTS and (name not in best or s > best[name][0]):
                    long_axis = ang if w >= h else ang + np.pi / 2
                    best[name] = (s, cx / W, cy / H, long_axis)
        state = self.last.copy()
        for name, (i, has_angle) in SLOTS.items():
            seen_idx = i + (4 if has_angle else 2)
            if name in best:
                _, x, y, a = best[name]
                state[i], state[i + 1] = x, y
                if has_angle:
                    state[i + 2], state[i + 3] = np.cos(2 * a), np.sin(2 * a)
                state[seen_idx] = 1.0
            else:
                state[seen_idx] = 0.0
        self.last = state
        return state

    # ---- v2
    def outlines(self, frame_bgr):
        """{class name: (conf, polygon Nx2 in pixels)} - most confident outline per class."""
        r = self.model.predict(frame_bgr, conf=self.conf, verbose=False, retina_masks=False)[0]
        best = {}
        if r.masks is not None:
            for poly, box, c, s in zip(r.masks.xy, r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                       r.boxes.conf.cpu().numpy()):
                name = self.names[int(c)]
                if name in BOX_ONLY:  # outline not reliable for this class -> use its box
                    x1, y1, x2, y2 = box
                    poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
                if len(poly) >= 3 and (name not in best or s > best[name][0]):
                    best[name] = (float(s), np.asarray(poly, np.float32))
        return best

    def _seg(self, frame_bgr):
        H, W = frame_bgr.shape[:2]
        best = self.outlines(frame_bgr)
        state = self.last.copy()
        i = 0
        for _short, cls, has_angle in OBJECTS:
            n = 2 + (2 if has_angle else 0) + 2
            got = None
            if cls in best:
                poly = best[cls][1]
                m = cv2.moments(poly)
                if m["m00"] > 1:
                    got = (poly, m)
            if got:
                poly, m = got
                state[i], state[i + 1] = m["m10"] / m["m00"] / W, m["m01"] / m["m00"] / H
                j = i + 2
                if has_angle:
                    mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
                    a = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)  # long axis of the outline
                    state[j], state[j + 1] = np.cos(2 * a), np.sin(2 * a)
                    j += 2
                state[j] = 10.0 * m["m00"] / (H * W)
                state[j + 1] = 1.0
            else:
                j = i + 2 + (2 if has_angle else 0)
                state[j] = 0.0       # nothing visible
                state[j + 1] = 0.0   # not seen; x, y (and angle) keep the last value
            i += n
        self.last = state
        return state


def read_frames(path, t0, n, fps):
    """Yield n BGR frames starting at time t0. Uses PyAV, which also decodes LeRobot's AV1 videos."""
    import av
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        if t0 > 0:
            c.seek(int(max(0.0, t0 - 1.0) / st.time_base), stream=st, backward=True)
        got = 0
        for fr in c.decode(st):
            t = float(fr.pts * st.time_base) if fr.pts is not None else 0.0
            if t < t0 - 0.5 / fps:
                continue
            yield fr.to_ndarray(format="bgr24")
            got += 1
            if got >= n:
                return


def episode_states(ds, tracker, camera):
    """Return {episode_index: array(len, 17)} by reading each episode's frames from the video."""
    out = {}
    eps = ds.meta.episodes
    fps = ds.meta.fps
    for ep in range(ds.meta.total_episodes):
        row = eps[ep]
        length = int(row["length"])
        path = ds.root / ds.meta.get_video_file_path(ep, camera)
        t0 = float(row[f"videos/{camera}/from_timestamp"]) if f"videos/{camera}/from_timestamp" in row else 0.0
        states = np.zeros((length, len(tracker.state_names)), np.float32)
        tracker.reset()
        k = 0
        last_frame = None
        for frame in read_frames(path, t0, length, fps):
            states[k] = tracker(frame)
            last_frame = frame
            k += 1
        if k == 0:
            raise RuntimeError(f"could not read {path} (episode {ep})")
        while k < length:  # video a frame or two short: repeat the last state
            states[k] = states[k - 1]
            k += 1
        out[ep] = states
        seen_cols = [k for k, nm in enumerate(tracker.state_names) if nm.endswith(".seen")]
        seen = states[:, seen_cols].mean(axis=0)
        print(f"  episode {ep}: {length} frames | seen " + " ".join(
            f"{tracker.state_names[c].split('.')[0]} {v:.0%}" for c, v in zip(seen_cols, seen)))
    return out


def add_stats(root, values):
    path = Path(root) / "meta" / "stats.json"
    stats = json.loads(path.read_text()) if path.exists() else {}
    q = {f"q{p:02d}": np.quantile(values, p / 100, axis=0).tolist() for p in (1, 10, 50, 90, 99)}
    stats[FEATURE] = {"min": values.min(0).tolist(), "max": values.max(0).tolist(),
                      "mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
                      "count": [int(len(values))], **q}
    path.write_text(json.dumps(stats, indent=4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--out-repo-id", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--model", default=str(Path(__file__).resolve().parents[1] / "perception" / "weights" / "best.pt"))
    ap.add_argument("--camera", default="observation.images.overhead")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--push", action="store_true", help="upload the new dataset to Hugging Face")
    args = ap.parse_args()

    from lerobot.datasets.dataset_tools import add_features
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from ultralytics import YOLO

    out_repo = args.out_repo_id or f"{args.repo_id}_yolo"
    print(f"Loading {args.repo_id} ...")
    ds = LeRobotDataset(args.repo_id, root=args.root)
    if args.camera not in ds.meta.video_keys:
        raise SystemExit(f"camera '{args.camera}' not in dataset; has {ds.meta.video_keys}")
    print(f"{ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames. Running YOLO ...")

    tracker = StateTracker(YOLO(args.model), conf=args.conf)
    states = episode_states(ds, tracker, args.camera)

    def value(row, ep_idx, frame_idx):
        return states[int(ep_idx)][int(frame_idx)]

    info = {"dtype": "float32", "shape": [len(tracker.state_names)], "names": tracker.state_names}
    print(f"Writing {out_repo} ...")
    new_ds = add_features(ds, {FEATURE: (value, info)}, output_dir=args.out_root, repo_id=out_repo)
    add_stats(new_ds.root, np.concatenate([states[e] for e in sorted(states)]))
    print(f"Done: {new_ds.root}")

    if args.push:
        new_ds = LeRobotDataset(out_repo, root=new_ds.root)
        new_ds.push_to_hub()
        print(f"Uploaded to https://huggingface.co/datasets/{out_repo}")


if __name__ == "__main__":
    main()
