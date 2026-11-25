"""
get_object_poses(frame) -> one pose per object class.

Without calibration: positions are in image PIXELS (x right, y down), angle in radians.
With calibration (config/calib.json holding a 3x3 pixel->robot homography "H"):
positions are in METERS in the robot base frame and yaw is in that frame.

Pass a frame you already have (e.g. from LeRobot's observation) - this module never
opens the camera itself, so it can run alongside LeRobot.
"""
import json
from pathlib import Path

import numpy as np

DEFAULT_CALIB = Path(__file__).parent / "config" / "calib.json"


def load_calibration(path=DEFAULT_CALIB):
    path = Path(path)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return {"H": np.array(data["H"], dtype=np.float64)}


def _apply_h(H, x, y):
    p = H @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


def _to_robot(det, H):
    """Map center + a point along the long axis through H to get robot-frame x, y, yaw."""
    x, y = _apply_h(H, det["cx"], det["cy"])
    d = 0.25 * det["w"]
    x2, y2 = _apply_h(H, det["cx"] + d * np.cos(det["angle"]), det["cy"] + d * np.sin(det["angle"]))
    yaw = np.arctan2(y2 - y, x2 - x)
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2   # long axis has no direction
    return x, y, yaw


_last = {}


def get_object_poses(frame_bgr, detector, calib=None, keep_last=True):
    """
    Returns {"red bottle": {...} or None, "yellow bottle": ..., "sausage": ..., "hot dog bun": ...}
    Each pose: {"x", "y", "yaw", "conf", "units", "stale"}.
    If an object isn't seen this frame and keep_last=True, the last pose is returned with stale=True.
    """
    best = {}
    for det in detector.detect(frame_bgr):
        if det["cls"] not in best or det["conf"] > best[det["cls"]]["conf"]:
            best[det["cls"]] = det

    poses = {}
    for name in detector.names.values():
        det = best.get(name)
        if det is None:
            prev = _last.get(name) if keep_last else None
            poses[name] = dict(prev, stale=True) if prev else None
            continue
        if calib is not None:
            x, y, yaw = _to_robot(det, calib["H"])
            pose = {"x": x, "y": y, "yaw": yaw, "units": "m"}
        else:
            pose = {"x": det["cx"], "y": det["cy"], "yaw": det["angle"], "units": "px"}
        pose.update(conf=det["conf"], stale=False)
        poses[name] = pose
        _last[name] = pose
    return poses
