"""YOLO-OBB detector wrapper. Works on Windows (CUDA), Mac (MPS/CPU) and CPU-only machines."""
from pathlib import Path

import numpy as np

DEFAULT_WEIGHTS = Path(__file__).parent / "weights" / "best.pt"


def pick_device():
    try:
        import torch
        if torch.cuda.is_available():
            return 0
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def long_axis_angle(w, h, r):
    """Angle (rad) of the box's LONG axis in image coords, wrapped to [-pi/2, pi/2)."""
    a = r if w >= h else r + np.pi / 2
    return (a + np.pi / 2) % np.pi - np.pi / 2


class Detector:
    def __init__(self, weights=DEFAULT_WEIGHTS, conf=0.5, device=None):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.names = self.model.names
        self.conf = conf
        self.device = pick_device() if device is None else device

    def detect(self, frame_bgr):
        """Return a list of detections: dict(cls, conf, cx, cy, w, h, angle, corners) in PIXELS."""
        res = self.model.predict(frame_bgr, conf=self.conf, device=self.device, verbose=False)[0]
        out = []
        if res.obb is None:
            return out
        xywhr = res.obb.xywhr.cpu().numpy()
        corners = res.obb.xyxyxyxy.cpu().numpy()
        for (cx, cy, w, h, r), c, k, pts in zip(xywhr, res.obb.cls.cpu().numpy(),
                                                res.obb.conf.cpu().numpy(), corners):
            out.append({
                "cls": self.names[int(c)], "conf": float(k),
                "cx": float(cx), "cy": float(cy), "w": float(max(w, h)), "h": float(min(w, h)),
                "angle": float(long_axis_angle(w, h, r)), "corners": pts.reshape(4, 2),
            })
        return out
