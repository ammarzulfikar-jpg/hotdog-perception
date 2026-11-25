# hotdog-perception

YOLO detector for the SO-101 hot dog task. Finds the sausage, hot dog bun, mustard (yellow bottle),
ketchup (red bottle) and plate in the overhead camera image.

## Install (inside your LeRobot environment)

```bash
git clone <this repo URL>
cd hotdog-perception
pip install -e .
```

## Test on the live overhead camera

Stop LeRobot teleop first (only one program can use a camera at a time).

```bash
python tools/test_live.py --source 1
```

Press `q` to quit. If camera 1 isn't the overhead view, find the right index with
`lerobot-find-cameras opencv`.

## Use in code

```python
import cv2
from perception import Detector, get_object_poses

det = Detector()                       # loads perception/weights/best.pt, picks GPU automatically
frame = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)   # LeRobot images are RGB; YOLO expects BGR
poses = get_object_poses(frame, det)
# poses["sausage"] -> {"x", "y", "yaw", "conf", "units", "stale"} or None
```

Positions are in pixels (`units: "px"`) until a calibration file `perception/config/calib.json` exists.

## Update

```bash
git pull
```
