"""
Check whether the YOLO numbers in a *_yolo dataset are useful to ACT, before spending a night training.

For the task's key object it reports:
  1. how often it is seen (whole episode and the approach phase before the grasp);
  2. how much its position jitters while it sits still;
  3. whether its starting position predicts where the arm goes:
     correlation between the object's x / y at the start and the arm's joint angles at the moment
     the gripper closes. |r| above ~0.5 means the YOLO position carries real information for ACT.

Usage (lerobot-env, from hotdog-perception):
  python tools/check_yolo_state.py --root data/dogpolicy1_seg_yolo --object sausage
  python tools/check_yolo_state.py --root data/mustardpolicy1_seg_yolo --object mustard
  python tools/check_yolo_state.py --root data/ketchuppolicy1_seg_yolo --object ketchup
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="local folder of the *_yolo dataset")
ap.add_argument("--object", required=True, help="sausage, bun, mustard, ketchup or plate")
args = ap.parse_args()

root = Path(args.root)
info = json.loads((root / "meta" / "info.json").read_text())
env_names = info["features"]["observation.environment_state"]["names"]
state_names = info["features"]["observation.state"]["names"]
df = pd.concat([pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))], ignore_index=True)
env = np.stack(df["observation.environment_state"].to_numpy())
st = np.stack(df["observation.state"].to_numpy())
ep = df["episode_index"].to_numpy()

o = args.object
ix, iy, iseen = env_names.index(f"{o}.x"), env_names.index(f"{o}.y"), env_names.index(f"{o}.seen")
g = state_names.index("gripper.pos")
joints = [n for n in state_names if n != "gripper.pos"]

rows = []
for e in np.unique(ep):
    m = ep == e
    E, S = env[m], st[m]
    n = len(E)
    grip = S[:, g]
    k_open = int(np.argmax(grip[: max(2, int(0.7 * n))]))
    after = grip[k_open:]
    thr = grip[k_open] - 0.5 * (grip[k_open] - after.min())
    k_close = k_open + int(np.argmax(after < thr)) if (after < thr).any() else n // 2
    seen = E[:, iseen]
    start = E[: max(1, k_open)][seen[: max(1, k_open)] > 0]
    x0, y0 = (start[:, ix].mean(), start[:, iy].mean()) if len(start) else (np.nan, np.nan)
    jitter = np.hypot(np.diff(start[:, ix]), np.diff(start[:, iy])).mean() if len(start) > 2 else np.nan
    rows.append(dict(ep=int(e), seen_all=seen.mean(), seen_approach=seen[:k_close].mean() if k_close else np.nan,
                     x0=x0, y0=y0, jitter=jitter, k_close=k_close, n=n,
                     **{j: S[k_close, state_names.index(j)] for j in joints}))
r = pd.DataFrame(rows)

print(f"\n{o}: {len(r)} episodes")
print(f"  seen, whole episode : {r.seen_all.mean():.0%}   (episodes under 50%: {(r.seen_all < 0.5).sum()})")
print(f"  seen, before grasp  : {r.seen_approach.mean():.0%}")
print(f"  position jitter     : {np.nanmean(r.jitter) * 640:.1f} px per frame while still (lower is better; <3 is good)")
print(f"  start x range       : {np.nanmin(r.x0):.2f} .. {np.nanmax(r.x0):.2f}   y range: {np.nanmin(r.y0):.2f} .. {np.nanmax(r.y0):.2f}")
ok = r.dropna(subset=["x0", "y0"])
print("  does the start position predict the arm at the grasp?  (|r| > 0.5 = strong)")
best = 0.0
for j in joints:
    rx = np.corrcoef(ok.x0, ok[j])[0, 1] if ok.x0.std() > 0 and ok[j].std() > 0 else np.nan
    ry = np.corrcoef(ok.y0, ok[j])[0, 1] if ok.y0.std() > 0 and ok[j].std() > 0 else np.nan
    best = np.nanmax([best, abs(rx), abs(ry)])
    print(f"    {j:18s} r(x) = {rx:+.2f}   r(y) = {ry:+.2f}")
verdict = "USEFUL - the YOLO position carries real information" if best > 0.5 else \
    "WEAK - check the objects were placed in different spots across demos, and the detection rate"
print(f"  verdict: {verdict}\n")
