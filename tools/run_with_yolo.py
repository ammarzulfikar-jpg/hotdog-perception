"""
Step 5: run a trained ACT policy on the SO-101, with or without live YOLO.

The script reads the policy's config: if the policy was trained with
`observation.environment_state` (the ACT + YOLO version), YOLO runs on the overhead
camera every frame and its 17 numbers are fed in, exactly as in add_yolo_state.py.
A plain ACT policy runs without YOLO.

Usage (lerobot-env, from the hotdog-perception folder):
  python tools/run_with_yolo.py --policy outputs/train/act_yolo_sausage_51/checkpoints/last/pretrained_model --port COM5 --overhead 1 --wrist 2
  python tools/run_with_yolo.py --policy outputs/train/act_plain_sausage_51b/checkpoints/last/pretrained_model --port COM5 --overhead 1 --wrist 2

Keys in the preview window: q = stop the run.   Ctrl + C in PowerShell also stops it.
Add --dry-run to test cameras + YOLO + policy without moving the arm.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ENV = "observation.environment_state"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="folder with config.json + model.safetensors")
    ap.add_argument("--port", required=True, help="follower arm port, e.g. COM5")
    ap.add_argument("--robot-id", default="hotdog_follower", help="name of the calibration file")
    ap.add_argument("--overhead", type=int, required=True, help="overhead camera index")
    ap.add_argument("--wrist", type=int, required=True, help="wrist camera index")
    ap.add_argument("--task", default="Place the hot dog sausage into the bun.")
    ap.add_argument("--duration", type=float, default=60, help="seconds per run")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--yolo-model", default=None,
                    help="default: perception/weights/seg_v6.pt for 22-number policies, best.pt for 17-number ones")
    ap.add_argument("--max-step", type=float, default=None,
                    help="optional safety limit: max change per joint per frame (degrees)")
    ap.add_argument("--dry-run", action="store_true", help="run everything but never send actions to the arm (it holds still)")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.common.control_utils import predict_action
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
    from lerobot.robots.utils import make_robot_from_config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading policy from {args.policy} on {device} ...")
    policy = ACTPolicy.from_pretrained(args.policy)
    policy.to(device)
    policy.eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.policy,
                                         preprocessor_overrides={"device_processor": {"device": str(device)}})
    inputs = policy.config.input_features
    use_yolo = ENV in inputs
    cams = [k.split(".")[-1] for k in inputs if k.startswith("observation.images.")]
    print(f"Policy inputs: {list(inputs)}  ->  YOLO {'ON' if use_yolo else 'off'}")

    tracker = None
    if use_yolo:
        from add_yolo_state import StateTracker
        from ultralytics import YOLO
        want = int(inputs[ENV].shape[0])
        wdir = Path(__file__).resolve().parents[1] / "perception" / "weights"
        yolo_path = args.yolo_model or str(wdir / ("seg_v6.pt" if want == 22 else "best.pt"))
        print(f"YOLO model: {yolo_path}")
        tracker = StateTracker(YOLO(yolo_path))
        if len(tracker.state_names) != want:
            raise SystemExit(f"This policy expects {want} YOLO numbers but the YOLO model gives "
                             f"{len(tracker.state_names)}. Use the YOLO model it was trained with "
                             f"(box model = 17, outline model = 22) via --yolo-model.")

    cam_cfg = {"overhead": OpenCVCameraConfig(index_or_path=args.overhead, fps=args.fps, width=640, height=480),
               "wrist": OpenCVCameraConfig(index_or_path=args.wrist, fps=args.fps, width=640, height=480)}
    robot = make_robot_from_config(SOFollowerRobotConfig(
        port=args.port, id=args.robot_id, cameras={k: v for k, v in cam_cfg.items() if k in cams},
        max_relative_target=args.max_step))
    robot.connect()
    print("Robot connected. Starting in 3 s ... (q in the window or Ctrl + C to stop)")
    time.sleep(3)

    policy.reset()
    if tracker:
        tracker.reset()
    t0 = time.perf_counter()
    n = 0
    try:
        while time.perf_counter() - t0 < args.duration:
            tick = time.perf_counter()
            obs = robot.get_observation()
            frame = {"observation.state": np.array([obs[f"{m}.pos"] for m in MOTORS], dtype=np.float32)}
            for c in cams:
                frame[f"observation.images.{c}"] = obs[c]  # RGB, H x W x 3
            state = None
            if tracker:
                bgr = cv2.cvtColor(obs["overhead"], cv2.COLOR_RGB2BGR)
                state = tracker(bgr)
                frame[ENV] = state
            action = predict_action(frame, policy, device, pre, post, use_amp=False,
                                    task=args.task, robot_type="so_follower")
            action = action.squeeze(0).cpu().numpy()
            if not args.dry_run:
                robot.send_action({f"{m}.pos": float(a) for m, a in zip(MOTORS, action)})

            if not args.no_window and "overhead" in obs:
                vis = cv2.cvtColor(obs["overhead"], cv2.COLOR_RGB2BGR)
                if state is not None:
                    names = tracker.state_names
                    for k, nm in enumerate(names):
                        if not nm.endswith(".x"):
                            continue
                        obj = nm[:-2]
                        if state[names.index(f"{obj}.seen")] > 0:
                            p = (int(state[k] * vis.shape[1]), int(state[k + 1] * vis.shape[0]))
                            cv2.circle(vis, p, 6, (255, 0, 255), -1)
                            cv2.putText(vis, obj, (p[0] + 8, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
                cv2.putText(vis, f"{time.perf_counter() - t0:5.1f}s  {'ACT+YOLO' if use_yolo else 'ACT'}"
                            f"{'  DRY RUN' if args.dry_run else ''}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if "wrist" in obs:
                    wr = cv2.cvtColor(obs["wrist"], cv2.COLOR_RGB2BGR)
                    wr = cv2.resize(wr, (int(wr.shape[1] * vis.shape[0] / wr.shape[0]), vis.shape[0]))
                    cv2.putText(wr, "wrist", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    vis = np.hstack([vis, wr])
                try:
                    cv2.imshow("run (q = stop)", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    print("No preview window available (headless OpenCV); continuing without it.")
                    args.no_window = True
            n += 1
            time.sleep(max(0.0, 1 / args.fps - (time.perf_counter() - tick)))
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        dur = time.perf_counter() - t0
        print(f"{n} steps in {dur:.1f}s ({n / max(dur, 1e-6):.1f} Hz)")
        robot.disconnect()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


if __name__ == "__main__":
    main()
