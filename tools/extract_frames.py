"""
Extract labeled-ready frames from a LeRobot dataset's camera videos, per episode.

Handles both LeRobot dataset layouts:
  v3.x : videos/observation.images.<cam>/chunk-XXX/file-XXX.mp4  (many episodes per file)
         + meta/episodes/**/*.parquet with per-episode timestamps
  v2.x : videos/chunk-XXX/observation.images.<cam>/episode_XXXXXX.mp4 (one episode per file)

Uses the ffmpeg CLI (not OpenCV) because LeRobot encodes videos as AV1, which
pip's opencv-python often cannot decode.

Output:  <out>/<cam>/ep003_0012.jpg   (episode number kept in the name so you can
         split train/val by episode later)

Usage:
  python tools/extract_frames.py --dataset data/andrew_ds --out data/frames --fps 2
  python tools/extract_frames.py --dataset data/andrew_ds --out data/frames --cams overhead wrist --fps 1
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path


def run_opencv(video, out_pattern, fps, start=None, end=None):
    """Fallback when ffmpeg is unavailable (works for H.264 videos)."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  OpenCV could not open {video}")
        return False
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if start:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    step = max(1, round(vfps / fps))
    i, saved = 0, 0
    t = start or 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if end is not None and t > end:
            break
        if i % step == 0:
            saved += 1
            cv2.imwrite(str(out_pattern).replace("%04d", f"{saved:04d}"), frame)
        i += 1
        t += 1.0 / vfps
    cap.release()
    if saved == 0:
        print(f"  no frames decoded from {video} (codec may be AV1 -> install ffmpeg)")
        return False
    return True


def run_ffmpeg(video, out_pattern, fps, start=None, end=None):
    if shutil.which("ffmpeg") is None:
        return run_opencv(video, out_pattern, fps, start, end)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if end is not None:
        cmd += ["-to", f"{end:.3f}"]
    cmd += ["-i", str(video), "-vf", f"fps={fps}", "-q:v", "2", str(out_pattern)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ffmpeg failed on {video}: {result.stderr.strip()[:300]}")
        return False
    return True


def episodes_from_v3_meta(ds, cam_key):
    """Return list of (episode_index, video_path, from_ts, to_ts) using v3 metadata, or None."""
    files = sorted((ds / "meta" / "episodes").rglob("*.parquet"))
    if not files:
        return None
    try:
        import pandas as pd
    except ImportError:
        print("pandas/pyarrow not installed -> pip install pandas pyarrow")
        return None
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    p = f"videos/{cam_key}/"
    needed = [p + "chunk_index", p + "file_index", p + "from_timestamp", p + "to_timestamp"]
    if not all(c in df.columns for c in needed):
        return None
    out = []
    for _, r in df.iterrows():
        video = ds / "videos" / cam_key / f"chunk-{int(r[p + 'chunk_index']):03d}" / f"file-{int(r[p + 'file_index']):03d}.mp4"
        out.append((int(r["episode_index"]), video, float(r[p + "from_timestamp"]), float(r[p + "to_timestamp"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="local folder of the downloaded LeRobot dataset")
    ap.add_argument("--out", default="data/frames")
    ap.add_argument("--cams", nargs="+", default=["overhead", "wrist"])
    ap.add_argument("--fps", type=float, default=2.0, help="frames per second to extract")
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found -> using OpenCV (fine for H.264 videos).")

    ds = Path(args.dataset)
    for cam in args.cams:
        cam_key = f"observation.images.{cam}"
        out_dir = Path(args.out) / cam
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {cam_key} ===")

        episodes = episodes_from_v3_meta(ds, cam_key)
        if episodes:  # v3 layout: cut each episode out of the shared files
            for ep, video, t0, t1 in episodes:
                if not video.exists():
                    print(f"  missing {video}")
                    continue
                run_ffmpeg(video, out_dir / f"ep{ep:03d}_%04d.jpg", args.fps, t0, t1)
                print(f"  episode {ep}: {t1 - t0:.1f}s")
        else:  # v2 layout or plain videos: one file = one episode
            videos = sorted(v for v in ds.rglob("*.mp4") if cam_key in v.as_posix())
            if not videos:
                print(f"  no videos found for {cam_key} (check the camera name in the dataset)")
                continue
            for i, video in enumerate(videos):
                m = re.search(r"episode_(\d+)", video.name)
                ep = int(m.group(1)) if m else i
                run_ffmpeg(video, out_dir / f"ep{ep:03d}_%04d.jpg", args.fps)
                print(f"  {video.name} -> episode {ep}")

        n = len(list(out_dir.glob("*.jpg")))
        print(f"  {n} frames written to {out_dir}")


if __name__ == "__main__":
    main()
