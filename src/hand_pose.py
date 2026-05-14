"""Visual hand-pose tracking: detect the fretting hand across a video and
estimate an approximate fret-center in seconds-of-original-recording.

This Phase-2 stub samples frames from a (possibly slowed) video, runs
MediaPipe Hands to locate the left (fretting) hand, then projects the hand's
index-finger-tip onto an estimated neck axis to infer a normalized "neck
position" → approximate fret number.

The neck-to-fret calibration is intentionally heuristic. The orientation
assumption (nut on the left, body on the right) was verified against frames
extracted from data/losing_my_religion.mov where the soundhole is in the
upper-right and the hand sits in the lower-left.
"""
from __future__ import annotations
import argparse
import csv
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Heuristic calibration: where does fret X live in normalized x ∈ [0, 1]?
# Lower frets are LEFT in this footage. The hand is hovering, so we use the
# index-fingertip x as a proxy for "what fret you're roughly playing."
# Frame width is 852 px in losing_my_religion.mov. After eyeballing:
#   x_norm ≈ 0.10 ⇒ fret ~1
#   x_norm ≈ 0.45 ⇒ fret ~5
#   x_norm ≈ 0.65 ⇒ fret ~9
# These can be re-calibrated by checking known reference frames.
DEFAULT_CALIB = [(0.05, 1.0), (0.30, 3.0), (0.55, 7.0), (0.80, 12.0)]


@dataclass
class HandFrame:
    time_original_s: float       # converted back to original-tempo seconds
    detected: bool
    norm_x: float | None         # normalized x of index-finger tip (0..1, left→right)
    norm_y: float | None
    est_fret: float | None       # heuristic fret estimate at that hand position


def x_to_fret(x: float, calib: list[tuple[float, float]] = None) -> float:
    """Piecewise-linear interpolation from normalized x to fret number."""
    cal = calib or DEFAULT_CALIB
    if x <= cal[0][0]:
        return cal[0][1]
    if x >= cal[-1][0]:
        return cal[-1][1]
    for (x0, f0), (x1, f1) in zip(cal[:-1], cal[1:]):
        if x0 <= x <= x1:
            t = (x - x0) / (x1 - x0)
            return f0 + t * (f1 - f0)
    return cal[-1][1]


def iter_frames(video: Path, times_in_video_s: Iterable[float]) -> Iterable[tuple[float, np.ndarray]]:
    """Yield (time_in_video_s, BGR frame) using ffmpeg seek + pipe."""
    for t in times_in_video_s:
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{t:.3f}", "-i", str(video),
            "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-",
        ]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0 or not proc.stdout:
            continue
        buf = np.frombuffer(proc.stdout, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            continue
        yield t, img


def detect_hand(image: np.ndarray, hands) -> tuple[float | None, float | None]:
    """Return (norm_x, norm_y) of the fretting-hand index-fingertip, or (None, None).

    We treat the largest detected hand as the fretting hand. Index-fingertip
    is landmark 8 in MediaPipe Hands.
    """
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)
    if not res.multi_hand_landmarks:
        return None, None
    # Pick hand with largest bounding box (closer to camera ⇒ fretting hand)
    best = None
    best_area = -1.0
    for hand_landmarks in res.multi_hand_landmarks:
        xs = [lm.x for lm in hand_landmarks.landmark]
        ys = [lm.y for lm in hand_landmarks.landmark]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if area > best_area:
            best_area = area
            best = hand_landmarks
    if best is None:
        return None, None
    tip = best.landmark[8]  # index fingertip
    return float(tip.x), float(tip.y)


def run(video: Path, speed_factor: float, sample_times_original_s: list[float],
        out_csv: Path) -> list[HandFrame]:
    """speed_factor: 1.0 if `video` is original tempo, 8.0 if it's 1/8 speed."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    results: list[HandFrame] = []
    with mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.3,
    ) as hands:
        times_in_video = [t * speed_factor for t in sample_times_original_s]
        for t_video, img in iter_frames(video, times_in_video):
            x, y = detect_hand(img, hands)
            t_orig = t_video / speed_factor
            if x is None:
                results.append(HandFrame(t_orig, False, None, None, None))
            else:
                est = x_to_fret(x)
                results.append(HandFrame(t_orig, True, x, y, est))

    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "detected", "norm_x", "norm_y", "est_fret"])
        for r in results:
            w.writerow([
                f"{r.time_original_s:.4f}",
                int(r.detected),
                f"{r.norm_x:.4f}" if r.norm_x is not None else "",
                f"{r.norm_y:.4f}" if r.norm_y is not None else "",
                f"{r.est_fret:.2f}" if r.est_fret is not None else "",
            ])
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True,
                   help="Video file to sample (use slow-mo version for sharper hand poses)")
    p.add_argument("--speed-factor", type=float, default=1.0,
                   help="If video is N× slower than the original recording, pass N (e.g. 8.0 for 1/8 speed)")
    p.add_argument("--start", type=float, default=0.0, help="In ORIGINAL recording seconds")
    p.add_argument("--end", type=float, default=12.0)
    p.add_argument("--step", type=float, default=0.20, help="Sample interval, in ORIGINAL seconds")
    p.add_argument("--out", type=Path, default=ROOT / "out" / "hand_position.csv")
    args = p.parse_args()

    times = [args.start + i * args.step for i in range(int((args.end - args.start) / args.step) + 1)]
    results = run(args.video, args.speed_factor, times, args.out)
    n_det = sum(1 for r in results if r.detected)
    print(f"sampled {len(results)} frames; hand detected in {n_det}")
    print(f"wrote {args.out}")
    if n_det:
        ests = [r.est_fret for r in results if r.est_fret is not None]
        print(f"est_fret range: {min(ests):.1f} - {max(ests):.1f}  median: {sorted(ests)[len(ests)//2]:.1f}")


if __name__ == "__main__":
    main()
