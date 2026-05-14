"""Extract audio (and optional frames) from a video for downstream analysis."""
from __future__ import annotations
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def extract_audio(video: Path, out_wav: Path, mono: bool = True, sr: int = 22050) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", str(video),
        "-vn",
        "-ac", "1" if mono else "2",
        "-ar", str(sr),
        str(out_wav),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_wav


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "audio.wav")
    p.add_argument("--sr", type=int, default=22050, help="Sample rate (basic-pitch resamples to 22050 anyway)")
    args = p.parse_args()
    out = extract_audio(args.video, args.out, sr=args.sr)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
