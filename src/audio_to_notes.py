"""Run Basic Pitch on an audio file. Output: MIDI + CSV note events."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

from basic_pitch.inference import predict
from basic_pitch import ICASSP_2022_MODEL_PATH

ROOT = Path(__file__).resolve().parents[1]


def transcribe(audio: Path, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_output, midi_data, note_events = predict(str(audio), ICASSP_2022_MODEL_PATH)

    midi_path = out_dir / "notes.mid"
    midi_data.write(str(midi_path))

    csv_path = out_dir / "notes.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "end_s", "midi_pitch", "amplitude", "pitch_bend"])
        for ev in note_events:
            start_s, end_s, midi_pitch, amplitude, pitch_bend = ev
            w.writerow([f"{start_s:.4f}", f"{end_s:.4f}", midi_pitch, f"{amplitude:.4f}",
                        ";".join(f"{b:.3f}" for b in pitch_bend) if pitch_bend else ""])

    return midi_path, csv_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("audio", type=Path, nargs="?", default=ROOT / "data" / "audio.wav")
    p.add_argument("--out-dir", type=Path, default=ROOT / "out")
    args = p.parse_args()
    midi_path, csv_path = transcribe(args.audio, args.out_dir)
    print(f"wrote {midi_path}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
