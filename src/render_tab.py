"""Convert a CSV of note events into ASCII guitar tab.

String assignment is greedy hand-position-minimizing. If a hand-position CSV
is supplied (--hand-csv), candidates near the visually-observed fret region
are scored lower, fusing audio + video signals.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STRING_MIDI = [40, 45, 50, 55, 59, 64]   # low E ... high e (MIDI)
STRING_NAMES = ["E", "A", "D", "G", "B", "e"]
MAX_FRET = 19


@dataclass
class Note:
    start: float
    end: float
    pitch: int
    amp: float


@dataclass
class TabNote:
    start: float
    string: int
    fret: int


def candidates(pitch: int) -> list[tuple[int, int]]:
    return [
        (s, pitch - p) for s, p in enumerate(STRING_MIDI)
        if 0 <= pitch - p <= MAX_FRET
    ]


def drop_octave_artifacts(notes: list[Note], window: float = 0.06) -> list[Note]:
    """If a note at pitch P fires near a note at P-12 with lower amplitude,
    treat it as an octave-up false positive and drop it. Basic Pitch is
    known to do this on sustained guitar tones."""
    by_start = sorted(notes, key=lambda n: n.start)
    keep = [True] * len(by_start)
    for i, n in enumerate(by_start):
        for j in range(max(0, i - 8), min(len(by_start), i + 9)):
            if i == j or not keep[j]:
                continue
            m = by_start[j]
            if abs(m.start - n.start) > window:
                continue
            # If m sits 12 (or 24) semitones below n, with higher amplitude, drop n
            if (m.pitch == n.pitch - 12 or m.pitch == n.pitch - 24) and m.amp > n.amp * 0.7:
                keep[i] = False
                break
    return [n for n, k in zip(by_start, keep) if k]


def group_chords(notes: list[Note], window: float) -> list[list[Note]]:
    if not notes:
        return []
    notes = sorted(notes, key=lambda n: n.start)
    groups: list[list[Note]] = [[notes[0]]]
    for n in notes[1:]:
        if n.start - groups[-1][0].start <= window:
            groups[-1].append(n)
        else:
            groups.append([n])
    return groups


def assign_chord(chord: list[Note], last_string: int, last_fret: int,
                 fret_prior: float | None) -> list[TabNote]:
    chord = sorted(chord, key=lambda n: n.pitch)
    used: set[int] = set()
    out: list[TabNote] = []
    cur_s, cur_f = last_string, last_fret
    for n in chord:
        cands = [(s, f) for (s, f) in candidates(n.pitch) if s not in used]
        if not cands:
            continue
        def cost(sf):
            s, f = sf
            c = abs(f - cur_f) * 1.0 + abs(s - cur_s) * 0.3 + f * 0.05
            if fret_prior is not None:
                c += abs(f - fret_prior) * 0.7
            return c
        s, f = min(cands, key=cost)
        used.add(s)
        out.append(TabNote(n.start, s, f))
        cur_s, cur_f = s, f
    return out


def load_hand_csv(path: Path) -> list[tuple[float, float]]:
    """Returns list of (time_s, estimated_fret_center)."""
    out = []
    with path.open() as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                t = float(row["time_s"])
                fret = float(row["est_fret"])
                out.append((t, fret))
            except (KeyError, ValueError):
                continue
    return sorted(out)


def hand_at(t: float, hand: list[tuple[float, float]]) -> float | None:
    if not hand:
        return None
    # Nearest in time
    best = min(hand, key=lambda x: abs(x[0] - t))
    if abs(best[0] - t) > 1.0:
        return None
    return best[1]


def assign(notes: list[Note], chord_window: float, hand: list[tuple[float, float]]) -> list[list[TabNote]]:
    last_s, last_f = 2, 1
    out: list[list[TabNote]] = []
    for chord in group_chords(notes, chord_window):
        if out:
            frets_last = sorted(t.fret for t in out[-1])
            last_f = frets_last[len(frets_last) // 2]
            last_s = out[-1][-1].string
        prior = hand_at(chord[0].start, hand) if hand else None
        tabbed = assign_chord(chord, last_s, last_f, prior)
        if tabbed:
            out.append(tabbed)
    return out


def render(chords: list[list[TabNote]], window_start: float, window_end: float,
           cells_per_sec: float = 16.0, max_width: int = 120) -> str:
    n_cells = int(round((window_end - window_start) * cells_per_sec))
    rows = [["-"] * n_cells for _ in range(6)]
    for chord in chords:
        if not chord:
            continue
        t = chord[0].start
        if t < window_start or t >= window_end:
            continue
        cell = int(round((t - window_start) * cells_per_sec))
        if cell >= n_cells:
            continue
        for tn in chord:
            row = 5 - tn.string
            label = str(tn.fret)
            # Find a nearby empty/compatible slot if collision
            for off in range(0, 3):
                c = cell + off
                if c + len(label) > n_cells:
                    break
                if all(rows[row][c + i] == "-" for i in range(len(label))):
                    for i, ch in enumerate(label):
                        rows[row][c + i] = ch
                    break

    lines: list[str] = []
    for cs in range(0, n_cells, max_width):
        ce = min(cs + max_width, n_cells)
        t0 = window_start + cs / cells_per_sec
        t1 = window_start + ce / cells_per_sec
        lines.append(f"# {t0:5.2f}s - {t1:5.2f}s")
        for row, name in enumerate(STRING_NAMES[::-1]):
            lines.append(f"{name}|" + "".join(rows[row][cs:ce]) + "|")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=ROOT / "out" / "notes.csv")
    p.add_argument("--out", type=Path, default=ROOT / "out" / "tab.txt")
    p.add_argument("--hand-csv", type=Path, default=ROOT / "out" / "hand_position.csv")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=12.0)
    p.add_argument("--cells-per-sec", type=float, default=16.0)
    p.add_argument("--min-amp", type=float, default=0.35)
    p.add_argument("--min-duration", type=float, default=0.04,
                   help="Drop note events shorter than this many seconds")
    p.add_argument("--max-pitch", type=int, default=84)
    p.add_argument("--chord-window", type=float, default=0.080)
    args = p.parse_args()

    raw: list[Note] = []
    with args.csv.open() as f:
        r = csv.DictReader(f)
        for row in r:
            amp = float(row["amplitude"])
            pitch = int(row["midi_pitch"])
            start = float(row["start_s"])
            end = float(row["end_s"])
            if amp < args.min_amp or pitch > args.max_pitch:
                continue
            if end - start < args.min_duration:
                continue
            raw.append(Note(start, end, pitch, amp))

    notes = drop_octave_artifacts(raw)
    hand = load_hand_csv(args.hand_csv) if args.hand_csv.exists() else []

    chords = assign(notes, args.chord_window, hand)
    text = render(chords, args.start, args.end, args.cells_per_sec)

    header = (
        f"# Tab from {args.csv.name}\n"
        f"# Window {args.start:.2f}s - {args.end:.2f}s  ({args.cells_per_sec:.0f} cells/sec)\n"
        f"# Filters: min_amp={args.min_amp}  min_duration={args.min_duration}s  "
        f"max_pitch={args.max_pitch}  chord_window={args.chord_window}s\n"
        f"# Raw notes: {len(raw)}  after octave-filter: {len(notes)}  chords: {len(chords)}  "
        f"hand-priors: {len(hand)}\n\n"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(header + text + "\n")
    print(header + text)


if __name__ == "__main__":
    main()
