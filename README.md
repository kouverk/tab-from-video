# tab-from-video

Extract a guitar tab from a video of someone playing — by combining audio
transcription with visual hand-position from frames.

## Why

Existing audio-to-tab tools (Spotify Basic Pitch, TabCNN, Klangio) handle the
"what notes are sounding" part fairly well for solo guitar. They struggle with
the "which string/fret produced each note" ambiguity, because the same pitch
maps to multiple positions on the fretboard.

If you also have video of the player's left hand, you can constrain the
search to physically-reachable positions, which is the core idea of recent
work like Bertin et al. 2024 ("Leveraging Computer Vision Networks for Guitar
Tablature Transcription").

## Pipeline

```
.mov (full speed)
  ├── ffmpeg ──► audio.wav ──► Basic Pitch ──► note events (pitch + time)
  │
  └── ffmpeg ──► frames ──► hand pose (MediaPipe Hands) ──► fret region
                                                              │
note events + fret region ──► string/fret assignment ──► ASCII tab
```

## Current status

Phase 1 (audio-only) and Phase 2 (audio + visual fusion) are both working
end-to-end. The renderer accepts a hand-position CSV and biases the
string/fret choice toward the visually-observed fret region.

Limitations:
- The hand-pose calibration in `src/hand_pose.py` is a rough piecewise-linear
  map from normalized x to fret number, hand-tuned to one specific camera
  angle. Re-shoot the camera and you'll need to re-calibrate `DEFAULT_CALIB`.
- MediaPipe occasionally locks onto the picking hand instead of the fretting
  hand. We pick the larger bounding box as a tiebreaker, which mostly works.
- Octave artifacts from Basic Pitch are filtered heuristically in
  `drop_octave_artifacts`; tune the threshold per recording if needed.

## Setup

```bash
pyenv local 3.11.14
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Usage

```bash
# Phase 1: audio → notes → tab (audio only)
python -m src.extract path/to/video.mov     # writes data/audio.wav
python -m src.audio_to_notes                # writes out/notes.csv + out/notes.mid

# Phase 2: video → hand-position CSV (use a slow-mo version for sharper frames)
python -m src.hand_pose --video path/to/video_slow.mov --speed-factor 8.0

# Render tab. If out/hand_position.csv exists it gets fused automatically.
python -m src.render_tab                    # writes out/tab.txt
```
