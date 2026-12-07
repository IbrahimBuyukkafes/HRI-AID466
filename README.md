# HRI-AID466

Engagement-Aware Robot Explanations: a virtual robot that adapts its narration to real-time boredom detection (AID 466 term project).

## Requirements

- **Anaconda or Miniconda**, with a conda environment named `hri` on **Python 3.11** (3.10 does not work: the pinned `numpy`, `pandas` and `scipy` versions need 3.11+).
- A webcam (for the perception part) and speakers (for the robot).
- Internet only for the first setup (packages, model) and for regenerating robot audio.

## Setup

Run everything from the project root, in the conda environment `hri` (a separate environment, so the pinned packages do not clash with the Anaconda base install). Once:

**Windows (PowerShell / Anaconda Prompt):**

```powershell
cd C:\path\to\HRI-AID466
conda create -n hri python=3.11
conda activate hri
pip install -r requirements.txt
curl.exe -L -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

**Linux / macOS:**

```bash
cd path/to/HRI-AID466
conda create -n hri python=3.11
conda activate hri
pip install -r requirements.txt
curl -L -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

Every later session starts with:

```
cd <project folder>
conda activate hri
```

The MediaPipe model (`models/face_landmarker.task`, ~3.7 MB) is not stored in git (`models/` is in `.gitignore`), so everyone downloads it with the last command above. It can also be downloaded in a browser from the same link and saved as `models/face_landmarker.task`.

> In Windows PowerShell write `curl.exe`, not `curl`: plain `curl` is an alias for `Invoke-WebRequest` and does not accept `-L -o`.

Check the setup:

```bash
python -c "from src.perception.landmarks import FaceLandmarks; FaceLandmarks().close(); print('model OK')"
```

## Running

After `conda activate hri` (see Setup), from the project root:

| Command | What it does |
|---|---|
| `python scripts/run_perception_demo.py` | Webcam → 30 s calibration → live engagement score with the 0.4 threshold. Keys: `q` quit, `c` recalibrate. Nothing is recorded. |
| `python scripts/run_robot_demo.py` | The virtual robot, keyboard-controlled (keys in [src/robot/README.md](src/robot/README.md)). |
| `python scripts/run_session.py --participant P01 --sequence 1` | A full study session (see below). |
| `python scripts/check_session_log.py data/P01` | Checks a session's logs and prints a pass/fail report. |

### Study session (`scripts/run_session.py`)

```bash
conda activate hri
python scripts/run_session.py --participant P01 --sequence 1 [--mock] [--static] [--content content/topics_test.json]
```

Flow: calibration (the robot plays `introduction.mp3` while the 30 s baseline is recorded; if the audio is shorter, the robot waits) → block 1 → "Lütfen anketleri doldurun" screen (experimenter presses SPACE) → block 2 → thank-you screen (ESC closes).
If the calibration is insufficient (too few seconds with a face, or no straight-look reference), a warning for the experimenter appears: R recalibrates, SPACE continues anyway.

| Sequence | Block 1 | Block 2 |
|---|---|---|
| 1 | K1 – A (fixed) | K2 – B (adaptive) |
| 2 | K1 – B | K2 – A |
| 3 | K2 – A | K1 – B |
| 4 | K2 – B | K1 – A |

K1/K2 map to topic ids in `config/default.yaml` (`session.topics`); assign participants to the sequences in rotation (1, 2, 3, 4, 1, …).

| Option / key | Effect |
|---|---|
| `--mock` | No camera. Hold **↓** for a low score (0.2), release for a high one (0.8). Calibration takes 5 s. For testing the flow and the policy. |
| `--content FILE` | Narration file (default `content/topics.json`). `content/topics_test.json` is a 6-segment test topic (the two bees segments repeated, existing audio) for testing the adaptation until the real topics exist; such sessions are logged with `content=test` in `session_start`. Not for the study. |
| `--static` | Static robot image (`assets/robot_static.png`, drawn once from the avatar) with audio, no animation (fallback in proposal Sec. 8). Recorded in the `session_start` event. |
| `--quit-after S` | Acts as if ESC were pressed after S seconds (automatic smoke test). |
| ESC | Abort safely: logs `aborted` and `session_end status=aborted`. |
| P | Pause / resume during a block (the policy does not count paused seconds). |

Timing: perception runs in a background thread and publishes one 1-second window at a time. A separate tick thread writes one tick row per window as soon as it arrives (`fresh = 1`) and only then feeds the policy; if no window arrives within `session.tick_timeout_s` (1.3 s) it writes a stale row (`fresh = 0`, no signals) that the policy ignores. Ticks therefore do not depend on the pygame loop: dragging the window, which freezes the loop on Windows, no longer delays or merges ticks (it can still delay a segment start, which the log check reports). For the study set `session.fullscreen: true`.

Logs (never overwritten; an existing ID is refused):

- `data/<ID>_ticks.csv`: one row per perception window (≈ 1 s): time, sequence, phase, block, condition, topic, segment, strategy, speaking, `fresh`, `window_id`, `window_t` (window end), `window_lag_s`, `n_frames` and `proc_ms` (frames processed in the window, ms per frame), score, face ratio, all raw per-second signals (incl. `mean_ear`), sub-scores, `low_run_s`, `disengaged_flag`, `cooldown_left_s`. Numbers only; no image, audio or landmark data.
- `data/<ID>_events.csv`: `session_start`, `calibration_start`, `calibration_done`, `calibration_insufficient`, `block_start`, `segment_start`, `segment_end`, `disengaged`, `adaptation_triggered`, `block_end`, `break_start`, `break_end`, `paused`, `resumed`, `aborted`, `session_end`, each with a short `key=value;…` detail.

Adaptation rule (`src/adaptation/policy.py`, values in `config/default.yaml` → `policy`): each new window with a score below `threshold` (0.4) adds 1 s to `low_run_s`; a score at or above it resets it; seconds without a face neither count nor reset; segment boundaries do not reset it. At `low_duration_s` (8 s) the disengaged flag is set. At the next segment boundary condition B switches to the next alternative strategy (rotating, never twice in a row) unless the last adaptation was less than `cooldown_s` (20 s) ago; only an applied adaptation resets the counter and the flag, so the next one needs a new 8 s run. If the cooldown blocks it, the flag is carried to the next boundary while the score is still below the threshold. A always uses `standard` (the flag is still logged). Every block starts with `standard`, with the score's moving average reset (the calibration is kept).

### Checking a session (`scripts/check_session_log.py`)

```
conda activate hri
python scripts/check_session_log.py data/P01
```

Prints `GECTI`/`KALDI` (pass/fail) per check and exits with 1 if any check failed: tick interval (mean ≈ 1.0 s, max ≤ 1.5 s), segment_end → segment_start delay (< 0.3 s), a run of at least 8 s below the threshold since the previous adaptation before every adaptation, adaptations ≥ 20 s apart, no strategy twice in a row, no adaptation in A blocks, perception freshness in blocks (≥ 95 % of ticks with a new window, at most 1 stale tick in a row, no skipped window). It also reports per block the mean face ratio (warning below 0.8), seconds without a score, the share of time below the threshold, and the adaptation count (warning if a B block had none). Limits are in `config/default.yaml` (`check`, `policy`).

### Unit tests

```
conda activate hri
python -m pytest
```

Step-by-step test scripts for the perception pipeline (each opens a window, `q` quits):

| Script | Shows |
|---|---|
| `scripts/test_camera.py` | Camera image and fps |
| `scripts/test_landmarks.py` | 478 face landmarks on the image |
| `scripts/test_features.py` | Per-frame signals: EAR, MAR, head pose, gaze, fidget, AUs |
| `scripts/test_window.py` | One summary row per second |
| `scripts/test_calibration.py` | 30 s calibration, then the μ/σ table |
| `scripts/test_engagement.py` | Calibration, then the score and sub-scores |

Without activating the environment: `conda run -n hri python scripts/run_perception_demo.py`.

## Project layout

| Path | Contents |
|---|---|
| `src/perception/` | Camera, face landmarks, per-frame signals, 1 s windows, calibration, engagement score |
| `src/robot/` | Virtual robot: avatar, TTS playback, lip sync, narration (see [src/robot/README.md](src/robot/README.md)) |
| `src/perception/runner.py`, `mock.py` | Perception in a background thread for the study app; keyboard stand-in for `--mock` |
| `src/adaptation/` | Adaptation policy (pure logic, no camera or pygame) |
| `src/datalog/` | Session logger (ticks and events CSV) |
| `tests/` | Unit tests (pytest) for the policy and the logger |
| `config/default.yaml` | Perception, score and adaptation parameters |
| `content/topics.json` | Narration texts with all strategy variants |
| `assets/audio/` | Pre-generated narration audio |
| `scripts/` | Study session, log check, demos and test scripts |
| `models/`, `data/` | MediaPipe model and study data; not in git |

## Configuration

Default parameters are in `config/default.yaml`; they are starting values and will be tuned in the pilot. Eye closure (PERCLOS) uses a personal threshold by default (`thresholds.ear_mode: personal`): 0.70 × the person's open-eye EAR measured in the first 5 s of the calibration (`ear_ratio`); `ear_mode: fixed` goes back to the fixed `ear_closed: 0.20`. If the score is too low or too high in normal attention, change `perception.sigmoid_shift` and `weights` first, and `policy.threshold` last.

Robot window, colours and TTS voice are in `src/robot/settings.py`.

## Notes for developers

- **Import `src.perception.camera` before `cv2`.** `camera.py` sets `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` before OpenCV loads; otherwise opening the camera on Windows takes ~9 s instead of ~1 s. The variable only takes effect if it is set before the first `import cv2` anywhere in the process, so the main program must import `camera.py` first (see `scripts/test_camera.py`).
- **Windows camera backend:** the camera is opened with Media Foundation (MSMF). With DirectShow the test webcam stays in uncompressed YUY2 at 720p and gives only ~10 fps; MSMF gives 30 fps. On Linux/macOS OpenCV picks the default backend.
- **Calibration measures a straight-look reference.** The first 5 s of the 30 s calibration record the person's own head pose and iris ratio while looking at the screen (the camera is not centred on the screen). "Looking at the screen" and head deviation are measured relative to it.
- **Regenerating robot audio** (`scripts/generate_audio.py`) needs internet and ffmpeg; playback does not. See [src/robot/README.md](src/robot/README.md).
- **Privacy:** webcam frames are processed in memory only; no video, image or audio is written to disk.
