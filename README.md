# HRI-AID466

Engagement-Aware Robot Explanations: a virtual robot that adapts its narration to real-time boredom detection (AID 466 term project).

## Requirements

- **Python 3.11 or newer (3.12 recommended).** Python 3.10 does not work: the pinned `numpy`, `pandas` and `scipy` versions need 3.11+.
  - Ubuntu 22.04 ships 3.10. Install 3.12 with:
    `sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt install python3.12 python3.12-venv`
- A webcam (for the perception part) and speakers (for the robot).
- Internet only for the first setup (packages, model) and for regenerating robot audio.

## Setup

Run everything from the project root. Use a virtual environment so the pinned packages do not clash with a global/Anaconda install.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
curl.exe -L -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

**Linux / macOS:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
curl -L -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

The MediaPipe model (`models/face_landmarker.task`, ~3.7 MB) is not stored in git (`models/` is in `.gitignore`), so everyone downloads it with the last command above. It can also be downloaded in a browser from the same link and saved as `models/face_landmarker.task`.

> In Windows PowerShell write `curl.exe`, not `curl`: plain `curl` is an alias for `Invoke-WebRequest` and does not accept `-L -o`.

Check the setup:

```bash
python -c "from src.perception.landmarks import FaceLandmarks; FaceLandmarks().close(); print('model OK')"
```

## Running

With the virtual environment activated (see Setup), from the project root:

| Command | What it does |
|---|---|
| `python scripts/run_perception_demo.py` | Webcam → 30 s calibration → live engagement score with the 0.4 threshold. Keys: `q` quit, `c` recalibrate. Nothing is recorded. |
| `python scripts/run_robot_demo.py` | The virtual robot, keyboard-controlled (keys in [src/robot/README.md](src/robot/README.md)). |

Step-by-step test scripts for the perception pipeline (each opens a window, `q` quits):

| Script | Shows |
|---|---|
| `scripts/test_camera.py` | Camera image and fps |
| `scripts/test_landmarks.py` | 478 face landmarks on the image |
| `scripts/test_features.py` | Per-frame signals: EAR, MAR, head pose, gaze, fidget, AUs |
| `scripts/test_window.py` | One summary row per second |
| `scripts/test_calibration.py` | 30 s calibration, then the μ/σ table |
| `scripts/test_engagement.py` | Calibration, then the score and sub-scores |

Without activating the environment, call its Python directly: `.venv\Scripts\python scripts\run_perception_demo.py` (Windows) or `.venv/bin/python scripts/run_perception_demo.py` (Linux/macOS).

## Project layout

| Path | Contents |
|---|---|
| `src/perception/` | Camera, face landmarks, per-frame signals, 1 s windows, calibration, engagement score |
| `src/robot/` | Virtual robot: avatar, TTS playback, lip sync, narration (see [src/robot/README.md](src/robot/README.md)) |
| `src/adaptation/`, `src/datalog/` | Adaptation policy and logging (to be implemented) |
| `config/default.yaml` | Perception, score and adaptation parameters |
| `content/topics.json` | Narration texts with all strategy variants |
| `assets/audio/` | Pre-generated narration audio |
| `scripts/` | Demos and test scripts |
| `models/`, `data/` | MediaPipe model and study data; not in git |

## Configuration

Default parameters are in `config/default.yaml`; they are starting values and will be tuned in the pilot. If the score is too low or too high in normal attention, change `perception.sigmoid_shift` and `weights` first, and `policy.disengaged_threshold` last.

Robot window, colours and TTS voice are in `src/robot/settings.py`.

## Notes for developers

- **Import `src.perception.camera` before `cv2`.** `camera.py` sets `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` before OpenCV loads; otherwise opening the camera on Windows takes ~9 s instead of ~1 s. The variable only takes effect if it is set before the first `import cv2` anywhere in the process, so the main program must import `camera.py` first (see `scripts/test_camera.py`).
- **Windows camera backend:** the camera is opened with Media Foundation (MSMF). With DirectShow the test webcam stays in uncompressed YUY2 at 720p and gives only ~10 fps; MSMF gives 30 fps. On Linux/macOS OpenCV picks the default backend.
- **Calibration measures a straight-look reference.** The first 5 s of the 30 s calibration record the person's own head pose and iris ratio while looking at the screen (the camera is not centred on the screen). "Looking at the screen" and head deviation are measured relative to it.
- **Regenerating robot audio** (`scripts/generate_audio.py`) needs internet and ffmpeg; playback does not. See [src/robot/README.md](src/robot/README.md).
- **Privacy:** webcam frames are processed in memory only; no video, image or audio is written to disk.
