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
| `python scripts/replay.py data/P01 --set ...` | Recomputes score and policy offline from a log with other settings (see *Offline tools*). |
| `python scripts/analyze_adaptations.py` | Score before / after the adaptations, per strategy, with an aligned plot. |
| `python scripts/fit_weights.py data/V*` | Suggests sub-score weights from validation sessions (never writes the config). |
| `python scripts/estimate_latency.py` | Simulated drop → flag → adaptation delays for the old and new settings. |

### Study session (`scripts/run_session.py`)

```bash
conda activate hri
python scripts/run_session.py --participant P01 --sequence 1 [--mock] [--static] [--validation]
                              [--content content/topics_test.json] [--yoked-from data/P01_events.csv]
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
| `--mock` | No camera. Hold **↓** for a low score (0.2), release for a high one (0.8); hold **←** for an "away" second (no face: score 0). Calibration takes 5 s. For testing the flow and the policy. |
| `--validation` | Detector validation (proposal Sec. 5.6, Claim 0): after every segment a "Bu bölümde ne kadar sıkıldınız? 1–5" screen (keys 1–5, event `boredom_rating`); the policy is not fed meanwhile (ticks with `phase = rating`). Observer key **G** during a segment: `observer_bored`, and `observer_label` 0/1 at the segment end. |
| `--yoked-from data/<ID>_events.csv` | Yoked control: the B blocks of the sequence run as condition C and replay `<ID>`'s B adaptations (same segments, same strategies), whatever this participant's engagement (`policy.c_mode: yoked`). Not part of the four sequences. |
| `--config FILE` | Another config file (tests). |
| `--content FILE` | Narration file (default `content/topics.json`). `content/topics_test.json` is a 6-segment test topic (the two bees segments repeated, existing audio) for testing the adaptation until the real topics exist; such sessions are logged with `content=test` in `session_start`. Not for the study. |
| `--static` | Static robot image (`assets/robot_static.png`, drawn once from the avatar) with audio, no animation, no expressions, no gaze following (fallback in proposal Sec. 8). Recorded in the `session_start` and `settings` events. |
| `--quit-after S` | Acts as if ESC were pressed after S seconds (automatic smoke test). |
| ESC | Abort safely: logs `aborted` and `session_end status=aborted`. |
| P | Pause / resume during a block (the policy does not count paused seconds). |

Timing: perception runs in a background thread and publishes one 1-second window at a time. A separate tick thread writes one tick row per window as soon as it arrives (`fresh = 1`) and only then feeds the policy; if no window arrives within `session.tick_timeout_s` (1.3 s) it writes a stale row (`fresh = 0`, no signals) that the policy ignores. Ticks therefore do not depend on the pygame loop: dragging the window, which freezes the loop on Windows, no longer delays or merges ticks (it can still delay a segment start, which the log check reports). For the study set `session.fullscreen: true`.

Logs (never overwritten; an existing ID is refused):

- `data/<ID>_ticks.csv`: one row per perception window (≈ 1 s): time, sequence, phase, block, condition, topic, segment, strategy, speaking, `fresh`, `window_id`, `window_t` (window end), `window_lag_s`, `n_frames` and `proc_ms` (frames processed in the window, ms per frame), score, face ratio, all raw per-second signals (incl. `mean_ear`), sub-scores, `low_run_s`, `disengaged_flag`, `cooldown_left_s`. Numbers only; no image, audio or landmark data.
- `data/<ID>_events.csv`: `session_start`, `settings` (the algorithm variant that ran), `calibration_start`, `calibration_done` (incl. the calibration score mean/SD and the threshold used), `calibration_insufficient`, `block_start`, `segment_start`, `segment_end`, `disengaged`, `adaptation_triggered`, `expression_start` (robot expression: type, segment, strategy, word index), `block_end`, `break_start`, `break_end`, `paused`, `resumed`, `aborted`, `session_end`; validation mode adds `boredom_rating`, `observer_bored`, `observer_label`. Each with a short `key=value;…` detail.
- Tick rows also carry `away` (1 = the face was lost long enough to count as looking away) and the gaze/eye signals `gaze_h`, `gaze_v`, `perclos_long`, `perclos_30s`.

Adaptation rule (`src/adaptation/policy.py`, values in `config/default.yaml` → `policy`): each new window with a smoothed score below `threshold` (0.4) adds 1 s to `low_run_s`; a score at or above it subtracts 1 s (leaky counter, `counter: leaky`; `reset` = the old rule, back to 0); seconds without a score neither count nor reset; segment boundaries do not reset it. The leaky counter is capped at `low_duration_s`. When a low second brings it to `low_duration_s` (8 s) the disengaged flag is set. A face lost for at least `perception.face_lost_min_s` (2 s) counts as looking away (score 0, `away = 1`) instead of "no data" (`face_lost_as_disengaged`). The score is smoothed with an EWMA (`perception.smoothing: ewma`, τ = 4 s; `moving_average` = the old 8 s mean). `threshold_mode: personal` sets the threshold per person from the calibration (mean − k·SD within bounds); default `fixed`. At the next segment boundary condition B switches to the next alternative strategy (rotating, never twice in a row) unless the last adaptation was less than `cooldown_s` (20 s) ago; only an applied adaptation resets the counter and the flag, so the next one needs a new 8 s run. If the cooldown blocks it, the flag is carried to the next boundary while the score is still below the threshold. A always uses `standard` (the flag is still logged). Every block starts with `standard`, with the score's smoothing reset (the calibration is kept). Condition C (not in the sequences) adapts at random boundaries or, with `--yoked-from`, replays another participant's B adaptations.

Robot behaviour (config `robot`, identical rules in A and B): the mouth follows the letters of the words (`mouth: visemes`; `legacy` = loudness-only ellipse), the eyes follow the participant's face (`gaze_follow`), and facial expressions are bound to the narration text (`expressions`): `curious` on sentences ending with `?`, `listening` in the pause after them, `surprised` at `{surprise}` marks in `content/topics.json`, `pleased` at the segment end. Marks and counts: [docs/expression_markup.md](docs/expression_markup.md).

### Checking a session (`scripts/check_session_log.py`)

```
conda activate hri
python scripts/check_session_log.py data/P01
```

Prints `GECTI`/`KALDI` (pass/fail) per check and exits with 1 if any check failed: tick interval (mean ≈ 1.0 s, max ≤ 1.5 s), segment_end → segment_start delay (< 0.3 s), a run of at least 8 s below the threshold since the previous adaptation before every adaptation, adaptations ≥ 20 s apart, no strategy twice in a row, no adaptation in A blocks, perception freshness in blocks (≥ 95 % of ticks with a new window, at most 1 stale tick in a row, no skipped window). It also reports per block the mean face ratio (warning below 0.8), seconds without a score, the share of time below the threshold, and the adaptation count (warning if a B block had none); baseline drift within the block (first vs last 30 s medians of slow raw signals in calibration-SD units, warning above 2), the share of "away" seconds (warning above 20 %), robot expression counts per condition (warning if A and B differ by more than 0.5 per segment), missing boredom ratings in validation mode, and whether a yoked C block replayed its plan. Logs with the `settings` event are checked with the counter that ran. Limits are in `config/default.yaml` (`check`, `policy`).

### Offline tools (`analysis_out/` is ignored by git)

| Script | What it does |
|---|---|
| `scripts/replay.py data/P01 [--set perception.smoothing=moving_average ...] [--grid key=v1,v2]` | Recomputes the score and the policy from a logged session (camera logs: from the raw signals; mock logs: policy only) and compares the logged run, the old settings and the new ones. In validation logs it reports Spearman and point-biserial correlations of the per-segment score with the boredom ratings and observer labels and checks Claim 0 (ρ ≤ −0.4). |
| `scripts/fit_weights.py data/V01 data/V02 ...` | Leave-one-participant-out logistic regression of "bored" (rating ≥ 4 or observer label) on the sub-scores; prints the AUC and suggested weights. Never writes the config; warns when there is too little data. |
| `scripts/run_session.py ... --scripted protocols/acted_v1.yaml` | Acted (labelled) session for detector development: timed instructions on screen, per-second labels, logs in `data/scripted/` (see `docs/DETECTOR.md`). |
| `scripts/evaluate_detectors.py "data/scripted/*_ticks.csv"` | Rule vs HMM detector (and `--variant`s) on acted sessions: AUC, latency, false alarms/min, ECE, forecast AUC, ROC and timeline plots. `--synthetic N` for a tooling check. |
| `scripts/fit_evidence.py`, `scripts/fit_hmm.py`, `scripts/calibration_report.py` | Learn evidence weights (leave-one-person-out), HMM emissions (`--supervised`) / transitions (EM), probability calibration (reliability, ECE, Platt). |
| `scripts/daisee_extract.py`, `scripts/daisee_train.py` | DAiSEE through our pipeline -> person-disjoint weights as a prior. |
| `scripts/analyze_adaptations.py [logs]` | Score and instant score 10 s before / after each segment boundary, grouped by strategy (B, C) and by "flag but no adaptation"; n, mean change, 95 % CI; aligned plot `analysis_out/adaptations_aligned.png`. Mock logs are skipped unless `--include-mock`. `--ips`: off-policy (IPS / SNIPS) strategy comparison when `policy.strategy_order: random`. |
| `scripts/estimate_latency.py [--csv]` | Simulated delays (drop → flag → next segment) for old/new smoothing and counter settings, with the real segment durations from the mp3 files. |

Every change against the proposal is listed with its reason and config key in [docs/DEVIATIONS.md](docs/DEVIATIONS.md).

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
| `scripts/test_features.py` | Per-frame signals: EAR, MAR, head pose, combined gaze (`gaze_h`, `gaze_v`), long eye closures, rigid-point fidget, AUs; `r` sets the straight-look reference |
| `scripts/test_window.py` | One summary row per second |
| `scripts/test_calibration.py` | 30 s calibration, then the μ/σ table |
| `scripts/test_engagement.py` | Calibration, then the score and sub-scores |

Without activating the environment: `conda run -n hri python scripts/run_perception_demo.py`.

## Project layout

| Path | Contents |
|---|---|
| `src/perception/` | Camera, face landmarks, per-frame signals, 1 s windows, calibration, engagement score |
| `src/robot/` | Virtual robot: avatar, expressions, TTS playback, viseme lip sync, narration (see [src/robot/README.md](src/robot/README.md)) |
| `src/analysis/` | Log reader and offline replay (used by `replay.py`, `fit_weights.py`, `analyze_adaptations.py`) |
| `docs/` | `DEVIATIONS.md` (changes vs. the proposal), `expression_markup.md` (robot expression marks) |
| `src/perception/runner.py`, `mock.py` | Perception in a background thread for the study app; keyboard stand-in for `--mock` |
| `src/adaptation/` | Adaptation policy (pure logic, no camera or pygame) |
| `src/datalog/` | Session logger (ticks and events CSV) |
| `tests/` | Unit tests (pytest): policy, logger, and one file per development stage (`test_stage*.py`) |
| `config/default.yaml` | Perception, score and adaptation parameters |
| `content/topics.json` | Narration texts with all strategy variants |
| `assets/audio/` | Pre-generated narration audio and its word timing (`*.timing.json`) |
| `scripts/` | Study session, log check, demos and test scripts |
| `models/`, `data/` | MediaPipe model and study data; not in git |

## Configuration

Default parameters are in `config/default.yaml`; they are starting values and will be tuned in the pilot. Eye closure (PERCLOS) uses a personal threshold by default (`thresholds.ear_mode: personal`): 0.70 × the person's open-eye EAR measured in the first 5 s of the calibration (`ear_ratio`); `ear_mode: fixed` goes back to the fixed `ear_closed: 0.20`. If the score is too low or too high in normal attention, change `perception.sigmoid_shift` and `weights` first, and `policy.threshold` last.

Every algorithm change made before the pilot can be switched back to the old behaviour from the config; the old values are noted next to each key:

| Key | New (default) | Old |
|---|---|---|
| `perception.smoothing`, `ewma_tau_s` | `ewma`, 4 s | `moving_average` (`smoothing_sec` 8) |
| `policy.counter` | `leaky` | `reset` |
| `perception.face_lost_as_disengaged`, `face_lost_min_s` | `true`, 2 s | `false` (faceless seconds = no data) |
| `perception.baseline_stat` | `robust` (median, 1.4826·MAD) | `mean` |
| `scored_aus` | `[]` (AUs logged, not scored) | remove the key = all AUs scored |
| `perception.iris_ratio` | `projection` | `x_only` |
| `perception.fidget_mode` | `rigid_velocity` | `legacy` |
| `perception.gaze_model`, `gaze_k_h`, `gaze_k_v` | `combined`, 70, 60 | `legacy` |
| `perception.eyes_feature` | `perclos_long` | `perclos` (or `perclos_30s`) |
| `policy.threshold_mode` | `fixed` | — (`personal` is the option) |
| `policy.c_mode` | `random` | — (`yoked` with `--yoked-from`) |
| `perception.warmup_frames`, `session.audio_buffer` | 15, 2048 | 0, pygame default 512 |
| `robot.expressions`, `robot.mouth`, `robot.gaze_follow` | `true`, `visemes`, `true` | `false`, `legacy`, `false` |

`scripts/replay.py` compares any of these on recorded sessions. Robot window, colours and TTS voice are in `src/robot/settings.py`.

## Notes for developers

- **Import `src.perception.camera` before `cv2`.** `camera.py` sets `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` before OpenCV loads; otherwise opening the camera on Windows takes ~9 s instead of ~1 s. The variable only takes effect if it is set before the first `import cv2` anywhere in the process, so the main program must import `camera.py` first (see `scripts/test_camera.py`).
- **Windows camera backend:** the camera is opened with Media Foundation (MSMF). With DirectShow the test webcam stays in uncompressed YUY2 at 720p and gives only ~10 fps; MSMF gives 30 fps. On Linux/macOS OpenCV picks the default backend.
- **Calibration measures a straight-look reference.** The first 5 s of the 30 s calibration record the person's own head pose and iris ratio while looking at the screen (the camera is not centred on the screen). "Looking at the screen" and head deviation are measured relative to it.
- **Regenerating robot audio** (`scripts/generate_audio.py`) needs internet and ffmpeg; playback does not. It backs up `assets/audio/` first. `--timing-only` writes only the word timing and keeps the mp3 files. See [src/robot/README.md](src/robot/README.md).
- **Audio start-up:** the perception thread reports "ready" only after `perception.warmup_frames` frames went through the model (the first inferences are slow and made the intro audio stutter), all lip-sync data incl. the intro is decoded before the session, and the mixer buffer is `session.audio_buffer`.
- **Privacy:** webcam frames are processed in memory only; no video, image, audio or landmark coordinates are written to disk. The robot's gaze target (the face centre, two numbers) stays in memory and is not logged.

## Robot UI Update - Setup Notes

- Recommended Python version: 3.11 (stable release).
- Tested MediaPipe version: 0.10.32.
- Place the MediaPipe Face Landmarker model at:
  models/face_landmarker.task

On Linux, use the following locale settings to avoid
MediaPipe initialization issues:

    export LC_ALL=C.UTF-8
    export LANG=C.UTF-8

Mock experiment with dashboard:

    python scripts/run_session.py --participant TEST01 --sequence 2 --mock --dashboard

Fullscreen participant mode:

    python scripts/run_session.py --participant P01 --sequence 1 --fullscreen

F2 toggles the dashboard when dashboard mode is enabled.
Mock experiment data must not be included in real study results.
