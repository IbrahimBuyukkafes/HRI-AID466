"""1-second windows: summarize the ~15 processed frames of each second into one row.

Fields per second (proposal Sec. 5.2):
  gaze_on_screen  fraction of face frames where the person looks at the screen
  perclos         fraction of face frames with EAR below the eye-closed threshold: fixed
                  thresholds.ear_closed until calibration sets a personal one
                  (set_ear_threshold, thresholds.ear_mode = personal)
  yawn            1 if MAR has stayed above thresholds.mar_yawn for >= yawn_min_sec, else 0
  yawn_sec        how long MAR has been above the threshold (continuous counter, seconds)
  head_dev        mean of sqrt((yaw-yaw0)^2 + (pitch-pitch0)^2) in degrees, relative to the
                  calibrated straight-ahead pose (FeatureExtractor reference)
  fidget          mean fidget value
  au_<name>       mean of each selected blendshape
  face_ratio      fraction of frames in which a face was found
  mean_yaw/pitch/gaze_ratio/ear  raw means, used by calibration to find the reference

Fractions and means are over frames with a face; face_ratio is over all frames.
If face_ratio < min_face_ratio the second is invalid: every signal is NaN.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .features import AU_BLENDSHAPES, FrameFeatures

NAN = float("nan")


@dataclass
class SecondSummary:
    t_start_ms: int          # window start (same clock as the frame timestamps)
    n_frames: int
    face_ratio: float
    valid: bool
    gaze_on_screen: float = NAN
    perclos: float = NAN
    yawn: float = NAN        # 0/1 (NaN if invalid)
    yawn_sec: float = NAN
    head_dev: float = NAN
    fidget: float = NAN
    au: dict[str, float] = field(default_factory=lambda: {n: NAN for n in AU_BLENDSHAPES})
    mean_yaw: float = NAN
    mean_pitch: float = NAN
    mean_gaze_ratio: float = NAN
    mean_ear: float = NAN

    def to_row(self) -> dict[str, float]:
        """Flat dict, e.g. for a CSV row: au values become au_<name> columns."""
        row = {
            "t_start_ms": self.t_start_ms, "n_frames": self.n_frames,
            "face_ratio": self.face_ratio, "valid": int(self.valid),
            "gaze_on_screen": self.gaze_on_screen, "perclos": self.perclos,
            "yawn": self.yawn, "yawn_sec": self.yawn_sec,
            "head_dev": self.head_dev, "fidget": self.fidget,
            "mean_yaw": self.mean_yaw, "mean_pitch": self.mean_pitch,
            "mean_gaze_ratio": self.mean_gaze_ratio, "mean_ear": self.mean_ear,
        }
        row.update({f"au_{k}": v for k, v in self.au.items()})
        return row


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else NAN


class SecondWindow:
    """Collects FrameFeatures and emits one SecondSummary per elapsed second.

    Call add() for every processed frame (with or without a face). It returns a
    list of the windows completed by this frame: usually empty, one entry once per
    second, or several if no frames arrived for more than a second (those gap
    seconds come out with n_frames = 0 and are invalid).
    """

    def __init__(self, thresholds: dict | None = None, window_ms: int = 1000):
        t = thresholds or {}
        self.ear_closed_fixed = t.get("ear_closed", 0.20)
        self.ear_closed = self.ear_closed_fixed
        self.mar_yawn = t.get("mar_yawn", 0.60)
        self.yawn_min_sec = t.get("yawn_min_sec", 1.0)
        self.min_face_ratio = t.get("min_face_ratio", 0.5)
        self.window_ms = window_ms

        self._start: int | None = None
        self._frames: list[FrameFeatures] = []
        # continuous "MAR above threshold" counter; survives window boundaries
        self._yawn_since_ms: int | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> "SecondWindow":
        return cls(cfg.get("thresholds"))

    def set_ear_threshold(self, value: float | None) -> None:
        """Personal eye-closed threshold from calibration; None = back to the fixed one."""
        self.ear_closed = self.ear_closed_fixed if value is None else float(value)

    def add(self, f: FrameFeatures) -> list[SecondSummary]:
        out: list[SecondSummary] = []
        if self._start is None:
            self._start = f.timestamp_ms
        while f.timestamp_ms >= self._start + self.window_ms:
            out.append(self._summarize())
            self._frames = []
            self._start += self.window_ms
        self._frames.append(f)
        self._update_yawn_counter(f)
        return out

    def flush(self) -> SecondSummary | None:
        """Summarize the current (partial) window, e.g. at the end of a block."""
        if self._start is None or not self._frames:
            return None
        s = self._summarize()
        self._frames = []
        self._start += self.window_ms
        return s

    def _update_yawn_counter(self, f: FrameFeatures) -> None:
        if f.face_found and f.mar is not None and f.mar > self.mar_yawn:
            if self._yawn_since_ms is None:
                self._yawn_since_ms = f.timestamp_ms
        else:
            self._yawn_since_ms = None

    def _yawn_seconds(self, now_ms: int) -> float:
        if self._yawn_since_ms is None:
            return 0.0
        return (now_ms - self._yawn_since_ms) / 1000.0

    def _summarize(self) -> SecondSummary:
        frames = self._frames
        n = len(frames)
        faces = [f for f in frames if f.face_found]
        face_ratio = len(faces) / n if n else 0.0

        if face_ratio < self.min_face_ratio:
            return SecondSummary(self._start, n, face_ratio, valid=False)

        looking = [f.looking for f in faces if f.looking is not None]
        posed = [f for f in faces if f.yaw is not None]
        # duration of the MAR-above-threshold run at the end of this window
        yawn_sec = self._yawn_seconds(frames[-1].timestamp_ms)

        return SecondSummary(
            t_start_ms=self._start,
            n_frames=n,
            face_ratio=face_ratio,
            valid=True,
            gaze_on_screen=_mean([float(x) for x in looking]),
            perclos=_mean([float(f.ear < self.ear_closed) for f in faces]),
            yawn=float(yawn_sec >= self.yawn_min_sec),
            yawn_sec=yawn_sec,
            head_dev=_mean([f.head_dev for f in posed]),
            fidget=_mean([f.fidget for f in faces if f.fidget is not None]),
            au={name: _mean([f.au[name] for f in faces if name in f.au]) for name in AU_BLENDSHAPES},
            mean_yaw=_mean([f.yaw for f in posed]),
            mean_pitch=_mean([f.pitch for f in posed]),
            mean_gaze_ratio=_mean([f.gaze_ratio for f in faces if f.gaze_ratio is not None]),
            mean_ear=_mean([f.ear for f in faces if f.ear is not None]),
        )


class FrameThrottle:
    """Lets through at most `fps` frames per second (perception.process_fps)."""

    def __init__(self, fps: float):
        self.interval = 1.0 / fps
        self._next = 0.0

    def ready(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        # a quarter-interval tolerance absorbs camera timing jitter (e.g. 30 -> 15 fps
        # takes every 2nd frame even if a frame arrives a few ms early)
        if now + 0.25 * self.interval < self._next:
            return False
        self._next = max(self._next + self.interval, now)
        return True
