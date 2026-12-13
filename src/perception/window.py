"""1-second windows: summarize the ~15 processed frames of each second into one row.

Fields per second (proposal Sec. 5.2):
  gaze_on_screen  fraction of face frames where the person looks at the screen
  perclos         fraction of face frames with EAR below the eye-closed threshold: fixed
                  thresholds.ear_closed until calibration sets a personal one
                  (set_ear_threshold, thresholds.ear_mode = personal). In a 1-s window a
                  single blink already gives 0.1-0.2, so this mostly counts blinks.
  perclos_long    fraction of face frames in this second that belong to an eye closure
                  that has lasted at least perception.perclos_min_closure_s (0.5 s) by
                  that frame (causal: the first 0.5 s of a long closure are not counted).
                  Normal blinks (0.1-0.3 s) do not count.
  perclos_30s     classic PERCLOS: fraction of face frames with closed eyes over the last
                  perception.perclos_window_s (30) seconds (rolling).
                  Which of the three is scored: perception.eyes_feature.
  gaze_h, gaze_v  mean combined horizontal / vertical gaze angle (deg), see features.py
  mean_gaze_vratio  raw mean vertical iris ratio (calibration reference)
  yawn            1 if MAR has stayed above thresholds.mar_yawn for >= yawn_min_sec, else 0
  yawn_sec        how long MAR has been above the threshold (continuous counter, seconds)
  head_dev        mean of sqrt((yaw-yaw0)^2 + (pitch-pitch0)^2) in degrees, relative to the
                  calibrated straight-ahead pose (FeatureExtractor reference)
  fidget          mean fidget value
  au_<name>       mean of each selected blendshape
  face_ratio      fraction of frames in which a face was found
  away            1 if the camera delivers frames but no face has been seen for at least
                  perception.face_lost_min_s (the person turned away / looks at a phone /
                  left), else 0. Shorter losses stay plain invalid seconds (NaN). A
                  second without any frame (camera problem) is never "away".
  face_lost_s     seconds since the last frame with a face, at the end of the window
  mean_yaw/pitch/gaze_ratio/ear  raw means, used by calibration to find the reference
  -- extra signals for the evidence model / HMM detector (perception.detector: hmm);
     the rule-based score does not use them, they are always logged --
  iod             mean interocular distance / image width: grows when the person leans in
  smile           mean of the mouthSmileLeft/Right blendshapes
  nod             1 if the head pitch made >= 2 swings of >= perception.nod_min_deg within
                  the last perception.nod_window_s seconds (detrended, pitch moving more
                  than yaw: a nod, not a head shake), else 0
  nod_energy      SD of the detrended pitch over that window (deg)
  blink_rate      blinks per minute over the last perception.blink_window_s (30) s; a
                  blink = an eye closure (personal threshold) of 50-400 ms
  blink_dur_mean  mean blink duration (s) over the same window (NaN without blinks)
  gaze_disp       SD of the combined horizontal gaze angle gaze_h over the last
                  perception.gaze_disp_window_s (5) s: wandering eyes

Fractions and means are over frames with a face; face_ratio is over all frames.
If face_ratio < min_face_ratio the second is invalid: every signal is NaN. What an
"away" second means for the score is decided by the scorer (engagement.py).
"""

from __future__ import annotations

import time
from collections import deque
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
    away: bool = False
    face_lost_s: float = 0.0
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
    perclos_long: float = NAN
    perclos_30s: float = NAN
    gaze_h: float = NAN
    gaze_v: float = NAN
    mean_gaze_vratio: float = NAN
    iod: float = NAN
    smile: float = NAN
    nod: float = NAN
    nod_energy: float = NAN
    blink_rate: float = NAN
    blink_dur_mean: float = NAN
    gaze_disp: float = NAN
    # per-frame sums of (yaw, horizontal ratio) for the personal k_h estimate in the
    # calibration: (n, sum_y, sum_r, sum_yy, sum_rr, sum_yr). Not logged.
    gaze_stats: tuple = (0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def to_row(self) -> dict[str, float]:
        """Flat dict, e.g. for a CSV row: au values become au_<name> columns."""
        row = {
            "t_start_ms": self.t_start_ms, "n_frames": self.n_frames,
            "face_ratio": self.face_ratio, "valid": int(self.valid), "away": int(self.away),
            "gaze_on_screen": self.gaze_on_screen, "perclos": self.perclos,
            "yawn": self.yawn, "yawn_sec": self.yawn_sec,
            "head_dev": self.head_dev, "fidget": self.fidget,
            "mean_yaw": self.mean_yaw, "mean_pitch": self.mean_pitch,
            "mean_gaze_ratio": self.mean_gaze_ratio, "mean_ear": self.mean_ear,
            "perclos_long": self.perclos_long, "perclos_30s": self.perclos_30s,
            "gaze_h": self.gaze_h, "gaze_v": self.gaze_v, "mean_gaze_vratio": self.mean_gaze_vratio,
            "iod": self.iod, "smile": self.smile, "nod": self.nod, "nod_energy": self.nod_energy,
            "blink_rate": self.blink_rate, "blink_dur_mean": self.blink_dur_mean, "gaze_disp": self.gaze_disp,
        }
        row.update({f"au_{k}": v for k, v in self.au.items()})
        return row


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else NAN


def nod_signal(samples: list[tuple[int, float, float]], min_deg: float = 2.0,
               min_samples: int = 10) -> tuple[float, float]:
    """(nod 0/1, nod_energy) from (ts_ms, pitch, yaw) samples of the last few seconds.

    The pitch is detrended with a straight line (slow posture drift is not a nod) and
    lightly smoothed (3 samples). A swing = the change between two successive local
    extrema; >= 2 swings of at least min_deg = a nod (down-up or up-down-up), provided
    the pitch moves more than the yaw (otherwise it is a head shake or a turn)."""
    if len(samples) < min_samples:
        return NAN, NAN
    t = np.array([s[0] for s in samples], dtype=float) / 1000.0
    p = np.array([s[1] for s in samples], dtype=float)
    y = np.array([s[2] for s in samples], dtype=float)
    if np.ptp(t) <= 0:
        return NAN, NAN

    def detrend(v):
        a, b = np.polyfit(t - t[0], v, 1)
        return v - (a * (t - t[0]) + b)

    rp, ry = detrend(p), detrend(y)
    energy = float(np.std(rp))
    sm = np.convolve(rp, np.ones(3) / 3.0, mode="valid") if rp.size >= 3 else rp
    ext = [sm[0]]
    for i in range(1, len(sm) - 1):
        if (sm[i] - sm[i - 1]) * (sm[i + 1] - sm[i]) < 0:
            ext.append(sm[i])
    ext.append(sm[-1])
    swings = sum(abs(b - a) >= min_deg for a, b in zip(ext, ext[1:]))
    nod = float(swings >= 2 and energy > float(np.std(ry)))
    return nod, energy


class SecondWindow:
    """Collects FrameFeatures and emits one SecondSummary per elapsed second.

    Call add() for every processed frame (with or without a face). It returns a
    list of the windows completed by this frame: usually empty, one entry once per
    second, or several if no frames arrived for more than a second (those gap
    seconds come out with n_frames = 0 and are invalid).
    """

    def __init__(self, thresholds: dict | None = None, window_ms: int = 1000,
                 face_lost_min_s: float = 2.0, perclos_min_closure_s: float = 0.5,
                 perclos_window_s: float = 30.0, nod_window_s: float = 2.0, nod_min_deg: float = 2.0,
                 blink_window_s: float = 30.0, gaze_disp_window_s: float = 5.0):
        t = thresholds or {}
        self.nod_window_ms = 1000.0 * float(nod_window_s)
        self.nod_min_deg = float(nod_min_deg)
        self.blink_window_ms = 1000.0 * float(blink_window_s)
        self.gaze_disp_window_ms = 1000.0 * float(gaze_disp_window_s)
        self._pose_hist: deque[tuple[int, float, float]] = deque()   # (ts, pitch, yaw)
        self._gaze_hist: deque[tuple[int, float]] = deque()          # (ts, gaze_h)
        self._blinks: deque[tuple[int, float]] = deque()             # (end ts, duration s)
        self._first_ms: int | None = None
        self.face_lost_min_s = float(face_lost_min_s)
        self.min_closure_ms = 1000.0 * float(perclos_min_closure_s)
        self.perclos_window_ms = 1000.0 * float(perclos_window_s)
        self._closed_since_ms: int | None = None          # start of the current eye closure
        self._long_flags: list[bool] = []                  # per face frame of this window
        self._closed_hist: deque[tuple[int, bool]] = deque()   # (ts, closed) for perclos_30s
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
        # time of the last frame with a face (or of the first frame, before any face)
        self._last_face_ms: int | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> "SecondWindow":
        p = cfg.get("perception") or {}
        return cls(cfg.get("thresholds"), face_lost_min_s=p.get("face_lost_min_s", 2.0),
                   perclos_min_closure_s=p.get("perclos_min_closure_s", 0.5),
                   perclos_window_s=p.get("perclos_window_s", 30.0),
                   nod_window_s=p.get("nod_window_s", 2.0), nod_min_deg=p.get("nod_min_deg", 2.0),
                   blink_window_s=p.get("blink_window_s", 30.0),
                   gaze_disp_window_s=p.get("gaze_disp_window_s", 5.0))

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
            self._long_flags = []
            self._start += self.window_ms
        self._frames.append(f)
        self._update_yawn_counter(f)
        self._update_closure(f)
        self._update_histories(f)
        if f.face_found or self._last_face_ms is None:
            self._last_face_ms = f.timestamp_ms
        return out

    def flush(self) -> SecondSummary | None:
        """Summarize the current (partial) window, e.g. at the end of a block."""
        if self._start is None or not self._frames:
            return None
        s = self._summarize()
        self._frames = []
        self._long_flags = []
        self._start += self.window_ms
        return s

    def _update_closure(self, f: FrameFeatures) -> None:
        """Long-closure flag of this frame and the rolling closed/open history."""
        if not f.face_found or f.ear is None:
            self._closed_since_ms = None
            return
        closed = f.ear < self.ear_closed
        if closed and self._closed_since_ms is None:
            self._closed_since_ms = f.timestamp_ms
        elif not closed:
            if self._closed_since_ms is not None:
                dur = (f.timestamp_ms - self._closed_since_ms) / 1000.0
                if 0.05 <= dur <= 0.4:
                    self._blinks.append((f.timestamp_ms, dur))
            self._closed_since_ms = None
        self._long_flags.append(closed and f.timestamp_ms - self._closed_since_ms >= self.min_closure_ms)
        self._closed_hist.append((f.timestamp_ms, closed))
        while self._closed_hist and self._closed_hist[0][0] <= f.timestamp_ms - self.perclos_window_ms:
            self._closed_hist.popleft()

    def _update_histories(self, f: FrameFeatures) -> None:
        ts = f.timestamp_ms
        if self._first_ms is None:
            self._first_ms = ts
        if f.face_found and f.pitch is not None and f.yaw is not None:
            self._pose_hist.append((ts, f.pitch, f.yaw))
        if f.face_found and f.gaze_h is not None:
            self._gaze_hist.append((ts, f.gaze_h))
        while self._pose_hist and self._pose_hist[0][0] <= ts - self.nod_window_ms:
            self._pose_hist.popleft()
        while self._gaze_hist and self._gaze_hist[0][0] <= ts - self.gaze_disp_window_ms:
            self._gaze_hist.popleft()
        while self._blinks and self._blinks[0][0] <= ts - self.blink_window_ms:
            self._blinks.popleft()

    def _blink_stats(self, now_ms: int) -> tuple[float, float]:
        span_s = min(self.blink_window_ms, max(now_ms - (self._first_ms or now_ms), 0)) / 1000.0
        if span_s < 5.0:            # too short to give a rate
            return NAN, NAN
        rate = len(self._blinks) * 60.0 / span_s
        dur = float(np.mean([d for _, d in self._blinks])) if self._blinks else NAN
        return rate, dur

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
            # no frame at all: camera problem, never "away"
            if n == 0 or self._last_face_ms is None:
                return SecondSummary(self._start, n, face_ratio, valid=False)
            lost = max(0.0, (frames[-1].timestamp_ms - self._last_face_ms) / 1000.0)
            return SecondSummary(self._start, n, face_ratio, valid=False,
                                 away=lost >= self.face_lost_min_s - 1e-9, face_lost_s=lost)

        looking = [f.looking for f in faces if f.looking is not None]
        posed = [f for f in faces if f.yaw is not None]
        ys = np.array([f.yaw for f in posed if f.gaze_ratio is not None], dtype=float)
        rs = np.array([f.gaze_ratio for f in posed if f.gaze_ratio is not None], dtype=float)
        stats = (int(ys.size), float(ys.sum()), float(rs.sum()), float((ys * ys).sum()),
                 float((rs * rs).sum()), float((ys * rs).sum()))
        hist = [c for _, c in self._closed_hist]
        # duration of the MAR-above-threshold run at the end of this window
        yawn_sec = self._yawn_seconds(frames[-1].timestamp_ms)
        nod, nod_energy = nod_signal(list(self._pose_hist), self.nod_min_deg)
        blink_rate, blink_dur = self._blink_stats(frames[-1].timestamp_ms)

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
            perclos_long=_mean([float(x) for x in self._long_flags]),
            perclos_30s=_mean([float(x) for x in hist]),
            gaze_h=_mean([f.gaze_h for f in posed if f.gaze_h is not None]),
            gaze_v=_mean([f.gaze_v for f in posed if f.gaze_v is not None]),
            mean_gaze_vratio=_mean([f.gaze_vratio for f in faces if f.gaze_vratio is not None]),
            gaze_stats=stats,
            iod=_mean([f.iod for f in faces if f.iod is not None]),
            smile=_mean([f.smile for f in faces if f.smile is not None]),
            nod=nod, nod_energy=nod_energy,
            blink_rate=blink_rate, blink_dur_mean=blink_dur,
            gaze_disp=float(np.std([g for _, g in self._gaze_hist])) if len(self._gaze_hist) >= 5 else NAN,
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
