"""Keyboard-driven stand-in for PerceptionRunner (scripts/run_session.py --mock).

No camera, no MediaPipe. Like the real runner it publishes one window per second
(window_id, window_end_mono) through wait_windows(). The calibration only waits
`calibration_s` seconds; afterwards each window's score is `low_score` if the
down arrow was held when the window ended (set_low(True)), else `high_score`.
Holding the left arrow (set_away(True)) gives an "away" window instead: score 0,
away = 1, valid = 0 (as the real scorer does with perception.face_lost_as_disengaged).
Raw signals and sub-scores are left out (logged as empty).
"""

from __future__ import annotations

import threading
import time

NAN = float("nan")


class MockPerception:
    def __init__(self, calibration_s: float, low_score: float, high_score: float, window_s: float = 1.0):
        self.calibration_s = float(calibration_s)
        self.low_score = float(low_score)
        self.high_score = float(high_score)
        self.window_s = float(window_s)
        self.ready = False
        self.error: str | None = None
        self._low = False
        self._away = False
        self._cal_start: float | None = None
        self._t0 = 0.0
        self._last_id = 0
        self._stop = threading.Event()

    @classmethod
    def from_config(cls, cfg: dict) -> "MockPerception":
        m = cfg["session"]["mock"]
        return cls(m["calibration_s"], m["low_score"], m["high_score"])

    def set_context(self, context: str) -> None:
        """No evidence model in mock mode: the context is only logged by the session app."""

    def face_position(self):
        """No camera: the robot looks straight ahead."""
        return None

    def start(self) -> "MockPerception":
        self._t0 = time.monotonic()
        self.ready = True
        return self

    def stop(self) -> None:
        self._stop.set()

    def set_low(self, low: bool) -> None:
        self._low = bool(low)

    def set_away(self, away: bool) -> None:
        self._away = bool(away)

    def start_calibration(self) -> None:
        self._cal_start = time.monotonic()

    def _cal_elapsed(self) -> float:
        return 0.0 if self._cal_start is None else time.monotonic() - self._cal_start

    def calibration_progress(self) -> float:
        return min(1.0, self._cal_elapsed() / self.calibration_s) if self.calibration_s > 0 else 1.0

    def calibration_result(self) -> dict | None:
        if self._cal_start is None or self._cal_elapsed() < self.calibration_s:
            return None
        n = int(round(self.calibration_s))
        return {"ok": True, "n_valid": n, "n_seconds": n, "reference": "mock"}

    def reset_smoothing(self) -> None:
        pass   # the mock score is not smoothed

    def wait_windows(self, timeout: float) -> list[dict]:
        deadline = time.monotonic() + timeout
        while True:
            now = time.monotonic()
            cur = int((now - self._t0) / self.window_s)   # windows finished so far
            if cur > self._last_id or now >= deadline or self._stop.is_set():
                break
            nxt = self._t0 + (self._last_id + 1) * self.window_s
            self._stop.wait(max(0.0, min(nxt, deadline) - now) + 0.001)
        out = []
        calibrated = self.calibration_result() is not None
        for wid in range(self._last_id + 1, cur + 1):
            away = self._away and calibrated
            score = (0.0 if away else self.low_score if self._low else self.high_score) if calibrated else NAN
            out.append({"score": score, "instant": score, "valid": not away, "away": int(away),
                        "face_ratio": 0.0 if away else 1.0,
                        "sub": {}, "raw": {}, "window_id": wid,
                        "window_end_mono": self._t0 + wid * self.window_s, "n_frames": 15, "proc_ms": NAN})
        self._last_id = max(self._last_id, cur)
        return out
