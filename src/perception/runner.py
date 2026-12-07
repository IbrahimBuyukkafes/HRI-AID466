"""Perception in a background thread, for the study application (scripts/run_session.py).

The thread opens the camera and the face landmarker, processes frames at
perception.process_fps, builds 1-second windows, runs the calibration when asked
(start_calibration) and afterwards updates the engagement score.

Every finished window is published once, with its own counter (window_id) and time
(window_end_mono, the end of the window on the time.monotonic() clock). The session
app's tick thread waits for it with wait_windows(): one tick per window, so ticks
follow the perception clock. (Before, ticks came from a separate 1 s timer in the
main loop. The logger started when the first camera frame arrived, so window
boundaries and timer ticks fell at nearly the same moment, and with small timing
jitter one tick saw no new window (a repeated row) and the next saw two (one lost).)

Frames and landmarks stay in this thread's memory; only the per-second numbers
leave it (proposal Sec. 6).

mock.MockPerception has the same interface without a camera: the score is set from
the keyboard (run_session --mock).
"""

from __future__ import annotations

import math
import threading
import time

# camera first: it sets an OpenCV env var that must be in place before cv2 loads
from .camera import Camera

from .calibration import Calibrator
from .engagement import EngagementScorer
from .features import FeatureExtractor
from .landmarks import FaceLandmarks
from .window import FrameThrottle, SecondSummary, SecondWindow

NAN = float("nan")
_META = ("t_start_ms", "n_frames", "valid", "face_ratio")
MAX_PENDING = 30


class PerceptionRunner:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._new_window = threading.Condition(self._lock)
        self._thread: threading.Thread | None = None
        self._running = False
        self.ready = False            # camera + model are up
        self.error: str | None = None
        self._cal: Calibrator | None = None
        self._calibrating = False
        self._cal_result: dict | None = None
        self._scorer: EngagementScorer | None = None
        self._window_id = 0
        self._pending: list[dict] = []
        self._proc_sum = 0.0          # processing time of the frames of the current window
        self._proc_n = 0

    # --- control (main thread) ----------------------------------------------------
    def start(self) -> "PerceptionRunner":
        self._running = True
        self._thread = threading.Thread(target=self._run, name="perception", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        with self._lock:
            self._new_window.notify_all()

    def start_calibration(self) -> None:
        with self._lock:
            self._calibrating = True
            self._cal_result = None
            self._scorer = None
            if self._cal is not None:
                self._cal.reset()

    def calibration_progress(self) -> float:
        with self._lock:
            return self._cal.progress() if self._cal is not None and self._calibrating else 0.0

    def calibration_result(self) -> dict | None:
        """None while calibrating; then {ok, n_valid, n_seconds, reference}."""
        with self._lock:
            return self._cal_result

    def reset_smoothing(self) -> None:
        """Start of a block: clear the moving average now, so low scores from the break
        are not carried into the block. The calibration baseline is kept. (Windows that
        ended before the block started are not fed to the policy by the session app.)"""
        with self._lock:
            if self._scorer is not None:
                self._scorer.reset()

    def wait_windows(self, timeout: float) -> list[dict]:
        """Windows finished since the last call (oldest first); waits up to `timeout`
        seconds for one. Empty list on timeout."""
        with self._lock:
            if not self._pending:
                self._new_window.wait(timeout)
            out, self._pending = self._pending, []
            return out

    # --- thread ------------------------------------------------------------------------
    def _run(self) -> None:
        cfg = self.cfg
        try:
            fx = FeatureExtractor.from_config(cfg)
            win = SecondWindow.from_config(cfg)
            throttle = FrameThrottle(cfg["perception"]["process_fps"])
            with self._lock:
                self._cal = Calibrator.from_config(cfg, extractor=fx, window=win)
            with Camera.from_config(cfg) as cam, FaceLandmarks() as fl:
                last_id = 0
                while self._running:
                    frame, frame_id, frame_time = cam.get_latest_frame()
                    if frame is None or frame_id == last_id:
                        time.sleep(0.003)
                        continue
                    last_id = frame_id
                    self.ready = True
                    if not throttle.ready(frame_time):
                        continue
                    t0 = time.perf_counter()
                    f = fx.compute(fl.detect(frame, int(frame_time * 1000)))
                    del frame
                    for s in win.add(f):        # windows finished BEFORE this frame
                        self._on_second(s)
                    self._proc_sum += time.perf_counter() - t0
                    self._proc_n += 1
        except Exception as e:  # reported to the main thread, which shows it and exits
            self.error = f"{type(e).__name__}: {e}"
            self._running = False
            with self._lock:
                self._new_window.notify_all()

    def _on_second(self, s: SecondSummary) -> None:
        proc_ms = 1000 * self._proc_sum / self._proc_n if self._proc_n else NAN
        self._proc_sum, self._proc_n = 0.0, 0
        row = s.to_row()
        with self._lock:
            state = None
            if self._calibrating:
                if self._cal.add(s) is not None:
                    b = self._cal.baseline
                    self._cal_result = {"ok": self._cal.ok, "n_valid": b.n_valid,
                                        "n_seconds": b.n_seconds, "reference": b.reference_text()}
                    self._scorer = EngagementScorer.from_config(self.cfg, b)
                    self._calibrating = False
            elif self._scorer is not None:
                state = dict(self._scorer.update(s))
            if state is None:   # calibrating / not calibrated yet: signals without a score
                state = {"score": NAN, "instant": NAN, "valid": s.valid, "face_ratio": s.face_ratio,
                         "sub": {}, "raw": {k: v for k, v in row.items() if k not in _META}}
            self._window_id += 1
            state.update(window_id=self._window_id, window_end_mono=(s.t_start_ms + 1000) / 1000.0,
                         n_frames=s.n_frames, proc_ms=proc_ms)
            self._pending.append(state)
            del self._pending[:-MAX_PENDING]     # nobody reads before the session starts
            self._new_window.notify_all()
