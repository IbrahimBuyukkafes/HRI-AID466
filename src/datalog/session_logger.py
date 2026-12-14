"""Session logs: one row per second (ticks) and one row per event (proposal Sec. 5.6, 6).

    data/<ID>_ticks.csv   t_unix, t_session, participant_id, sequence, phase, block,
                          condition, topic, segment_idx, strategy, speaking, paused,
                          fresh, window_id, window_t, window_lag_s, n_frames, proc_ms,
                          score, instant, valid, face_ratio, away, <raw signals>, <sub-scores>,
                          low_run_s, disengaged_flag, cooldown_left_s

One tick = one perception window (1 s of camera data), written as soon as the
window arrives: fresh = 1. away = 1 marks a second scored as "away" (camera frames but
no face for perception.face_lost_min_s; E = 0). If no window arrives in time, a stale tick (fresh = 0,
no signals) is written instead. window_id counts the windows; window_t is the end
of the window on the session clock; window_lag_s is how long after that the row
was written; n_frames / proc_ms are the frames processed in the window and the mean
processing time per frame (to see whether perception keeps up).
    data/<ID>_events.csv  t_unix, t_session, participant_id, event, detail

Privacy: tick columns are a fixed list; apart from a few short labels (participant
ID, condition, topic, strategy, phase) every value must be a single number. Arrays,
lists, bytes, images, audio and landmark coordinates are rejected with an error, so
they can never end up in the files. Events carry a short one-line text detail.

Each row is flushed right after it is written, so a crash loses at most the
current row. Existing files are never overwritten: if either file for the ID
exists, the logger refuses to start.

All timestamps come from one clock: t_session = seconds since the logger started
(time.monotonic), t_unix = wall clock. Use logger.t_session() for the policy too.
"""

from __future__ import annotations

import csv
import math
import numbers
import re
import threading
import time
from pathlib import Path

# Per-second perception signals, as in perception.window.SecondSummary.to_row()
# (without t_start_ms/n_frames/valid/face_ratio, which are logged separately).
# Kept here as a plain list so the logger does not import OpenCV/MediaPipe;
# tests/test_session_logger.py checks that it matches the perception module.
RAW_SIGNALS = [
    "gaze_on_screen", "perclos", "yawn", "yawn_sec", "head_dev", "fidget",
    "mean_yaw", "mean_pitch", "mean_gaze_ratio", "mean_ear",
    "au_eyeBlinkLeft", "au_eyeBlinkRight", "au_jawOpen",
    "au_browDownLeft", "au_browDownRight", "au_browInnerUp",
    "perclos_long", "perclos_30s", "gaze_h", "gaze_v", "mean_gaze_vratio",
    # evidence-model signals (src/perception/window.py)
    "iod", "smile", "nod", "nod_energy", "blink_rate", "blink_dur_mean", "gaze_disp",
]
SUB_SCORES = ["gaze", "head", "eyes", "yawn", "fidget", "au"]

TEXT_COLUMNS = {"participant_id", "phase", "condition", "topic", "strategy", "context", "label"}
TEXT_MAX_LEN = 40

EVENTS = {
    "session_start", "questionnaire_end", "questionnaire_start", "settings", "calibration_start", "calibration_done", "calibration_insufficient",
    "block_start", "segment_start", "segment_end", "disengaged", "adaptation_triggered",
    "block_end", "break_start", "break_end", "paused", "resumed", "aborted", "session_end",
    # validation mode (run_session --validation)
    "boredom_rating", "observer_bored", "observer_label",
    # robot expressions (src/robot/controller.py): type, segment, strategy, word index
    "expression_start",
    # run_session --scripted (acted protocol)
    "script_step_start", "script_end",
}
EVENT_COLUMNS = ["t_unix", "t_session", "participant_id", "event", "detail"]
DETAIL_MAX_LEN = 400

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def tick_columns(raw_signals: list[str] | None = None, sub_scores: list[str] | None = None) -> list[str]:
    raw = RAW_SIGNALS if raw_signals is None else raw_signals
    sub = SUB_SCORES if sub_scores is None else sub_scores
    return (["t_unix", "t_session", "participant_id", "sequence", "phase", "block", "condition",
             "topic", "segment_idx", "strategy", "speaking", "paused",
             "fresh", "window_id", "window_t", "window_lag_s", "n_frames", "proc_ms",
             "score", "instant", "valid", "face_ratio", "away"]
            + list(raw) + [f"sub_{s}" for s in sub]
            + ["low_run_s", "disengaged_flag", "cooldown_left_s"]
            # robot context and, with perception.detector hmm, the detector's internals
            + ["context", "instant_rule", "evidence_p", "p_engaged", "p_drifting", "p_disengaged", "forecast_p"]
            # run_session --scripted: the acted-protocol label of this second
            + ["label", "label_transition"])


def log_paths(participant_id: str, data_dir: str | Path) -> tuple[Path, Path]:
    d = Path(data_dir)
    return d / f"{participant_id}_ticks.csv", d / f"{participant_id}_events.csv"


def logs_exist(participant_id: str, data_dir: str | Path) -> bool:
    return any(p.exists() for p in log_paths(participant_id, data_dir))


def _number(col: str, v) -> str:
    """Format one numeric cell; anything that is not a single real number is an error."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if not isinstance(v, numbers.Real):
        raise TypeError(f"column {col!r}: only single numbers may be logged, got {type(v).__name__}")
    f = float(v)
    if math.isnan(f):
        return ""
    if isinstance(v, numbers.Integral):
        return str(int(v))
    if col in ("t_unix", "t_session", "window_t"):
        return f"{f:.3f}"
    return f"{f:.6g}"


def _text(col: str, v, max_len: int) -> str:
    if v is None:
        return ""
    if not isinstance(v, str):
        raise TypeError(f"column {col!r}: expected a short text label, got {type(v).__name__}")
    if len(v) > max_len or "\n" in v or "\r" in v:
        raise ValueError(f"column {col!r}: text must be one line of at most {max_len} characters")
    return v


class SessionLogger:
    def __init__(self, participant_id: str, data_dir: str | Path = "data",
                 raw_signals: list[str] | None = None, sub_scores: list[str] | None = None):
        if not _ID_RE.match(participant_id):
            raise ValueError("participant ID: 1-32 letters, digits, '_' or '-' (e.g. P01)")
        self.participant_id = participant_id
        self.ticks_path, self.events_path = log_paths(participant_id, data_dir)
        existing = [str(p) for p in (self.ticks_path, self.events_path) if p.exists()]
        if existing:
            raise FileExistsError("log already exists, not overwriting: " + ", ".join(existing))
        Path(data_dir).mkdir(parents=True, exist_ok=True)

        self.tick_cols = tick_columns(raw_signals, sub_scores)
        self._tick_set = set(self.tick_cols)
        # "x" = create, fail if the file appeared in the meantime (never overwrite)
        self._tf = open(self.ticks_path, "x", newline="", encoding="utf-8")
        try:
            self._ef = open(self.events_path, "x", newline="", encoding="utf-8")
        except Exception:
            self._tf.close()
            self.ticks_path.unlink()
            raise
        self._tw = csv.writer(self._tf)
        self._ew = csv.writer(self._ef)
        self._tw.writerow(self.tick_cols)
        self._ew.writerow(EVENT_COLUMNS)
        self._tf.flush()
        self._ef.flush()
        self._t0 = time.monotonic()
        self._lock = threading.Lock()   # ticks come from the tick thread, events from the main thread
        self.closed = False

    # --- clock -------------------------------------------------------------------
    def t_session(self) -> float:
        return time.monotonic() - self._t0

    def to_session(self, mono: float) -> float:
        """A time.monotonic() value on the session clock."""
        return mono - self._t0

    # --- rows --------------------------------------------------------------------
    def log_tick(self, **fields) -> float:
        """Write one tick row. t_unix / t_session / participant_id are filled in.
        Returns the t_session written."""
        unknown = set(fields) - self._tick_set
        if unknown:
            raise KeyError(f"unknown tick columns: {sorted(unknown)}")
        with self._lock:
            if self.closed:
                raise ValueError("logger is closed")
            t = self.t_session()
            fields.update(t_unix=time.time(), t_session=t, participant_id=self.participant_id)
            row = [_text(c, fields.get(c), TEXT_MAX_LEN) if c in TEXT_COLUMNS else _number(c, fields.get(c))
                   for c in self.tick_cols]
            self._tw.writerow(row)
            self._tf.flush()
            return t

    def log_event(self, event: str, detail: str = "") -> float:
        """Write one event row. Returns the t_session written."""
        if event not in EVENTS:
            raise ValueError(f"unknown event {event!r}")
        detail = _text("detail", detail, DETAIL_MAX_LEN)
        with self._lock:
            if self.closed:
                raise ValueError("logger is closed")
            t = self.t_session()
            self._ew.writerow([f"{time.time():.3f}", f"{t:.3f}", self.participant_id, event, detail])
            self._ef.flush()
            return t

    def close(self) -> None:
        with self._lock:
            if not self.closed:
                self._tf.close()
                self._ef.close()
                self.closed = True

    def __enter__(self) -> "SessionLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def detail(**kv) -> str:
    """'k1=v1;k2=v2' for event details (floats rounded)."""
    parts = []
    for k, v in kv.items():
        if isinstance(v, float):
            v = "nan" if math.isnan(v) else f"{v:.3g}"
        parts.append(f"{k}={v}")
    return ";".join(parts)


def parse_detail(s: str) -> dict[str, str]:
    out = {}
    for part in (s or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out
