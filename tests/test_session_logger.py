"""SessionLogger: numbers only, never overwrites, flushes every row."""

import csv

import numpy as np
import pytest

from src.datalog.session_logger import RAW_SIGNALS, SessionLogger, parse_detail, detail


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_rows_are_written_and_flushed(tmp_path):
    lg = SessionLogger("P99", tmp_path)
    lg.log_event("session_start", detail(sequence=1, mode="static"))
    lg.log_tick(sequence=1, phase="block", block=1, condition="B", topic="bees", segment_idx=2,
                strategy="question", speaking=True, paused=0, score=0.35, face_ratio=np.float64(0.9),
                low_run_s=3.0, disengaged_flag=0, cooldown_left_s=0.0, gaze_on_screen=float("nan"))
    # read while still open: flushed
    ticks, events = read(lg.ticks_path), read(lg.events_path)
    assert ticks[0]["score"] == "0.35" and ticks[0]["speaking"] == "1" and ticks[0]["gaze_on_screen"] == ""
    assert ticks[0]["participant_id"] == "P99" and float(ticks[0]["t_unix"]) > 0
    assert events[0]["event"] == "session_start"
    assert parse_detail(events[0]["detail"]) == {"sequence": "1", "mode": "static"}
    lg.close()


def test_never_overwrites(tmp_path):
    SessionLogger("P01", tmp_path).close()
    with pytest.raises(FileExistsError):
        SessionLogger("P01", tmp_path)
    (tmp_path / "P02_events.csv").write_text("x")       # either file is enough to refuse
    with pytest.raises(FileExistsError):
        SessionLogger("P02", tmp_path)
    assert not (tmp_path / "P02_ticks.csv").exists()


@pytest.mark.parametrize("value", [
    np.zeros((478, 2)),                  # landmarks
    np.zeros((720, 1280, 3), np.uint8),  # image
    [0.1, 0.2],                          # list
    b"\x00\x01",                         # audio bytes
    "0.5",                               # text in a number column
])
def test_only_numbers_in_number_columns(tmp_path, value):
    with SessionLogger("P03", tmp_path) as lg:
        with pytest.raises(TypeError):
            lg.log_tick(score=value)


def test_unknown_columns_and_events_rejected(tmp_path):
    with SessionLogger("P04", tmp_path) as lg:
        with pytest.raises(KeyError):
            lg.log_tick(landmarks=1.0)
        with pytest.raises(ValueError):
            lg.log_event("video_frame")
        with pytest.raises(ValueError):
            lg.log_event("segment_start", "x" * 1000)
        with pytest.raises(TypeError):
            lg.log_tick(strategy=np.zeros(3))


def test_bad_participant_id(tmp_path):
    for bad in ["", "../P01", "P 01", "a" * 40]:
        with pytest.raises(ValueError):
            SessionLogger(bad, tmp_path)


def test_raw_signals_match_perception():
    from src.perception.window import SecondSummary
    row = SecondSummary(0, 0, 0.0, False).to_row()
    keys = [k for k in row if k not in ("t_start_ms", "n_frames", "valid", "face_ratio", "away", "face_lost_s")]
    assert sorted(keys) == sorted(RAW_SIGNALS)
