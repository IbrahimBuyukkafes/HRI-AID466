"""Personal EAR threshold (calibration) and the mock perception windows."""

import math
import time

import pytest

from src.perception.calibration import Calibrator
from src.perception.mock import MockPerception
from src.perception.window import SecondSummary, SecondWindow


def second(i, ear, yaw=-10.0, pitch=3.0, ratio=0.5):
    s = SecondSummary(t_start_ms=i * 1000, n_frames=15, face_ratio=1.0, valid=True,
                      gaze_on_screen=1.0, perclos=0.0, yawn=0.0, yawn_sec=0.0, head_dev=1.0, fidget=0.01,
                      mean_yaw=yaw, mean_pitch=pitch, mean_gaze_ratio=ratio, mean_ear=ear)
    s.au = {k: 0.1 for k in s.au}
    return s


def calibrate(mode, ears):
    win = SecondWindow({"ear_closed": 0.20})
    cal = Calibrator(duration_sec=len(ears), reference_sec=5, window=win, ear_mode=mode, ear_ratio=0.70)
    for i, e in enumerate(ears):
        cal.add(second(i, e))
    return cal, win


def test_personal_ear_threshold_from_reference_phase():
    # looking down at the screen: open eyes have EAR ~0.22, below the fixed 0.20 + margin
    cal, win = calibrate("personal", [0.22, 0.23, 0.05, 0.22, 0.21] + [0.22] * 10)
    assert cal.done
    assert cal.ear_ref == pytest.approx(0.22)                 # median: the blink does not matter
    assert win.ear_closed == pytest.approx(0.70 * 0.22)
    assert cal.baseline.ear_closed == pytest.approx(0.154)
    assert "EAR" in cal.baseline.reference_text()
    cal.reset()
    assert win.ear_closed == 0.20                             # back to the fixed one


def test_fixed_ear_mode_keeps_config_threshold():
    cal, win = calibrate("fixed", [0.22] * 15)
    assert win.ear_closed == 0.20
    assert cal.ear_ref == pytest.approx(0.22)


def test_personal_mode_without_face_falls_back():
    cal, win = calibrate("personal", [float("nan")] * 15)
    assert win.ear_closed == 0.20


def test_perclos_uses_threshold():
    from src.perception.features import FrameFeatures
    win = SecondWindow({"ear_closed": 0.20})
    win.set_ear_threshold(0.15)
    out = []
    for i in range(16):
        out += win.add(FrameFeatures(timestamp_ms=i * 70, face_found=True, ear=0.18, mar=0.1,
                                     yaw=0.0, pitch=0.0, head_dev=0.0, gaze_ratio=0.5, looking=True))
    assert out and out[0].perclos == 0.0                      # 0.18 is open with a 0.15 threshold
    assert out[0].mean_ear == pytest.approx(0.18)


def test_mock_publishes_one_window_per_second():
    m = MockPerception(calibration_s=0.0, low_score=0.2, high_score=0.8, window_s=0.2).start()
    m.start_calibration()
    got = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.05:
        m.set_low(len(got) >= 2)
        got += m.wait_windows(0.5)
    ids = [w["window_id"] for w in got]
    assert ids == list(range(1, len(ids) + 1)) and 4 <= len(ids) <= 6
    assert got[0]["score"] == 0.8 and got[-1]["score"] == 0.2
    m.stop()


def test_block_start_reset_clears_smoothing_but_keeps_calibration():
    from src.perception.engagement import EngagementScorer
    cal, _ = calibrate("personal", [0.22] * 15)
    baseline = cal.baseline
    sc = EngagementScorer(baseline, smoothing_sec=8)
    for i in range(5):                                   # "break": looking away -> low E
        s = second(20 + i, 0.22)
        s.gaze_on_screen = 0.0
        sc.update(s)
    low = sc.get_state()["score"]
    sc.reset()                                           # block start
    st = sc.update(second(30, 0.22))                     # attentive second
    assert sc.baseline is baseline
    assert st["score"] == pytest.approx(st["instant"])   # nothing carried over from the break
    assert st["score"] > low
