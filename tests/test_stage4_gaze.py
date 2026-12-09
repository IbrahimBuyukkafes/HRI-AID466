"""Stage 4: combined horizontal/vertical gaze, personal k_h, long-closure and rolling PERCLOS."""

import math

import numpy as np
import pytest

from src.perception.calibration import Calibrator, estimate_k_h
from src.perception.engagement import EngagementScorer, subscores
from src.perception.features import (
    LEFT_EYE_LIDS, LEFT_IRIS_CENTER, RIGHT_EYE_LIDS, RIGHT_IRIS_CENTER, FeatureExtractor, FrameFeatures,
    PoseReference, combined_gaze, looking_at_screen, vertical_ratio,
)
from src.perception.window import SecondSummary, SecondWindow

REF = PoseReference(yaw=-10.0, pitch=3.0, gaze_ratio=0.55, gaze_vratio=0.45)


# --- combined gaze -----------------------------------------------------------------------
def test_head_turn_with_compensating_eyes_counts_as_looking():
    yaw, ratio = REF.yaw + 15.0, REF.gaze_ratio - 15.0 / 70.0      # eyes turned back to the screen
    gh, gv = combined_gaze(yaw, REF.pitch, ratio, REF.gaze_vratio, REF, 70.0, 60.0)
    assert abs(gh) < 1e-9 and abs(gv) < 1e-9
    # the old rule rejects it: the iris ratio is 0.21 away from the reference
    assert not looking_at_screen(yaw, REF.pitch, ratio, 20, 15, 0.15, REF.yaw, REF.pitch, REF.gaze_ratio)


def test_head_and_eyes_same_way_is_not_looking():
    yaw, ratio = REF.yaw + 18.0, REF.gaze_ratio + 0.14
    gh, _ = combined_gaze(yaw, REF.pitch, ratio, REF.gaze_vratio, REF, 70.0, 60.0)
    assert gh == pytest.approx(18.0 + 9.8)
    assert abs(gh) > 20                                              # combined: not looking
    assert looking_at_screen(yaw, REF.pitch, ratio, 20, 15, 0.15, REF.yaw, REF.pitch, REF.gaze_ratio)  # old: looking


def test_looking_down_at_a_phone_is_caught_by_gaze_v():
    # head barely moves (pitch +8), eyes look down (vratio +0.20)
    _, gv = combined_gaze(REF.yaw, REF.pitch + 8.0, REF.gaze_ratio, REF.gaze_vratio + 0.20, REF, 70.0, 60.0)
    assert gv == pytest.approx(20.0) and abs(gv) > 15
    assert looking_at_screen(REF.yaw, REF.pitch + 8.0, REF.gaze_ratio, 20, 15, 0.15,
                             REF.yaw, REF.pitch, REF.gaze_ratio)            # old rule misses it


def test_vertical_ratio_by_projection():
    px = np.zeros((478, 2))
    for (up, lo), iris in ((RIGHT_EYE_LIDS, RIGHT_IRIS_CENTER), (LEFT_EYE_LIDS, LEFT_IRIS_CENTER)):
        px[up], px[lo] = [100.0, 200.0], [100.0, 220.0]
        px[iris] = [103.0, 214.0]                                         # 70 % of the way down
    assert vertical_ratio(px) == pytest.approx(0.7)


def test_extractor_gaze_model_config():
    fx = FeatureExtractor({"gaze_h_max_deg": 20, "gaze_v_max_deg": 15},
                          {"gaze_model": "combined", "gaze_k_h": 70, "gaze_k_v": 60})
    assert fx.gaze_model == "combined" and fx.k_h_used == 70
    fx.set_reference(PoseReference(k_h=95.0))
    assert fx.k_h_used == 95.0
    assert FeatureExtractor().gaze_model == "legacy"
    with pytest.raises(ValueError):
        FeatureExtractor(perception={"gaze_model": "eyes_only"})


# --- personal k_h ----------------------------------------------------------------------------
def _stats(yaw, ratio):
    yaw, ratio = np.asarray(yaw, float), np.asarray(ratio, float)
    return (yaw.size, yaw.sum(), ratio.sum(), (yaw * yaw).sum(), (ratio * ratio).sum(), (yaw * ratio).sum())


def test_estimate_k_h_from_compensation():
    rng = np.random.default_rng(0)
    yaw = -10 + rng.normal(0, 3, 75)                                     # head moves a little
    ratio = 0.55 - (yaw + 10) / 80.0 + rng.normal(0, 0.003, 75)          # eyes compensate, k = 80
    k = estimate_k_h(_stats(yaw, ratio))
    assert k == pytest.approx(80, rel=0.1)


def test_estimate_k_h_rejects_weak_data():
    rng = np.random.default_rng(1)
    still = -10 + rng.normal(0, 0.3, 75)                                 # head hardly moves
    assert estimate_k_h(_stats(still, 0.55 + rng.normal(0, 0.003, 75))) is None
    yaw = -10 + rng.normal(0, 3, 75)
    assert estimate_k_h(_stats(yaw, 0.55 + (yaw + 10) / 80.0)) is None   # same direction: no compensation
    assert estimate_k_h(_stats(yaw[:10], 0.55 - (yaw[:10] + 10) / 80.0)) is None   # too few frames


def _second(i, **kw):
    s = SecondSummary(i * 1000, 15, 1.0, True, gaze_on_screen=1.0, perclos=0.0, yawn=0.0, yawn_sec=0.0,
                      head_dev=2.0, fidget=0.05, mean_yaw=-10.0, mean_pitch=3.0, mean_gaze_ratio=0.55,
                      mean_ear=0.3, perclos_long=0.0, perclos_30s=0.02, gaze_h=0.0, gaze_v=0.0,
                      mean_gaze_vratio=0.42)
    s.au = {k: 0.1 for k in s.au}
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_calibration_reference_has_vertical_ratio_and_k_h():
    rng = np.random.default_rng(0)
    cal = Calibrator(duration_sec=30, reference_sec=5)
    for i in range(30):
        yaw = -10 + rng.normal(0, 3, 15)
        ratio = 0.55 - (yaw + 10) / 80.0
        cal.add(_second(i, gaze_stats=_stats(yaw, ratio)))
    ref = cal.baseline.reference
    assert ref.gaze_vratio == pytest.approx(0.42)
    assert ref.k_h == pytest.approx(80, rel=0.05)
    assert "k_h 80" in cal.baseline.reference_text()


# --- PERCLOS variants ------------------------------------------------------------------------
def _frames(pattern_ms, step=66):
    """pattern: list of (duration_ms, closed) -> frames with ear 0.1 (closed) or 0.3 (open)."""
    out, t = [], 0
    for dur, closed in pattern_ms:
        end = t + dur
        while t < end:
            out.append(FrameFeatures(timestamp_ms=t, face_found=True, ear=0.1 if closed else 0.3, mar=0.1,
                                     yaw=0.0, pitch=0.0, head_dev=0.0, gaze_ratio=0.5, looking=True))
            t += step
    return out


def _run(frames):
    win = SecondWindow({"ear_closed": 0.2}, perclos_min_closure_s=0.5, perclos_window_s=30)
    out = []
    for f in frames:
        out += win.add(f)
    return out


def test_blinks_do_not_count_as_long_closures():
    # a 200 ms blink every second
    out = _run(_frames([(800, False), (200, True)] * 6 + [(100, False)]))
    assert all(s.perclos > 0 for s in out[1:])                          # the old 1-s PERCLOS sees blinks
    assert all(s.perclos_long == 0 for s in out)


def test_long_closure_counts_after_half_a_second():
    out = _run(_frames([(1000, False), (1500, True), (1500, False)]))
    longs = [s.perclos_long for s in out]
    assert max(longs) > 0.3
    # first 0.5 s of the closure is not counted: total long-closed time ~1.0 s of 1.5 s
    total = sum(s.perclos_long * s.n_frames for s in out) * 0.066
    assert 0.8 < total < 1.15


def test_perclos_30s_is_rolling():
    out = _run(_frames([(2000, True), (40000, False), (100, False)]))
    assert out[1].perclos_30s > 0.9                                      # early: mostly closed
    assert out[-1].perclos_30s == 0.0                                    # 30 s later: forgotten


def test_scorer_uses_selected_eyes_feature():
    cal = Calibrator(duration_sec=30, reference_sec=5)
    for i in range(30):
        cal.add(_second(i))
    b = cal.baseline
    row = _second(40, perclos=0.4, perclos_long=0.0).to_row()           # blinking a lot, no long closure
    assert subscores(row, b, eyes_feature="perclos_long")["eyes"] > subscores(row, b, eyes_feature="perclos")["eyes"]
    with pytest.raises(ValueError):
        EngagementScorer(b, eyes_feature="ear")


def test_new_signals_in_row():
    row = _second(0).to_row()
    for k in ("perclos_long", "perclos_30s", "gaze_h", "gaze_v", "mean_gaze_vratio"):
        assert k in row
    assert "gaze_stats" not in row                                       # not logged
