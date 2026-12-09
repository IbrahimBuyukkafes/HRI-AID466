"""Stage 1 perception fixes: face lost = away, robust baseline, AU selection,
roll-invariant iris ratio, rigid-point fidget speed."""

import math

import numpy as np
import pytest

from src.perception.calibration import Calibrator, center_spread
from src.perception.engagement import EngagementScorer, effective_weights
from src.perception.features import (
    LEFT_EYE_CORNERS, LEFT_IRIS_CENTER, RIGHT_EYE_CORNERS, RIGHT_IRIS_CENTER, RIGID_POINTS,
    FeatureExtractor, FrameFeatures, fidget_velocity, gaze_ratio,
)
from src.perception.window import SecondSummary, SecondWindow

NAN = float("nan")


# --- helpers ------------------------------------------------------------------------
def face_frame(ts, **kw):
    d = dict(timestamp_ms=ts, face_found=True, ear=0.3, mar=0.1, yaw=0.0, pitch=0.0, head_dev=0.0,
             gaze_ratio=0.5, looking=True, fidget=0.01)
    d.update(kw)
    return FrameFeatures(**d)


def no_face(ts):
    return FrameFeatures(timestamp_ms=ts, face_found=False)


def run_window(frames, **kw):
    win = SecondWindow({"min_face_ratio": 0.5}, **kw)
    out = []
    for f in frames:
        out += win.add(f)
    return out


def second(i, valid=True, **kw):
    s = SecondSummary(t_start_ms=i * 1000, n_frames=15, face_ratio=1.0 if valid else 0.0, valid=valid,
                      gaze_on_screen=1.0, perclos=0.0, yawn=0.0, yawn_sec=0.0, head_dev=2.0, fidget=0.05,
                      mean_yaw=-10.0, mean_pitch=3.0, mean_gaze_ratio=0.5, mean_ear=0.3)
    s.au = {k: 0.1 for k in s.au}
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def baseline(stat="robust", n=25):
    cal = Calibrator(duration_sec=n + 5, reference_sec=5, baseline_stat=stat)
    for i in range(n + 5):
        cal.add(second(i))
    assert cal.done
    return cal.baseline


# --- 1a: face lost -> away ---------------------------------------------------------------
def test_short_face_loss_stays_nan_long_loss_is_away():
    step = 66
    frames = [face_frame(i * step) for i in range(30)]                 # ~2 s with a face
    t = 30 * step
    frames += [no_face(t + i * step) for i in range(75)]               # ~5 s without a face
    frames += [face_frame(t + 75 * step)]                              # closes the last window
    out = run_window(frames, face_lost_min_s=2.0)
    faceless = [s for s in out if not s.valid]
    assert faceless, "expected invalid seconds"
    # the first faceless second(s): lost < 2 s -> plain NaN, not away
    assert not faceless[0].away and faceless[0].face_lost_s < 2.0
    # later ones: lost >= 2 s -> away
    assert any(s.away for s in faceless)
    for s in faceless:
        assert s.away == (s.face_lost_s >= 2.0)
        assert math.isnan(s.gaze_on_screen)                            # signals stay NaN


def test_no_frames_is_never_away():
    frames = [face_frame(i * 66) for i in range(16)] + [face_frame(6000)]   # camera gap of ~5 s
    out = run_window(frames, face_lost_min_s=2.0)
    gaps = [s for s in out if s.n_frames == 0]
    assert len(gaps) >= 3
    assert not any(s.away for s in gaps)


def test_scorer_away_gets_zero_only_when_enabled():
    b = baseline()
    away = second(40, valid=False, away=True, face_ratio=0.0)
    on = EngagementScorer(b, face_lost_as_disengaged=True)
    st = on.update(away)
    assert st["instant"] == 0.0 and st["score"] == 0.0 and st["away"] == 1
    off = EngagementScorer(b, face_lost_as_disengaged=False)
    st = off.update(away)
    assert math.isnan(st["instant"]) and math.isnan(st["score"]) and st["away"] == 0
    # an invalid second that is not away stays NaN even when enabled
    st = on.update(second(41, valid=False, away=False, face_ratio=0.2))
    assert math.isnan(st["instant"])


def test_away_seconds_do_not_enter_calibration():
    cal = Calibrator(duration_sec=30, reference_sec=5)
    for i in range(30):
        s = second(i) if i % 3 else second(i, valid=False, away=True)
        cal.add(s)
    assert cal.done and cal.baseline.n_valid == len([i for i in range(5, 30) if i % 3])


# --- 1b: robust baseline -----------------------------------------------------------------
def test_center_spread_robust_vs_mean():
    vals = np.array([2.0] * 12 + [2.5] * 12 + [40.0])                 # one big head turn
    mu_m, sd_m = center_spread(vals, "mean")
    mu_r, sd_r = center_spread(vals, "robust")
    assert sd_m > 7                                                    # inflated by one outlier
    assert mu_r == pytest.approx(2.5) and sd_r == pytest.approx(1.4826 * 0.5)   # median, MAD ignore it
    assert all(math.isnan(v) for v in center_spread(np.array([NAN]), "robust"))


def test_calibration_robust_keeps_feature_sensitive():
    def cal(stat):
        c = Calibrator(duration_sec=30, reference_sec=5, baseline_stat=stat,
                       sigma_floor={"default": 0.001, "head_dev": 2.0})
        for i in range(30):
            c.add(second(i, head_dev=45.0 if i == 20 else 2.0 + 0.5 * (i % 2)))
        return c.baseline
    rb, mb = cal("robust"), cal("mean")
    assert rb.stat == "robust" and mb.stat == "mean"
    assert rb.sigma["head_dev"] == pytest.approx(2.0)                 # floor, outlier ignored
    assert mb.sigma["head_dev"] > 8
    # a later 20 deg deviation is clearly unusual with robust stats, hardly with mean/std
    assert rb.z({"head_dev": 20.0})["head_dev"] > 5
    assert mb.z({"head_dev": 20.0})["head_dev"] < 2.5


def test_bad_baseline_stat():
    with pytest.raises(ValueError):
        Calibrator(baseline_stat="median")


# --- 1c: AU selection ---------------------------------------------------------------------
def test_effective_weights_drop_au_and_renormalize():
    w = effective_weights({"gaze": 0.35, "head": 0.20, "eyes": 0.20, "yawn": 0.10, "fidget": 0.10, "au": 0.05}, [])
    assert w["au"] == 0.0
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["gaze"] == pytest.approx(0.35 / 0.95)
    assert w["head"] / w["gaze"] == pytest.approx(0.20 / 0.35)        # proportions kept


def test_unscored_aus_do_not_change_score_but_stay_logged():
    b = baseline()
    sc = EngagementScorer(b, scored_aus=[])
    calm, frown = second(40), second(41)
    frown.au = {k: 0.9 for k in frown.au}                              # big AU change
    e1 = sc.update(calm)["instant"]
    st = sc.update(frown)
    assert st["instant"] == pytest.approx(e1)
    assert math.isnan(st["sub"]["au"])
    assert st["raw"]["au_browDownLeft"] == pytest.approx(0.9)         # still logged

    old = EngagementScorer(b, scored_aus=None)                         # old: all AUs scored
    assert old.update(frown)["instant"] < old.update(calm)["instant"]


def test_unknown_scored_au_rejected():
    with pytest.raises(ValueError):
        EngagementScorer(baseline(), scored_aus=["smile"])


# --- 1d: iris ratio by projection ----------------------------------------------------------
def _eye_px(theta_deg, iris_t=0.6):
    px = np.zeros((478, 2))
    c1, c2 = np.array([100.0, 200.0]), np.array([160.0, 200.0])
    px[RIGHT_EYE_CORNERS[0]], px[RIGHT_EYE_CORNERS[1]] = c1, c2
    px[RIGHT_IRIS_CENTER] = c1 + iris_t * (c2 - c1) + np.array([0.0, 3.0])   # slightly below the line
    th = math.radians(theta_deg)
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return (px - c1) @ rot.T + c1


def test_projection_ratio_is_roll_invariant():
    for roll in (0, 15, 30):
        px = _eye_px(roll)
        assert gaze_ratio(px, RIGHT_IRIS_CENTER, RIGHT_EYE_CORNERS, "projection") == pytest.approx(0.6)
    # the old x-only ratio drifts with roll
    tilted = gaze_ratio(_eye_px(30), RIGHT_IRIS_CENTER, RIGHT_EYE_CORNERS, "x_only")
    assert abs(tilted - 0.6) > 0.02


# --- 1e: fidget -----------------------------------------------------------------------------
def _face_px():
    rng = np.random.default_rng(0)
    px = rng.uniform(300, 500, size=(478, 2))
    px[33], px[263] = [340.0, 380.0], [460.0, 380.0]                     # interocular distance 120 px
    return px


MOUTH_AND_EYES = [13, 14, 78, 308, 61, 291, 0, 17, 159, 145, 386, 374, 160, 158, 153, 144]


def test_talking_and_blinking_are_not_fidget():
    a = _face_px()
    b = a.copy()
    b[MOUTH_AND_EYES] += np.array([0.0, 8.0])                           # mouth opens, eyelids close
    assert not set(MOUTH_AND_EYES) & set(RIGID_POINTS)
    assert fidget_velocity(a, b, 1 / 15) == pytest.approx(0.0)


def test_head_movement_is_fidget_in_iod_per_second():
    a = _face_px()
    b = a + np.array([12.0, 0.0])                                        # 12 px = 0.1 IOD
    assert fidget_velocity(a, b, 0.1) == pytest.approx(1.0)             # 0.1 IOD / 0.1 s


def test_skipped_frame_does_not_double_fidget():
    a = _face_px()
    v = np.array([1.0, 0.0])                                             # px per frame at 15 fps
    one = fidget_velocity(a, a + v, 1 / 15)
    two = fidget_velocity(a, a + 2 * v, 2 / 15)                          # one frame skipped
    assert two == pytest.approx(one)
    assert fidget_velocity(a, a + v, 0.0) is None
    assert fidget_velocity(a, a + v, 2.0) is None                        # too long a gap


def test_extractor_modes_from_config():
    fx = FeatureExtractor.from_config({"thresholds": {}, "perception": {"iris_ratio": "projection",
                                                                        "fidget_mode": "rigid_velocity"}})
    assert fx.iris_ratio_mode == "projection" and fx.fidget_mode == "rigid_velocity"
    old = FeatureExtractor()                                             # no config: old behaviour
    assert old.iris_ratio_mode == "x_only" and old.fidget_mode == "legacy"
    with pytest.raises(ValueError):
        FeatureExtractor(perception={"fidget_mode": "fast"})
