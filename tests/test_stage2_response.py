"""Stage 2: EWMA smoothing and the leaky low-run counter."""

import math
import random

import pytest

from src.adaptation.policy import AdaptationPolicy
from src.perception.calibration import Calibrator
from src.perception.engagement import EngagementScorer
from src.perception.window import SecondSummary

NAN = float("nan")
ALTS = ["short_summary", "question", "surprising_fact"]
LOW, HIGH = 0.2, 0.8


def make(counter="leaky", seed=0):
    return AdaptationPolicy(threshold=0.4, low_duration_s=8, cooldown_s=20, default_strategy="standard",
                            alt_strategies=ALTS, random_switches=2, tick_s=1.0,
                            rng=random.Random(seed), counter=counter)


def feed(p, scores, t0=0.0):
    t = t0
    for s in scores:
        t += 1.0
        p.update(s, t)
    return t


# --- leaky counter -------------------------------------------------------------------
def test_7_low_1_high_2_low_sets_flag_with_leaky():
    p = make("leaky")
    p.start_block("B", 6)
    feed(p, [LOW] * 7 + [HIGH] + [LOW] * 2)
    assert p.low_run_s == 8 and p.disengaged_flag
    old = make("reset")
    old.start_block("B", 6)
    feed(old, [LOW] * 7 + [HIGH] + [LOW] * 2)
    assert old.low_run_s == 2 and not old.disengaged_flag


def test_long_high_period_brings_counter_to_zero():
    p = make("leaky")
    p.start_block("B", 6)
    feed(p, [LOW] * 6 + [HIGH] * 10)
    assert p.low_run_s == 0
    feed(p, [LOW] * 7)
    assert not p.disengaged_flag                        # needs a fresh 8 s again


def test_leaky_counter_never_negative_and_nan_neutral():
    p = make("leaky")
    p.start_block("B", 6)
    feed(p, [HIGH] * 5 + [LOW] * 3 + [NAN] * 4 + [HIGH])
    assert p.low_run_s == 2


@pytest.mark.parametrize("counter", ["leaky", "reset"])
def test_boundary_rules_same_in_both_modes(counter):
    # adaptation resets counter and flag
    p = make(counter)
    p.start_block("B", 10)
    t = feed(p, [LOW] * 10)
    assert p.decide_next_strategy(t) in ALTS
    assert p.low_run_s == 0 and not p.disengaged_flag
    # cooldown blocks; still low -> carried
    t = feed(p, [LOW] * 9, t)
    assert p.decide_next_strategy(t) == "standard" and p.last_reason == "cooldown"
    assert p.disengaged_flag
    # past the cooldown -> next alternative
    t = feed(p, [LOW] * 12, t)
    assert p.decide_next_strategy(t) in ALTS


@pytest.mark.parametrize("counter", ["leaky", "reset"])
def test_cooldown_flag_dropped_after_recovery_both_modes(counter):
    p = make(counter)
    p.start_block("B", 10)
    t_ad = feed(p, [LOW] * 10)
    p.decide_next_strategy(t_ad)
    t = feed(p, [LOW] * 9 + [HIGH], t_ad)
    assert p.disengaged_flag
    assert p.decide_next_strategy(t) == "standard" and p.last_reason == "cooldown"
    assert not p.disengaged_flag                        # last score above threshold: not carried


def test_condition_a_unchanged_with_leaky():
    p = make("leaky")
    p.start_block("A", 6)
    t = feed(p, [LOW] * 10)
    assert p.decide_next_strategy(t) == "standard" and p.last_reason == "fixed"


def test_from_config_counter_and_bad_value():
    cfg = {"policy": {"threshold": 0.4, "low_duration_s": 8, "cooldown_s": 20, "default_strategy": "standard",
                      "alt_strategies": ALTS, "counter": "leaky"}}
    assert AdaptationPolicy.from_config(cfg).counter == "leaky"
    del cfg["policy"]["counter"]
    assert AdaptationPolicy.from_config(cfg).counter == "reset"       # old default without the key
    with pytest.raises(ValueError):
        make("sticky")


# --- EWMA -------------------------------------------------------------------------------
def _baseline():
    cal = Calibrator(duration_sec=30, reference_sec=5)
    for i in range(30):
        s = SecondSummary(i * 1000, 15, 1.0, True, gaze_on_screen=1.0, perclos=0.0, yawn=0.0, yawn_sec=0.0,
                          head_dev=2.0, fidget=0.05, mean_yaw=0.0, mean_pitch=0.0, mean_gaze_ratio=0.5,
                          mean_ear=0.3)
        s.au = {k: 0.1 for k in s.au}
        cal.add(s)
    return cal.baseline


def _row(e_valid=True, away=False):
    return {"valid": int(e_valid), "away": int(away), "face_ratio": 1.0 if e_valid else 0.0}


def test_ewma_step_response_and_tau():
    sc = EngagementScorer(_baseline(), smoothing="ewma", ewma_tau_s=4.0, face_lost_as_disengaged=True)
    sc._smooth(1.0)
    vals = [sc._smooth(0.0) for _ in range(4)]
    # after one time constant the score has covered 1 - 1/e of the step
    assert vals[-1] == pytest.approx(math.exp(-1.0), abs=1e-9)
    assert vals[0] == pytest.approx(math.exp(-0.25))


def test_ewma_is_faster_than_moving_average_on_a_drop():
    def first_below(mode):
        sc = EngagementScorer(_baseline(), smoothing=mode, ewma_tau_s=4.0, smoothing_sec=8)
        for _ in range(10):
            sc._smooth(0.8)
        for k in range(1, 30):
            if sc._smooth(0.2) < 0.4:
                return k
    assert first_below("ewma") < first_below("moving_average")
    assert first_below("moving_average") == 6          # 8-s window: mean < 0.4 after 6 low seconds


def test_ewma_nan_hold_and_reset():
    sc = EngagementScorer(_baseline(), smoothing="ewma", ewma_tau_s=4.0, smoothing_sec=8)
    sc._smooth(0.6)
    for _ in range(7):
        assert sc._smooth(NAN) == pytest.approx(0.6)   # held while NaN
    assert math.isnan(sc._smooth(NAN))                 # 8 NaN seconds -> NaN
    assert sc._smooth(0.3) == pytest.approx(0.3)       # restarts at the next value
    sc.reset()
    assert sc._smooth(0.9) == pytest.approx(0.9)       # block start: nothing carried over


def test_ewma_away_seconds_pull_score_down():
    sc = EngagementScorer(_baseline(), smoothing="ewma", ewma_tau_s=4.0, face_lost_as_disengaged=True)
    for _ in range(5):
        st = sc.update_row(_row(e_valid=False, away=True))
    assert st["score"] == 0.0


def test_bad_smoothing_mode():
    with pytest.raises(ValueError):
        EngagementScorer(_baseline(), smoothing="median")


def test_mp3_duration_reader():
    from pathlib import Path
    from src.robot.audio_info import mp3_duration_s
    root = Path(__file__).resolve().parents[1]
    d = mp3_duration_s(root / "assets" / "audio" / "bees_1_standard.mp3")
    assert 20 < d < 40                                   # ~28.3 s (pygame: 28.30)


def test_leaky_flag_not_raised_by_a_high_second_after_recovery():
    p = make("leaky")
    p.start_block("A", 8)
    t = feed(p, [LOW] * 20)
    assert p.low_run_s == 8                             # capped at low_duration_s
    t = feed(p, [HIGH], t)
    p.decide_next_strategy(t)                           # recovered at the boundary: flag dropped
    assert not p.disengaged_flag and p.low_run_s == 7
    assert p.update(HIGH, t + 1) is False and not p.disengaged_flag   # a HIGH second never raises it
    t = feed(p, [HIGH] * 7, t + 1)
    assert p.low_run_s == 0
