"""Stage 3: validation events, replay, validation statistics, weight fitting helpers,
calibration E distribution and the personal threshold."""

import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.adaptation.policy import AdaptationPolicy, personal_threshold
from src.analysis.logs import load_session
from src.analysis.replay import LEGACY, patched, replay, validation_stats
from src.datalog.session_logger import RAW_SIGNALS, SessionLogger, detail
from src.perception.calibration import Calibrator
from src.perception.engagement import EngagementScorer, calibration_e_stats
from src.perception.window import SecondSummary

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
NAN = float("nan")


def cfg_default():
    return yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))


def summary(t_s, rng, bored=False, away=False, faceless=False):
    """One synthetic second starting at session time t_s. faceless: no face in the whole
    second; away: the same, and the face has been gone for >= 2 s (window.py rule)."""
    if away or faceless:
        return SecondSummary(int(t_s * 1000), 15, 0.0, False, away=away, face_lost_s=2.0 if away else 1.0)
    s = SecondSummary(int(t_s * 1000), 15, 1.0, True,
                      gaze_on_screen=0.1 if bored else 1.0, perclos=rng.uniform(0, 0.1),
                      yawn=0.0, yawn_sec=0.0, head_dev=(25 if bored else 2) + rng.uniform(0, 1.5),
                      fidget=0.05 + rng.uniform(0, 0.02), mean_yaw=-10 + rng.uniform(-1, 1), mean_pitch=3.0,
                      mean_gaze_ratio=0.5, mean_ear=0.3)
    s.au = {k: 0.1 + rng.uniform(0, 0.02) for k in s.au}
    for k in ("gaze_h", "gaze_v", "perclos_long", "perclos_30s", "mean_gaze_vratio"):
        if hasattr(s, k):
            setattr(s, k, 0.0 if k != "mean_gaze_vratio" else 0.5)
    return s


def make_session(tmp_path, cfg, pid="V01", validation=True, seed=1):
    """Write a synthetic validation session the way run_session does: the live scorer and
    policy run with `cfg`; scores, adaptations and labels go to the logs."""
    rng = random.Random(seed)
    lg = SessionLogger(pid, tmp_path)
    ticks, events = [], []

    def ev(t, name, **kw):
        events.append((t, name, detail(**kw)))

    def tick(t, phase, s, st, **kw):
        row = s.to_row()
        r = dict(phase=phase, fresh=1, window_t=t, valid=int(s.valid), face_ratio=s.face_ratio,
                 n_frames=s.n_frames, score=st["score"] if st else NAN, instant=st["instant"] if st else NAN,
                 away=st.get("away", 0) if st else 0)
        r.update({k: row[k] for k in RAW_SIGNALS if k in row})
        r.update(kw)
        ticks.append((t, r))

    ev(0.0, "session_start", sequence=1, validation=int(validation))
    ev(0.0, "settings", fidget_mode=cfg["perception"].get("fidget_mode", "legacy"))
    ev(0.0, "calibration_start", intro=1)
    cal = Calibrator.from_config(cfg)
    t = 0.0
    while not cal.done:
        s = summary(t, rng)
        t += 1.0
        tick(t, "calibration", s, None)
        cal.add(s)
    scorer = EngagementScorer.from_config(cfg, cal.baseline)
    e_mean, e_sd = calibration_e_stats(scorer, cal.phase2_rows)
    thr, src = personal_threshold(e_mean, e_sd, cfg["policy"])
    ev(t, "calibration_done", ok=1, e_mean=e_mean, e_sd=e_sd, threshold=thr, threshold_mode=src)

    policy = AdaptationPolicy.from_config(cfg)
    policy.set_threshold(thr)
    plan = [False, False, True, True, True, False]            # bored segments
    t += 0.5
    ev(t, "block_start", block=1, condition="B", topic="bees", n_segments=len(plan))
    scorer.reset()
    strategy = policy.start_block("B", len(plan))
    for i, bored in enumerate(plan, start=1):
        if i > 1:
            strategy = policy.decide_next_strategy(t)
            if strategy != policy.default_strategy:
                ev(t, "adaptation_triggered", segment=i, strategy=strategy, reason=policy.last_reason)
        ev(t, "segment_start", segment=i, strategy=strategy)
        for k in range(20):
            s = summary(t, rng, bored=bored, faceless=bored and k == 5, away=bored and k in (6, 7))
            t += 1.0
            st = scorer.update(s)
            policy.update(st["score"], t)
            tick(t, "block", s, st, block=1, condition="B", segment_idx=i, strategy=strategy)
        ev(t, "segment_end", segment=i, strategy=strategy)
        if validation:
            ev(t, "observer_label", block=1, segment=i, value=int(bored))
            for k in range(3):                              # rating screen: scorer runs, policy not fed
                s = summary(t, rng)
                t += 1.0
                st = scorer.update(s)
                tick(t, "rating", s, st, block=1, condition="B", segment_idx=i, strategy=strategy)
            t += 0.2
            ev(t, "boredom_rating", block=1, segment=i, value=4 if bored else 2, rt_s=1.5)
            scorer.reset()                                  # as run_session after the rating
    ev(t, "block_end", block=1, condition="B")
    ev(t, "session_end", status="completed")
    lg.close()
    write_logs(lg, ticks, events)
    return tmp_path / pid


def write_logs(lg, ticks, events):
    """Append rows with explicit session times (bypassing the logger clock)."""
    import csv
    with open(lg.ticks_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for tt, r in ticks:
            r = dict(r, t_session=tt, t_unix=0.0, participant_id=lg.participant_id)
            w.writerow([_cell(r.get(c)) for c in lg.tick_cols])
    with open(lg.events_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for tt, name, d in events:
            w.writerow([0.0, f"{tt:.3f}", lg.participant_id, name, d])


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, float) and math.isnan(v):
        return ""
    return f"{v:.9g}" if isinstance(v, float) else str(v)


# --- replay ---------------------------------------------------------------------------------
@pytest.mark.parametrize("variant", ["new", "legacy"])
def test_replay_reproduces_the_live_pipeline(tmp_path, variant):
    cfg = cfg_default() if variant == "new" else patched(cfg_default(), LEGACY)
    base = make_session(tmp_path, cfg)
    sess = load_session(base)
    assert sess.has_raw and sess.validation and len(sess.blocks) == 1
    res = replay(sess, cfg)
    assert res.mode == "full"
    b = res.blocks[0]
    diffs = [abs(a - c) for (_, a), (_, c) in zip(b.scores, b.logged) if not (math.isnan(a) and math.isnan(c))]
    assert len(b.scores) == 6 * 20 and max(diffs) < 1e-6
    assert [(seg, st) for _, seg, st in b.adaptations] == [(seg, st) for _, seg, st in b.logged_adaptations]


def test_replay_old_vs_new_differs_and_away_counts(tmp_path):
    cfg = cfg_default()
    sess = load_session(make_session(tmp_path, cfg))
    new = replay(sess, cfg)
    old = replay(sess, patched(cfg, LEGACY))
    assert new.blocks[0].away_s > 0 and old.blocks[0].away_s == 0
    assert new.blocks[0].summary()["mean"] != pytest.approx(old.blocks[0].summary()["mean"])


def test_replay_policy_only_for_mock_logs(tmp_path):
    lg = SessionLogger("M99", tmp_path)
    lg.close()
    events = [(0.0, "session_start", detail(sequence=1)),
              (1.0, "block_start", detail(block=1, condition="B", topic="x", n_segments=3)),
              (1.0, "segment_start", detail(segment=1, strategy="standard")),
              (14.0, "segment_end", detail(segment=1, strategy="standard")),
              (14.0, "segment_start", detail(segment=2, strategy="standard")),
              (20.0, "block_end", detail(block=1))]
    ticks = [(2.0 + i, dict(phase="block", block=1, condition="B", fresh=1, window_t=2.0 + i, score=0.2, valid=1))
             for i in range(12)]
    write_logs(lg, ticks, events)
    res = replay(load_session(tmp_path / "M99"), cfg_default())
    assert res.mode == "policy_only"
    assert res.blocks[0].flags                                  # 12 low seconds -> flag


# --- validation statistics -------------------------------------------------------------------
def test_validation_stats_negative_rho(tmp_path):
    cfg = cfg_default()
    res = replay(load_session(make_session(tmp_path, cfg)), cfg)
    v = validation_stats(res.segment_scores)
    assert v["n_rating"] == 6 and v["rho"] < -0.4 and v["claim0"]
    assert v["n_observer"] == 6 and v["r_pb"] < 0


def test_validation_stats_too_few():
    v = validation_stats([{"score": 0.5, "rating": 2, "observer": 0}])
    assert math.isnan(v["rho"]) and not v["claim0"]


# --- fit_weights helpers --------------------------------------------------------------------
def test_auc_and_logistic():
    import fit_weights as fw
    assert fw.auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert fw.auc([0, 1], [0.5, 0.5]) == 0.5
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, size=(200, 2))
    y = (x[:, 0] < 0.4).astype(int)                             # low first sub-score = bored
    beta = fw.fit_logistic((x - x.mean(0)) / x.std(0), y, l2=0.1)
    assert beta[1] < 0 and abs(beta[2]) < abs(beta[1]) / 3


# --- calibration E and personal threshold -------------------------------------------------------
def test_calibration_e_stats_and_personal_threshold():
    cfg = cfg_default()
    rng = random.Random(0)
    cal = Calibrator.from_config(cfg)
    t = 0
    while not cal.done:
        cal.add(summary(t, rng))
        t += 1
    sc = EngagementScorer.from_config(cfg, cal.baseline)
    m, sd = calibration_e_stats(sc, cal.phase2_rows)
    assert 0.5 < m < 1.0 and 0 <= sd < 0.2
    pol = dict(cfg["policy"])
    assert personal_threshold(m, sd, pol) == (pol["threshold"], "fixed")
    pol.update(threshold_mode="personal", threshold_k=2.0, threshold_min=0.3, threshold_max=0.55)
    assert personal_threshold(0.80, 0.05, pol) == (pytest.approx(0.55), "personal")   # 0.70 clipped
    assert personal_threshold(0.60, 0.05, pol) == (pytest.approx(0.50), "personal")
    assert personal_threshold(0.40, 0.10, pol) == (pytest.approx(0.30), "personal")   # 0.20 clipped
    assert personal_threshold(NAN, NAN, pol) == (pol["threshold"], "fixed_fallback")
    with pytest.raises(ValueError):
        personal_threshold(0.5, 0.1, {"threshold": 0.4, "threshold_mode": "auto"})


def test_policy_set_threshold():
    p = AdaptationPolicy(0.4, 8, 20, "standard", ["a", "b"])
    p.set_threshold(0.5)
    p.start_block("B", 4)
    p.update(0.45, 1.0)
    assert p.low_run_s == 1


# --- validation mode pieces -------------------------------------------------------------------
def test_validation_events_are_known(tmp_path):
    with SessionLogger("P50", tmp_path) as lg:
        for e in ("boredom_rating", "observer_bored", "observer_label", "settings"):
            lg.log_event(e, "block=1")


def test_rating_key():
    import pygame
    import run_session as rs
    assert rs.rating_key(pygame, {pygame.K_3}) == 3
    assert rs.rating_key(pygame, {pygame.K_KP5}) == 5
    assert rs.rating_key(pygame, {pygame.K_6, pygame.K_a}) is None
