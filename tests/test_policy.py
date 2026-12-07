"""AdaptationPolicy with fake score sequences (no camera, no pygame)."""

import json
import random
from pathlib import Path

import pytest
import yaml

from src.adaptation.policy import AdaptationPolicy

ROOT = Path(__file__).resolve().parents[1]
NAN = float("nan")
ALTS = ["short_summary", "question", "surprising_fact"]
LOW, HIGH = 0.2, 0.8


def make(random_switches=2, seed=0):
    return AdaptationPolicy(threshold=0.4, low_duration_s=8, cooldown_s=20, default_strategy="standard",
                            alt_strategies=ALTS, random_switches=random_switches, tick_s=1.0,
                            rng=random.Random(seed))


def feed(p, scores, t0=0.0):
    """One score per second starting at t0; returns the time after the last one."""
    t = t0
    for s in scores:
        t += 1.0
        p.update(s, t)
    return t


# --- update(): low-run counter and flag --------------------------------------------
def test_10s_low_sets_flag():
    p = make()
    p.start_block("B", 6)
    feed(p, [LOW] * 10)
    assert p.disengaged_flag
    assert p.low_run_s == 10


def test_flag_turns_on_at_8s_exactly():
    p = make()
    p.start_block("B", 6)
    feed(p, [LOW] * 7)
    assert not p.disengaged_flag
    assert p.update(LOW, 8.0) is True      # transition reported once
    assert p.disengaged_flag
    assert p.update(LOW, 9.0) is False     # already on


def test_7_1_7_interrupted_no_flag():
    p = make()
    p.start_block("B", 6)
    feed(p, [LOW] * 7 + [HIGH] + [LOW] * 7)
    assert not p.disengaged_flag
    assert p.low_run_s == 7


def test_threshold_itself_is_not_low():
    p = make()
    p.start_block("B", 6)
    feed(p, [LOW] * 7 + [0.4] + [LOW] * 7)
    assert not p.disengaged_flag


def test_nan_does_not_reset():
    p = make()
    p.start_block("B", 6)
    feed(p, [LOW] * 7 + [NAN, NAN] + [LOW])
    assert p.low_run_s == 8
    assert p.disengaged_flag


def test_nan_does_not_increment():
    p = make()
    p.start_block("B", 6)
    feed(p, [LOW] * 7 + [NAN] * 5)
    assert p.low_run_s == 7
    assert not p.disengaged_flag
    p.update(None, 13.0)                    # None is treated like NaN
    assert p.low_run_s == 7


# --- decide_next_strategy() ---------------------------------------------------------
def test_first_segment_is_default():
    for cond in "ABC":
        assert make().start_block(cond, 6) == "standard"


def test_condition_a_always_standard():
    p = make()
    p.start_block("A", 8)
    t = 0.0
    for _ in range(7):
        t = feed(p, [LOW] * 30, t)          # long disengagement before every boundary
        assert p.disengaged_flag
        assert p.decide_next_strategy(t) == "standard"
        assert p.last_reason == "fixed"


def test_condition_b_adapts_when_flagged():
    p = make()
    p.start_block("B", 6)
    t = feed(p, [LOW] * 10)
    assert p.decide_next_strategy(t) in ALTS
    assert p.last_reason == "disengaged"


def test_condition_b_standard_without_flag():
    p = make()
    p.start_block("B", 6)
    t = feed(p, [HIGH] * 30)
    assert p.decide_next_strategy(t) == "standard"


def test_applied_adaptation_resets_flag_and_counter():
    p = make()
    p.start_block("B", 6)
    t = feed(p, [LOW] * 10)
    assert p.decide_next_strategy(t) in ALTS
    assert not p.disengaged_flag and p.low_run_s == 0


def test_low_run_crossing_boundary_keeps_counter():
    """sinirdan gecen kesintisiz dusuk skor sayaci korur"""
    p = make()
    p.start_block("B", 6)
    t = feed(p, [LOW] * 5)
    assert p.decide_next_strategy(t) == "standard"     # boundary at 5 s: no flag yet
    assert p.low_run_s == 5                             # ...but the counter is kept
    t = feed(p, [LOW] * 3, t)
    assert p.disengaged_flag and p.low_run_s == 8       # 5 + 3 = 8 s across the boundary
    assert p.decide_next_strategy(t) in ALTS


def test_new_8s_needed_after_adaptation():
    """uyarlama sonrasi yeni 8 sn gerekir"""
    p = make()
    p.start_block("B", 10)
    t = feed(p, [LOW] * 10)
    assert p.decide_next_strategy(t) in ALTS
    t = feed(p, [LOW] * 7, t + 30)                      # well past the cooldown, but only 7 s low
    assert p.low_run_s == 7 and not p.disengaged_flag
    assert p.decide_next_strategy(t) == "standard"
    t = feed(p, [LOW] * 1, t)                           # the run goes on to 8 s -> flag
    assert p.disengaged_flag
    assert p.decide_next_strategy(t) in ALTS


def test_cooldown_blocked_flag_carried_while_still_low():
    p = make()
    p.start_block("B", 10)
    t_ad = feed(p, [LOW] * 10)
    first = p.decide_next_strategy(t_ad)
    t = feed(p, [LOW] * 9, t_ad)                        # flagged again 9 s after the adaptation
    assert p.decide_next_strategy(t) == "standard" and p.last_reason == "cooldown"
    assert p.disengaged_flag and p.low_run_s == 9       # still low: carried, not reset
    t = feed(p, [LOW] * 12, t)                          # next boundary 21 s after the adaptation
    second = p.decide_next_strategy(t)
    assert second in ALTS and second != first


def test_cooldown_blocked_flag_dropped_after_recovery():
    p = make()
    p.start_block("B", 10)
    t_ad = feed(p, [LOW] * 10)
    p.decide_next_strategy(t_ad)
    t = feed(p, [LOW] * 9 + [HIGH], t_ad)               # flag set, then recovered before the boundary
    assert p.disengaged_flag and p.low_run_s == 0
    assert p.decide_next_strategy(t) == "standard" and p.last_reason == "cooldown"
    assert not p.disengaged_flag                        # not carried
    t = feed(p, [HIGH] * 15, t)
    assert p.decide_next_strategy(t) == "standard"


def test_flag_latched_until_boundary_in_b():
    p = make()
    p.start_block("B", 6)
    t = feed(p, [LOW] * 9 + [HIGH])                     # disengaged, recovered within the segment
    assert p.disengaged_flag
    assert p.decide_next_strategy(t) in ALTS            # still adapts at the boundary


def test_condition_a_flag_is_kept_for_the_log():
    p = make()
    p.start_block("A", 6)
    t = feed(p, [LOW] * 10)
    assert p.disengaged_flag
    assert p.decide_next_strategy(t) == "standard"
    assert p.disengaged_flag and p.low_run_s == 10      # still low: flag and counter kept
    t = feed(p, [HIGH], t)
    assert p.low_run_s == 0
    p.decide_next_strategy(t)
    assert not p.disengaged_flag


def test_condition_b_never_same_strategy_twice_in_a_row():
    p = make()
    p.start_block("B", 20)
    t, chosen = 0.0, []
    for _ in range(19):
        t = feed(p, [LOW] * 25, t)          # flagged and past the cooldown every time
        chosen.append(p.decide_next_strategy(t))
    assert all(s in ALTS for s in chosen)
    assert all(a != b for a, b in zip(chosen, chosen[1:]))
    assert set(chosen) == set(ALTS)         # rotation uses all alternatives


def test_cooldown_15s_blocks_25s_allows():
    p = make()
    p.start_block("B", 10)
    t = feed(p, [LOW] * 10)                 # t = 10
    first = p.decide_next_strategy(t)
    assert first in ALTS
    t_first = t

    p2 = make()                             # same state, then 15 s later
    p2.start_block("B", 10)
    p2.decide_next_strategy(feed(p2, [LOW] * 10))
    t2 = feed(p2, [LOW] * 15, t_first)      # flagged again at 15 s after the adaptation
    assert t2 - t_first == 15
    assert p2.disengaged_flag
    assert p2.decide_next_strategy(t2) == "standard"
    assert p2.last_reason == "cooldown"

    t = feed(p, [LOW] * 25, t_first)        # 25 s after the adaptation (new 25 s low run)
    assert t - t_first == 25
    second = p.decide_next_strategy(t)
    assert second in ALTS and second != first


def test_cooldown_left():
    p = make()
    p.start_block("B", 6)
    assert p.cooldown_left_s(0.0) == 0.0
    t = feed(p, [LOW] * 10)
    p.decide_next_strategy(t)
    assert p.cooldown_left_s(t + 5) == pytest.approx(15)
    assert p.cooldown_left_s(t + 30) == 0.0


def test_condition_c_random_switch_count():
    for seed in range(20):
        p = make(random_switches=2, seed=seed)
        p.start_block("C", 7)
        out = [p.decide_next_strategy(float(i)) for i in range(6)]   # 6 boundaries, no scores at all
        alts = [s for s in out if s != "standard"]
        assert len(alts) == 2
        assert all(a != b for a, b in zip(alts, alts[1:]))
        assert [i + 1 for i, s in enumerate(out) if s != "standard"] == p.random_boundaries


def test_condition_c_fewer_boundaries_than_switches():
    p = make(random_switches=2)
    p.start_block("C", 2)                   # only one boundary
    assert p.decide_next_strategy(1.0) in ALTS


def test_bad_arguments():
    with pytest.raises(ValueError):
        make().start_block("D", 6)
    with pytest.raises(ValueError):
        AdaptationPolicy(0.4, 8, 20, "standard", ["question"])
    with pytest.raises(ValueError):
        AdaptationPolicy(0.4, 8, 20, "standard", ["standard", "question"])
    with pytest.raises(RuntimeError):
        make().decide_next_strategy(0.0)


# --- config ------------------------------------------------------------------------------
def test_test_content_has_6_segments_with_existing_audio():
    from src.robot.narration import audio_filename
    data = json.loads((ROOT / "content" / "topics_test.json").read_text(encoding="utf-8"))
    assert data["label"] == "test"
    topic = data["topics"][0]
    assert len(topic["segments"]) == 6
    assert set(data["topic_keys"].values()) == {topic["id"]}
    for seg in topic["segments"]:
        for s in ["standard", *ALTS]:
            assert (ROOT / "assets" / "audio" / audio_filename(topic, seg, s)).exists()


def test_config_policy_matches_spec_and_topics():
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    pol = cfg["policy"]
    assert (pol["threshold"], pol["low_duration_s"], pol["cooldown_s"]) == (0.4, 8, 20)
    topics = json.loads((ROOT / "content" / "topics.json").read_text(encoding="utf-8"))
    for topic in topics["topics"]:
        for seg in topic["segments"]:
            for s in [pol["default_strategy"], *pol["alt_strategies"]]:
                assert s in seg["variants"], (topic["id"], seg["id"], s)
    p = AdaptationPolicy.from_config(cfg)
    assert p.alt_strategies == pol["alt_strategies"]
    for key, topic_id in cfg["session"]["topics"].items():
        assert topic_id in {t["id"] for t in topics["topics"]}, key
    seqs = cfg["session"]["sequences"]
    assert {int(k): [tuple(b) for b in v] for k, v in seqs.items()} == {
        1: [("K1", "A"), ("K2", "B")], 2: [("K1", "B"), ("K2", "A")],
        3: [("K2", "A"), ("K1", "B")], 4: [("K2", "B"), ("K1", "A")]}
