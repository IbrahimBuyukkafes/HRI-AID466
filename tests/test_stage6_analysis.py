"""Stage 6: adaptation analysis, log checks (drift, away, expressions, ratings), yoked C."""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.adaptation.policy import AdaptationPolicy  # noqa: E402

ALTS = ["short_summary", "question", "surprising_fact"]


def policy():
    return AdaptationPolicy(0.4, 8, 20, "standard", ALTS, random_switches=2, rng=random.Random(1), counter="leaky")


# --- yoked C ----------------------------------------------------------------------------------
def test_yoked_replays_plan_regardless_of_score():
    p = policy()
    p.set_yoked_plan({2: "question", 5: "short_summary"})
    p.start_block("C", 6)
    assert p.random_boundaries == [1, 4]
    got = []
    for i in range(5):
        for _ in range(10):
            p.update(0.9, 0)             # fully engaged: B would never adapt
        got.append((p.decide_next_strategy(100 * i), p.last_reason))
    assert got == [("question", "yoked"), ("standard", "none"), ("standard", "none"),
                   ("short_summary", "yoked"), ("standard", "none")]


def test_yoked_plan_validation_and_random_default():
    p = policy()
    with pytest.raises(ValueError):
        p.set_yoked_plan({2: "standard"})
    with pytest.raises(ValueError):
        p.set_yoked_plan({1: "question"})
    assert p.c_mode == "random"
    p.start_block("C", 6)
    assert len(p.random_boundaries) == 2
    # yoked does not change A or B
    p.set_yoked_plan({2: "question"})
    p.start_block("A", 6)
    assert p.decide_next_strategy(0) == "standard"


def _write_events(path: Path, rows: list[tuple[float, str, str]], pid="X01"):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_unix", "t_session", "participant_id", "event", "detail"])
        for t, ev, d in rows:
            w.writerow([0, t, pid, ev, d])


def test_yoked_plan_from_log(tmp_path):
    import run_session
    p = tmp_path / "X01_events.csv"
    _write_events(p, [
        (0, "block_start", "block=1;condition=A;topic=bees"),
        (1, "adaptation_triggered", "segment=3;strategy=question;reason=disengaged"),   # (not in B)
        (2, "block_end", "block=1"),
        (3, "block_start", "block=2;condition=B;topic=volcanoes"),
        (4, "adaptation_triggered", "segment=2;strategy=short_summary;reason=disengaged"),
        (5, "adaptation_triggered", "segment=5;strategy=question;reason=disengaged"),
        (6, "block_end", "block=2"),
    ])
    assert run_session.yoked_plan(p) == ("X01", "volcanoes", {2: "short_summary", 5: "question"})
    assert run_session.yoked_plan(tmp_path / "X01") == ("X01", "volcanoes", {2: "short_summary", 5: "question"})
    q = tmp_path / "Y01_events.csv"
    _write_events(q, [(0, "block_start", "block=1;condition=A;topic=bees")])
    with pytest.raises(SystemExit):
        run_session.yoked_plan(q)


def test_config_path_option():
    import run_session
    assert run_session.config_path(["--participant", "P", "--config", "x.yaml"]) == Path("x.yaml")
    assert run_session.config_path(["--config=y.yaml"]) == Path("y.yaml")
    assert run_session.config_path([]) == run_session.DEFAULT_CONFIG


# --- check_session_log helpers ------------------------------------------------------------------
def test_drift_in_calibration_sd_units():
    import check_session_log as c
    cal = [{"mean_yaw": v} for v in (0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5)]
    sd = c.robust_sd([r["mean_yaw"] for r in cal], 1.0)
    first = [{"mean_yaw": 0.0}] * 30
    last = [{"mean_yaw": 3 * sd}] * 30
    d = c.drift_sd(first, last, cal)
    assert d["mean_yaw"] == pytest.approx(3.0)
    assert "mean_ear" not in d          # no data -> no number
    # the floor keeps a too-steady calibration from inflating the drift
    steady = [{"mean_yaw": 0.0}] * 10
    assert c.drift_sd(first, [{"mean_yaw": 2.0}] * 30, steady)["mean_yaw"] == pytest.approx(2.0)


def test_parse_plan():
    import check_session_log as c
    assert c.parse_plan("2:short_summary-4:question") == {2: "short_summary", 4: "question"}
    assert c.parse_plan("") == {} and c.parse_plan(None) == {}


# --- analyze_adaptations ----------------------------------------------------------------------
def _session(tmp_path, pid="P90"):
    """Camera-like session: B block, adaptation at segment 3 (t=40), a cooldown boundary with
    the flag on (t=60), an ordinary boundary (t=20); score low before t=40, high after."""
    ev = [(0, "session_start", "perception=camera;validation=0"),
          (1, "block_start", "block=1;condition=B;topic=bees;n_segments=4"),
          (1, "segment_start", "segment=1;strategy=standard;reason=block_start;flag=0"),
          (20, "segment_start", "segment=2;strategy=standard;reason=none;flag=0"),
          (40, "adaptation_triggered", "segment=3;strategy=question;reason=disengaged"),
          (40, "segment_start", "segment=3;strategy=question;reason=disengaged;flag=1"),
          (60, "segment_start", "segment=4;strategy=standard;reason=cooldown;flag=1"),
          (80, "block_end", "block=1")]
    _write_events(tmp_path / f"{pid}_events.csv", ev, pid)
    cols = ["t_session", "participant_id", "phase", "block", "fresh", "window_t", "score", "instant"]
    with open(tmp_path / f"{pid}_ticks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for t in range(2, 80):
            s = 0.2 if t < 40 else 0.8
            w.writerow([t + 0.1, pid, "block", 1, 1, t, s, s])
    return tmp_path / pid


def test_boundary_groups_and_alignment(tmp_path):
    import analyze_adaptations as aa
    from src.analysis.logs import load_session
    ses = load_session(_session(tmp_path))
    b = aa.boundaries(ses)
    assert [(seg, g) for _, _, seg, g, _ in b] == [(2, "no flag"), (3, "B question"), (4, "flag, no adaptation")]
    al = aa.aligned(ses, 40.0, 1, 10)
    assert al["score"][-5] == 0.2 and al["score"][5] == 0.8
    assert set(al["score"]) == set(range(-10, 11))


def test_analyze_cli_writes_outputs(tmp_path, monkeypatch, capsys):
    import analyze_adaptations as aa
    base = _session(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", str(base), "--out-dir", str(out)])
    assert aa.main() == 0
    rows = list(csv.DictReader(open(out / "adaptations_summary.csv", encoding="utf-8")))
    q = next(r for r in rows if r["group"] == "B question")
    assert float(q["score_before"]) == pytest.approx(0.2) and float(q["score_after"]) == pytest.approx(0.8)
    assert (out / "adaptations_aligned.png").exists()


def test_mock_logs_skipped_by_default(tmp_path, monkeypatch):
    import analyze_adaptations as aa
    base = _session(tmp_path, "M90")
    p = tmp_path / "M90_events.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("perception=camera", "perception=mock"), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", str(base), "--out-dir", str(tmp_path / "o"), "--no-plot"])
    assert aa.main() == 1          # nothing to analyse
    monkeypatch.setattr(sys, "argv", ["x", str(base), "--out-dir", str(tmp_path / "o"), "--no-plot", "--include-mock"])
    assert aa.main() == 0


def test_ci95():
    import analyze_adaptations as aa
    m, h = aa.ci95([1.0, 2.0, 3.0])
    assert m == 2.0 and h == pytest.approx(4.303 * 1.0 / 3 ** 0.5, rel=1e-3)
    assert aa.ci95([1.0])[1] != aa.ci95([1.0])[1]       # NaN for n = 1


def test_replay_reproduces_logged_c_adaptations(tmp_path):
    """C is score-independent: replay plays the logged C adaptations (random or yoked)."""
    import yaml
    from src.analysis.logs import load_session
    from src.analysis.replay import replay
    pid = "C90"
    ev = [(0, "session_start", "perception=mock;validation=0"),
          (0, "settings", "counter=leaky;smoothing=ewma"),
          (1, "block_start", "block=1;condition=C;topic=bees;n_segments=6;yoked=2:question-5:short_summary"),
          (1, "segment_start", "segment=1;strategy=standard;reason=block_start;flag=0")]
    strat = {2: "question", 5: "short_summary"}
    for k in range(2, 7):
        t = 1 + 10 * (k - 1)
        ev.append((t - 0.01, "segment_end", f"segment={k - 1};strategy=x"))
        if k in strat:
            ev.append((t, "adaptation_triggered", f"segment={k};strategy={strat[k]};reason=yoked"))
        ev.append((t, "segment_start", f"segment={k};strategy={strat.get(k, 'standard')};"
                                       f"reason={'yoked' if k in strat else 'none'};flag=0"))
    ev.append((61, "block_end", "block=1"))
    _write_events(tmp_path / f"{pid}_events.csv", ev, pid)
    with open(tmp_path / f"{pid}_ticks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_session", "participant_id", "phase", "block", "fresh", "window_t", "score", "instant"])
        for t in range(2, 61):
            w.writerow([t + 0.1, pid, "block", 1, 1, t, 0.9, 0.9])
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    res = replay(load_session(tmp_path / pid), cfg)
    c = res.blocks[0]
    assert [(seg, st) for _, seg, st in c.adaptations] == [(2, "question"), (5, "short_summary")]
