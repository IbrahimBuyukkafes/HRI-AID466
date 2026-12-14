"""Detector upgrade: HMM, evidence model, robot context, new window signals, random strategy
order + propensity, acted protocol, replay with the HMM, evaluation / fitting tools."""

import csv
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

CFG = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))


# --- HMM --------------------------------------------------------------------------------------
def test_hmm_probs_and_direction():
    from src.perception.hmm import HMMFilter
    h = HMMFilter()
    assert sum(h.probs.values()) == pytest.approx(1.0) and set(h.probs) == {"engaged", "drifting", "disengaged"}
    s0 = h.score
    for _ in range(10):
        h.step(4.0)                       # strong disengaged evidence
    assert h.alpha[2] > 0.9 and h.score < 0.2 < s0
    for _ in range(15):
        h.step(-3.0)
    assert h.alpha[0] > 0.8 and h.score > 0.8


def test_hmm_missing_only_predicts_and_forecast_converges():
    from src.perception.hmm import HMMFilter
    h = HMMFilter()
    h.step(4.0)
    before = h.alpha.copy()
    h.step(None)
    h.step(float("nan"))
    assert np.allclose(h.alpha, before @ h.A @ h.A)
    far = h.forecast(2000)
    assert np.allclose(far, h.stationary(), atol=1e-3)


def test_hmm_single_outlier_does_not_flip():
    from src.perception.hmm import HMMFilter
    h = HMMFilter()
    for _ in range(20):
        h.step(-2.5)
    h.step(8.0)                           # one extreme second (sneeze / glitch)
    assert h.score > 0.5


def test_hmm_rejects_bad_matrix():
    from src.perception.hmm import HMMFilter
    with pytest.raises(ValueError):
        HMMFilter(transition=[[0.5, 0.5, 0.1], [0, 1, 0], [0, 0, 1]])


# --- evidence model + context -----------------------------------------------------------------
def _row(**kw):
    r = {"valid": 1, "gaze_on_screen": 1.0, "yawn": 0, "nod": 0}
    r.update(kw)
    return r


def test_evidence_gaze_off_raises_logit_and_context_softens_it():
    from src.perception.evidence import EvidenceModel
    m = EvidenceModel()
    on, _ = m.observe(_row(), {}, False, "speaking")
    off, f = m.observe(_row(gaze_on_screen=0.0), {}, False, "speaking")
    off_q, _ = m.observe(_row(gaze_on_screen=0.0), {}, False, "question_window")
    assert f["gaze_off"] == 1.0
    assert off > on
    assert on < off_q < off                # looking away while thinking about a question counts less


def test_evidence_nod_counts_more_after_an_event_and_away():
    from src.perception.evidence import EvidenceModel
    m = EvidenceModel()
    base, _ = m.observe(_row(), {}, False, "speaking")
    nod_s, _ = m.observe(_row(nod=1), {}, False, "speaking")
    nod_e, _ = m.observe(_row(nod=1), {}, False, "post_event")
    assert nod_e < nod_s < base
    away, feats = m.observe({"valid": 0}, None, True, "speaking")
    assert away == pytest.approx(math.log(0.95 / 0.05)) and feats == {}
    assert m.observe({"valid": 0}, None, False)[0] is None


def test_evidence_config_validation():
    from src.perception.evidence import EvidenceModel
    with pytest.raises(ValueError):
        EvidenceModel(weights={"nonsense": 1.0})
    with pytest.raises(ValueError):
        EvidenceModel(context={"party": {}})
    EvidenceModel.from_config(CFG)


# --- scorer factory ---------------------------------------------------------------------------
def _baseline():
    from src.perception.calibration import Calibrator
    from src.perception.window import SecondSummary  # noqa: F401
    cal = Calibrator.from_config(CFG)
    cal.reference_sec = 0
    cal._ref_done = True
    return cal.finish()


def test_make_scorer_rule_and_hmm():
    from src.analysis.replay import patched
    from src.perception.detector import HMMScorer, make_scorer
    from src.perception.engagement import EngagementScorer
    b = _baseline()
    assert type(make_scorer(CFG, b)) is EngagementScorer          # default stays rule
    s = make_scorer(patched(CFG, {"perception.detector": "hmm"}), b)
    assert isinstance(s, HMMScorer)
    st = s.update_row({"valid": 1, "gaze_on_screen": 0.0, "t_start_ms": 0, "face_ratio": 1.0},
                      context="speaking")
    for k in ("score", "p_engaged", "p_drifting", "p_disengaged", "forecast_p", "evidence_p", "instant_rule"):
        assert k in st
    assert st["p_engaged"] + st["p_drifting"] + st["p_disengaged"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        make_scorer(patched(CFG, {"perception.detector": "magic"}), b)


# --- window signals ---------------------------------------------------------------------------
def test_nod_signal():
    from src.perception.window import nod_signal
    t = np.arange(0, 2000, 66)
    nod = [(int(x), 4.0 * math.sin(2 * math.pi * x / 700.0), 0.2) for x in t]
    still = [(int(x), 0.1 * math.sin(x / 50.0), 0.0) for x in t]
    turn = [(int(x), 0.0, 6.0 * math.sin(2 * math.pi * x / 700.0)) for x in t]
    assert nod_signal(nod)[0] == 1.0
    assert nod_signal(still)[0] == 0.0
    assert nod_signal(turn)[0] == 0.0
    assert math.isnan(nod_signal(nod[:3])[0])


# --- policy: random order + propensity --------------------------------------------------------
def _policy(order):
    from src.adaptation.policy import AdaptationPolicy
    return AdaptationPolicy(0.4, 3, 0, "standard", ["short_summary", "question", "surprising_fact"],
                            rng=random.Random(1), counter="leaky", strategy_order=order)


def test_random_strategy_order_logs_propensity_and_never_repeats():
    p = _policy("random")
    p.start_block("B", 30)
    picks = []
    t = 0.0
    for _ in range(12):
        for _ in range(4):
            t += 1.0
            p.update(0.1, t)
        s = p.decide_next_strategy(t)
        assert s != "standard"
        assert p.last_propensity == pytest.approx(0.5 if picks else 1 / 3)
        picks.append(s)
    assert all(a != b for a, b in zip(picks, picks[1:]))
    assert len(set(picks)) == 3


def test_rotate_order_has_propensity_one():
    p = _policy("rotate")
    p.start_block("B", 10)
    for t in range(1, 5):
        p.update(0.1, float(t))
    assert p.decide_next_strategy(5.0) == "short_summary" and p.last_propensity == 1.0
    with pytest.raises(ValueError):
        _policy("best")


# --- acted protocol ---------------------------------------------------------------------------
def test_acted_protocol_loads():
    import run_session as rs
    pr = rs.load_protocol(ROOT / "protocols" / "acted_v1.yaml")
    assert pr["steps"][0]["t0"] == 0 and pr["steps"][-1]["t1"] == sum(s["dur"] for s in pr["steps"])
    labels = {s["label"]: s["positive"] for s in pr["steps"]}
    assert labels["engaged"] == 0 and labels["phone"] == 1 and labels["thinking"] == 0


def test_bad_protocol_is_rejected(tmp_path):
    import run_session as rs
    p = tmp_path / "bad.yaml"
    p.write_text("steps:\n  - {dur: 5, label: x}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        rs.load_protocol(p)


# --- replay + evaluation on synthetic acted sessions -------------------------------------------
@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    from src.analysis.synthetic import write_synthetic_set
    d = tmp_path_factory.mktemp("syn")
    return write_synthetic_set(d, 3, seed=7)


def test_replay_hmm_on_synthetic_logs(synthetic):
    from src.analysis.logs import load_session
    from src.analysis.replay import patched, replay
    s = load_session(synthetic[0])
    r = replay(s, patched(CFG, {"perception.detector": "hmm"}))
    assert r.mode == "full" and r.seconds
    assert {"label", "context", "p_disengaged", "f_gaze_off"} <= set(r.seconds[50])
    eng = [x["score"] for x in r.seconds if x["label"] == "engaged" and x["label_transition"] == 0]
    phone = [x["score"] for x in r.seconds if x["label"] == "phone" and x["label_transition"] == 0]
    assert np.mean(eng) > 0.6 > np.mean(phone)


def test_evaluate_metrics(synthetic):
    from src.analysis.detector_eval import auc, ece, evaluate
    from src.analysis.logs import load_session
    from src.analysis.replay import patched, replay
    from evaluate_detectors import load_positives
    pos = load_positives(ROOT / "protocols" / "acted_v1.yaml")
    rows = []
    for p in synthetic:
        rows += replay(load_session(p), patched(CFG, {"perception.detector": "hmm"})).seconds
    m = evaluate(rows, pos)
    assert m["auc"] > 0.8 and m["episodes_pos"] == 12 and m["missed"] <= 2
    assert not math.isnan(m["forecast_auc"])
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc([0, 1], [0.5, 0.5]) == 0.5
    e, tab = ece([0, 1] * 50, [0.5] * 100)
    assert e == pytest.approx(0.0) and tab[0]["n"] == 100


def test_evaluate_cli_synthetic(tmp_path, monkeypatch):
    import evaluate_detectors as ed
    monkeypatch.setattr(sys, "argv", ["x", "--synthetic", "2", "--out-dir", str(tmp_path), "--no-plots"])
    assert ed.main() == 0
    rows = list(csv.DictReader(open(tmp_path / "summary.csv", encoding="utf-8")))
    assert {r["variant"] for r in rows} == {"rule", "hmm", "hmm_noctx"}


# --- HMM fitting ------------------------------------------------------------------------------
def test_em_recovers_sticky_states():
    from src.analysis.hmm_fit import fit_em, log_likelihood, supervised_emissions
    rng = np.random.default_rng(0)
    seq, state = [], 0
    for _ in range(3000):
        if rng.random() < 0.03:
            state = 2 - state
        seq.append(float(rng.normal(-2.0 if state == 0 else 3.0, 0.8)))
    seq[100] = None
    A0 = [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]
    fit = fit_em([seq], A0, [1 / 3] * 3, [-1, 0, 1], [1, 1, 1], df=4, n_iter=40)
    assert fit["means"][0] == pytest.approx(-2.0, abs=0.3) and fit["means"][2] == pytest.approx(3.0, abs=0.3)
    assert fit["history"][-1] >= fit["history"][0]
    assert log_likelihood([seq], fit["transition"], fit["initial"], fit["means"], fit["scales"], 4) > \
        log_likelihood([seq], A0, [1 / 3] * 3, [-1, 0, 1], [1, 1, 1], 4)
    mu, sd = supervised_emissions(list(rng.normal(-2, 1, 50)), list(rng.normal(3, 1, 50)))
    assert mu[0] < mu[1] < mu[2] and min(sd) > 0


# --- IPS ----------------------------------------------------------------------------------------
def test_ips_estimates():
    import analyze_adaptations as aa
    rows = []
    for i in range(30):
        s = ["question", "short_summary"][i % 2]
        rows.append({"condition": "B", "group": f"B {s}", "p": 0.5, "participant": f"P{i % 5}",
                     "score_delta": 0.2 if s == "question" else 0.0})
    est, used = aa.ips_estimates(rows, ["question", "short_summary"])
    assert len(used) == 30
    assert est["question"][1] == pytest.approx(0.2) and est["short_summary"][1] == pytest.approx(0.0)
    assert est["question"][0] == pytest.approx(0.2)        # balanced design: IPS == SNIPS


# --- DAiSEE tooling -----------------------------------------------------------------------------
def test_daisee_train_synthetic(monkeypatch, capsys):
    import daisee_train as dt
    monkeypatch.setattr(sys, "argv", ["x", "--synthetic"])
    assert dt.main() == 0
    assert "GroupKFold" in capsys.readouterr().out


def test_daisee_extract_plumbing(tmp_path, monkeypatch):
    """Video -> per-second rows with a fake landmarker (the real model is not in the repo)."""
    cv2 = pytest.importorskip("cv2")
    import daisee_extract as de
    from src.perception.landmarks import FaceResult
    clip_dir = tmp_path / "DataSet" / "Train" / "111111" / "1111110001"
    clip_dir.mkdir(parents=True)
    vid = clip_dir / "1111110001.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for _ in range(90):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    clips = de.find_clips(tmp_path, ["Train"])
    assert [c[1:3] for c in clips] == [("111111", "1111110001")]

    class FakeFL:
        def detect(self, frame, ts):
            return FaceResult(face_found=False, timestamp_ms=ts, width=64, height=48)
    de._W.update(cfg=CFG, fl=FakeFL(), ts=0)
    rows = de.process(clips[0])
    assert len(rows) == 3 and all(r["valid"] == 0 for r in rows)
    assert set(de.COLS) >= set(rows[0])
