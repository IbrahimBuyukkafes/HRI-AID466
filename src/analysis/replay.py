"""Offline replay of a logged session with other settings (scripts/replay.py).

The per-second raw signals of the tick log go again through the calibration
(Baseline, recomputed from the logged calibration phase), the EngagementScorer and the
AdaptationPolicy. What can be changed this way is everything DOWNSTREAM of the
per-second signals: baseline_stat, sigma floors, z_clip, sigmoid_shift, weights,
scored_aus, smoothing / ewma_tau_s / smoothing_sec, face_lost_as_disengaged /
face_lost_min_s, eyes_feature, the policy (threshold, threshold_mode, low_duration_s,
cooldown_s, counter, ...). Frame-level settings (iris_ratio, fidget_mode, gaze_model,
k_h, EAR thresholds, ...) changed the raw signals themselves and cannot be replayed.

Approximations (documented in docs/DEVIATIONS.md):
  * segment boundaries are the logged ones: a different strategy would have changed
    the segment's length, which cannot be simulated;
  * "away" is derived from the logged face_ratio: an invalid second with frames but no
    face, counted from the k-th such second in a row with k >= face_lost_min_s;
  * logs without raw signals (--mock) are replayed for the policy only: the logged
    score is used as the score.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

from src.adaptation.policy import AdaptationPolicy, personal_threshold
from src.analysis.logs import Session, fnum
from src.perception.calibration import FEATURES, Calibrator
from src.perception.detector import make_scorer
from src.perception.engagement import calibration_e_stats

NAN = float("nan")

# the old behaviour of every stage-1..4 setting that can be replayed
LEGACY = {
    "perception.face_lost_as_disengaged": False,
    "perception.baseline_stat": "mean",
    "perception.smoothing": "moving_average",
    "perception.eyes_feature": "perclos",
    "policy.counter": "reset",
    "policy.threshold_mode": "fixed",
    "scored_aus": ["eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "browDownLeft", "browDownRight", "browInnerUp"],
}


def set_path(cfg: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        if not isinstance(d.get(k), dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def patched(cfg: dict, patch: dict) -> dict:
    out = copy.deepcopy(cfg)
    for k, v in patch.items():
        set_path(out, k, v)
    return out


class _Row:
    """Duck-typed SecondSummary for Calibrator.add()."""

    def __init__(self, row: dict):
        self.row = row
        self.t_start_ms = int(round(row["t_start_ms"]))
        self.valid = bool(row["valid"])

    def to_row(self) -> dict:
        return self.row


def tick_row(t: dict, raw_cols: list[str]) -> dict:
    """A logged tick as a SecondSummary.to_row()-like dict."""
    wt = t.get("window_t", NAN)
    row = {k: t.get(k, NAN) for k in raw_cols}
    row.update(t_start_ms=(wt - 1.0) * 1000.0 if not math.isnan(wt) else NAN,
               valid=int(t.get("valid") == 1), face_ratio=t.get("face_ratio", NAN),
               n_frames=t.get("n_frames", NAN))
    return row


@dataclass
class BlockResult:
    no: int
    condition: str
    topic: str
    threshold: float
    logged_threshold: float
    scores: list[tuple[float, float]] = field(default_factory=list)          # (window_t, replay score)
    logged: list[tuple[float, float]] = field(default_factory=list)          # (window_t, logged score)
    flags: list[float] = field(default_factory=list)                         # times the flag turned on
    adaptations: list[tuple[float, int, str]] = field(default_factory=list)  # (t, segment, strategy)
    logged_adaptations: list[tuple[float, int, str]] = field(default_factory=list)
    away_s: int = 0

    @staticmethod
    def _stats(vals: list[float], thr: float) -> tuple[float, float]:
        v = [x for x in vals if not math.isnan(x)]
        if not v:
            return NAN, NAN
        return float(np.mean(v)), 100.0 * sum(x < thr for x in v) / len(v)

    def summary(self) -> dict:
        new = [s for _, s in self.scores]
        old = [s for _, s in self.logged]
        m_new, low_new = self._stats(new, self.threshold)
        m_old, low_old = self._stats(old, self.logged_threshold)
        pairs = [(a, b) for a, b in zip(old, new) if not math.isnan(a) and not math.isnan(b)]
        r = float(np.corrcoef(*zip(*pairs))[0, 1]) if len(pairs) > 2 and np.std([p[0] for p in pairs]) > 0 \
            and np.std([p[1] for p in pairs]) > 0 else NAN
        return {"block": self.no, "condition": self.condition, "topic": self.topic,
                "logged_mean": m_old, "logged_low_pct": low_old, "logged_adapt": len(self.logged_adaptations),
                "mean": m_new, "low_pct": low_new, "flags": len(self.flags), "adapt": len(self.adaptations),
                "away_s": self.away_s, "r_logged": r, "threshold": self.threshold}


@dataclass
class ReplayResult:
    pid: str
    mode: str                       # full | policy_only
    calibration_ok: bool
    e_mean: float
    e_sd: float
    blocks: list[BlockResult]
    segment_scores: list[dict]      # per segment: block, segment, strategy, mean score, sub-scores, labels
    notes: list[str]
    # per second in blocks: t, block, condition, segment, score, instant, context, label,
    # label_transition, logged_score (+ HMM: evidence_p, p_*, forecast_p, instant_rule)
    seconds: list[dict] = field(default_factory=list)


def _raw_cols(session: Session) -> list[str]:
    from src.datalog.session_logger import RAW_SIGNALS
    return [c for c in RAW_SIGNALS if session.ticks and c in session.ticks[0]]


def replay(session: Session, cfg: dict) -> ReplayResult:
    notes: list[str] = []
    p, pol = cfg["perception"], cfg["policy"]
    full = session.has_raw
    raw_cols = _raw_cols(session)
    cfg = copy.deepcopy(cfg)
    # the logged fidget values were computed with the logged fidget_mode: use its floor
    logged_fidget = session.settings.get("fidget_mode", "legacy")
    if full and p.get("fidget_mode") != logged_fidget:
        cfg["perception"]["fidget_mode"] = logged_fidget
        notes.append(f"fidget_mode: logda {logged_fidget} (ham sinyal degistirilemez; onun sigma tabani kullanildi)")
    eyes = cfg["perception"].get("eyes_feature", "perclos")
    if full and eyes != "perclos" and eyes not in raw_cols:
        cfg["perception"]["eyes_feature"] = "perclos"
        notes.append(f"eyes_feature {eyes}: logda bu sutun yok (eski log), perclos kullanildi")

    scorer = None
    e_mean = e_sd = NAN
    cal_ok = False
    if full:
        cal_ticks = session.calibration_ticks()
        if not cal_ticks:
            notes.append("kalibrasyon fazi logda yok: tam replay yapilamadi, sadece politika")
            full = False
        else:
            cal = Calibrator.from_config(cfg)
            cal.duration_ms = 10 ** 9                        # all logged calibration seconds, then finish
            for t in cal_ticks:
                cal.add(_Row(tick_row(t, raw_cols)))
            cal.finish()
            cal_ok = cal.ok
            scorer = make_scorer(cfg, cal.baseline)
            e_mean, e_sd = calibration_e_stats(scorer, cal.phase2_rows)
    if not full:
        notes.append("ham sinyal yok (mock log): kayitli skor kullanildi, yalnizca politika ayarlari etkili"
                     if not session.has_raw else "kayitli skor kullanildi, yalnizca politika ayarlari etkili")

    thr, thr_src = personal_threshold(e_mean, e_sd, pol)
    logged_thr = session.threshold(float(pol["threshold"]))
    policy = AdaptationPolicy.from_config(cfg)
    policy.set_threshold(thr)

    face_lost = bool(cfg["perception"].get("face_lost_as_disengaged", False))
    lost_min = float(cfg["perception"].get("face_lost_min_s", 2.0))
    min_face = float(cfg.get("thresholds", {}).get("min_face_ratio", 0.5))

    results: list[BlockResult] = []
    seg_rows: list[dict] = []
    sec_rows: list[dict] = []
    use_ctx = cfg["perception"].get("detector", "rule") == "hmm"
    if use_ctx and session.ticks and "context" not in session.ticks[0]:
        notes.append("logda context sutunu yok (eski log): HMM baglamsiz (speaking) calisti")
    ticks = [t for t in session.ticks if t.get("fresh") == 1]
    for b in session.blocks:
        br = BlockResult(b.no, b.condition, b.topic, thr, logged_thr)
        if b.condition == "C":
            # C does not depend on the score: replay its logged adaptations (random or yoked)
            policy.set_yoked_plan({int(fnum(e.d.get("segment"))): e.d.get("strategy") for e in b.adaptations})
        policy.start_block(b.condition if b.condition in "ABC" else "A", max(b.n_segments, len(b.segments), 1))
        if scorer is not None:
            scorer.reset()
        feed_from = b.t0
        resets = sorted(e.t for e in session.events if e.event == "boredom_rating" and b.t0 <= e.t <= b.t1)
        boundaries = [s for s in b.segments[1:]]
        bi = 0
        faceless = 0
        btick = [t for t in ticks if b.t0 - 1.0 <= t.get("window_t", t["t_session"]) <= b.t1]
        sub_by_t: dict[float, dict] = {}
        for t in btick:
            wt = t.get("window_t", t["t_session"])
            # segment boundaries that happened before this window was fed
            while bi < len(boundaries) and boundaries[bi].t0 <= t["t_session"]:
                strat = policy.decide_next_strategy(boundaries[bi].t0)
                if strat != policy.default_strategy:
                    br.adaptations.append((boundaries[bi].t0, boundaries[bi].index, strat))
                bi += 1
            while resets and resets[0] <= wt:
                if scorer is not None:
                    scorer.reset()
                feed_from = resets.pop(0)
            if full:
                row = tick_row(t, raw_cols)
                no_face = (not row["valid"]) and fnum(t.get("n_frames")) > 0 and fnum(t.get("face_ratio")) < min_face
                faceless = faceless + 1 if (no_face and fnum(t.get("face_ratio")) == 0) else 0
                row["away"] = int(no_face and faceless >= lost_min)
                if wt <= feed_from:              # before the block / rating: smoothing starts afresh later
                    continue
                st = scorer.update_row(row, context=(t.get("context") or "speaking")) if use_ctx \
                    else scorer.update_row(row)
                score = st["score"]
                br.away_s += int(st["away"])
                sub_by_t[wt] = st["sub"]
            else:
                if wt <= feed_from:
                    continue
                score = t.get("score", NAN)
                st = {}
            if t.get("phase") != "block" or t.get("paused") == 1:
                continue
            sec = {"pid": session.pid, "t": wt, "block": b.no, "condition": b.condition,
                   "segment": t.get("segment_idx", NAN), "score": score, "instant": st.get("instant", NAN),
                   "logged_score": t.get("score", NAN), "context": t.get("context") or "",
                   "label": t.get("label") or "", "label_transition": t.get("label_transition", NAN),
                   "away": st.get("away", t.get("away", NAN))}
            for k in ("instant_rule", "evidence_p", "p_engaged", "p_drifting", "p_disengaged", "forecast_p"):
                if k in st:
                    sec[k] = st[k]
            for k, v in (st.get("features") or {}).items():      # evidence features (HMM detector)
                sec[f"f_{k}"] = v
            sec_rows.append(sec)
            br.scores.append((wt, score))
            br.logged.append((wt, t.get("score", NAN)))
            if policy.update(score, t["t_session"]):
                br.flags.append(t["t_session"])
        while bi < len(boundaries):
            strat = policy.decide_next_strategy(boundaries[bi].t0)
            if strat != policy.default_strategy:
                br.adaptations.append((boundaries[bi].t0, boundaries[bi].index, strat))
            bi += 1
        br.logged_adaptations = [(e.t, int(fnum(e.d.get("segment", 0)) or 0), e.d.get("strategy", "?"))
                                 for e in b.adaptations]
        results.append(br)

        for s in b.segments:
            in_seg = [(wt, sc) for wt, sc in br.scores if s.t0 < wt <= s.t1]
            logged = [sc for wt, sc in br.logged if s.t0 < wt <= s.t1]
            subs = [sub_by_t[wt] for wt, _ in in_seg if wt in sub_by_t]
            row = {"pid": session.pid, "block": b.no, "condition": b.condition, "topic": b.topic,
                   "segment": s.index, "strategy": s.strategy, "n": len(in_seg),
                   "score": _nanmean([sc for _, sc in in_seg]), "logged_score": _nanmean(logged),
                   "rating": s.rating, "observer": s.observer}
            for k in ("gaze", "head", "eyes", "yawn", "fidget", "au"):
                row[f"sub_{k}"] = _nanmean([d.get(k, NAN) for d in subs])
            seg_rows.append(row)
    if thr_src != "fixed":
        notes.append(f"esik {thr:.3f} ({thr_src})")
    return ReplayResult(session.pid, "full" if full else "policy_only", cal_ok, e_mean, e_sd, results, seg_rows,
                        notes, sec_rows)


def _nanmean(vals: list[float]) -> float:
    v = [x for x in vals if x is not None and not math.isnan(x)]
    return float(np.mean(v)) if v else NAN


# --- validation statistics (Claim 0) ---------------------------------------------------------
def validation_stats(seg_rows: list[dict], score_key: str = "score") -> dict:
    """Spearman rho (segment score vs boredom rating 1-5) and point-biserial r (score vs
    observer label 0/1), pooled over all segments given. Expected direction: negative
    (higher engagement score <-> less boredom). Claim 0 success: rho <= -0.4."""
    from scipy import stats
    out = {"n_rating": 0, "rho": NAN, "rho_p": NAN, "n_observer": 0, "r_pb": NAN, "r_pb_p": NAN}
    rated = [(r[score_key], r["rating"]) for r in seg_rows
             if not math.isnan(r.get(score_key, NAN)) and not math.isnan(r.get("rating", NAN))]
    if len(rated) >= 3:
        x, y = zip(*rated)
        if np.std(x) > 0 and np.std(y) > 0:
            res = stats.spearmanr(x, y)
            out.update(rho=float(res.statistic), rho_p=float(res.pvalue))
    out["n_rating"] = len(rated)
    obs = [(r[score_key], r["observer"]) for r in seg_rows
           if not math.isnan(r.get(score_key, NAN)) and not math.isnan(r.get("observer", NAN))]
    if len(obs) >= 3:
        x, y = zip(*obs)
        if np.std(x) > 0 and len(set(y)) == 2:
            res = stats.pointbiserialr(y, x)
            out.update(r_pb=float(res.statistic), r_pb_p=float(res.pvalue))
    out["n_observer"] = len(obs)
    out["claim0"] = (not math.isnan(out["rho"])) and out["rho"] <= -0.4
    return out


__all__ = ["LEGACY", "replay", "patched", "set_path", "validation_stats", "FEATURES"]
