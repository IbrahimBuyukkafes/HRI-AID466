"""Detector selection (config perception.detector) and the HMM detector.

  rule (default): EngagementScorer (engagement.py): weighted sub-scores + EWMA.
  hmm:            HMMScorer: evidence model (evidence.py) -> 3-state HMM (hmm.py).

Both give the same state dict (score 0-1, instant, valid, away, sub, raw, ...), so the
policy, logger, dashboard and replay work with either. HMMScorer adds
  evidence_p      P(this second looks disengaged) from the evidence model
  p_engaged, p_drifting, p_disengaged   HMM belief after this second
  forecast_p      P(disengaged) perception.hmm.forecast_s seconds ahead
  context         the robot context the evidence was computed with
and keeps the rule-based sub-scores in `sub` (and the rule E in `instant_rule`) so a
session run with the HMM can still be compared with the rule-based score.

score = P(engaged) + 0.5 * P(drifting); `instant` = 1 - evidence_p (this second alone,
on the same 0-1 "engaged" scale as the rule E).
"""

from __future__ import annotations

import math
import threading
import time

from .calibration import Baseline
from .engagement import META_KEYS, EngagementScorer
from .evidence import EvidenceModel, sigmoid
from .hmm import HMMFilter

NAN = float("nan")
DETECTORS = ("rule", "hmm")


class HMMScorer(EngagementScorer):
    def __init__(self, baseline: Baseline, cfg: dict):
        p = cfg["perception"]
        super().__init__(baseline, cfg.get("weights"), p.get("smoothing_sec", 8), p.get("sigmoid_shift", 1.0),
                         scored_aus=cfg.get("scored_aus"),
                         face_lost_as_disengaged=p.get("face_lost_as_disengaged", False),
                         smoothing=p.get("smoothing", "moving_average"), ewma_tau_s=p.get("ewma_tau_s", 4.0),
                         eyes_feature=p.get("eyes_feature", "perclos"))
        self.evidence = EvidenceModel.from_config(cfg)
        self.hmm = HMMFilter.from_config(cfg)
        self._context = "idle"
        self._ctx_lock = threading.Lock()

    # context is set by the session app (main thread), read here (perception thread)
    def set_context(self, context: str | None) -> None:
        with self._ctx_lock:
            self._context = context or "idle"

    @property
    def context(self) -> str:
        with self._ctx_lock:
            return self._context

    def update_row(self, row: dict, context: str | None = None) -> dict:
        ctx = context if context is not None else self.context
        e_rule, sub, away_scored = self.instant(row)          # rule-based E, for comparison
        away = bool(row.get("away")) and self.face_lost_as_disengaged
        z = self.baseline.z(row) if row.get("valid") else None
        obs, feats = self.evidence.observe(row, z, away, ctx)
        alpha = self.hmm.step(obs)
        fc = self.hmm.forecast()
        ev_p = NAN if obs is None else sigmoid(obs)
        self._state = {
            "timestamp": time.time(),
            "t_ms": row.get("t_start_ms", 0) + 1000,
            "score": self.hmm.score,
            "instant": NAN if obs is None else 1.0 - ev_p,
            "instant_rule": e_rule,
            "valid": bool(row.get("valid")),
            "away": int(away),
            "face_ratio": row.get("face_ratio", NAN),
            "sub": sub,
            "raw": {k: v for k, v in row.items() if k not in META_KEYS},
            "evidence_p": ev_p,
            "p_engaged": float(alpha[0]), "p_drifting": float(alpha[1]), "p_disengaged": float(alpha[2]),
            "forecast_p": float(fc[2]),
            "context": ctx,
            "features": feats,
        }
        return self._state

    def reset(self) -> None:
        super().reset()
        self.hmm.reset()


def make_scorer(cfg: dict, baseline: Baseline) -> EngagementScorer:
    """The scorer chosen by config perception.detector (default rule)."""
    kind = (cfg.get("perception") or {}).get("detector", "rule")
    if kind not in DETECTORS:
        raise ValueError(f"perception.detector must be one of {DETECTORS}, got {kind!r}")
    if kind == "hmm":
        return HMMScorer(baseline, cfg)
    return EngagementScorer.from_config(cfg, baseline)


def is_nan(x) -> bool:
    return isinstance(x, float) and math.isnan(x)
