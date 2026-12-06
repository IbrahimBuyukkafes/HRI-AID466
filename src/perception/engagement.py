"""Engagement score and smoothing (proposal Sec. 5.2).

Per second:
  1. normalize each feature with the person's calibration: z = (x - mu) / sigma
     (sigma floored per feature, z clipped; see calibration.py)
  2. sub-scores in 0-1, 1 = engaged:
       gaze   = gaze_on_screen                     (already 0-1, not z-scored)
       eyes   = 1 - sigmoid(z_perclos  - 1)
       head   = 1 - sigmoid(z_head_dev - 1)
       yawn   = 1 - sigmoid(z_yawn     - 1)
       fidget = 1 - sigmoid(z_fidget   - 1)
       au     = 1 - sigmoid(mean z of the selected AU blendshapes - 1)
     The -1 shift (config perception.sigmoid_shift) keeps small fluctuations around
     the baseline from being punished.
  3. E = sum(w_i * s_i), weights from config (they sum to 1, so E is 0-1).
     If a sub-score is NaN its weight is left out and the rest is renormalized.
  4. score = mean of E over the last `smoothing_sec` seconds, NaN seconds skipped.

get_state() returns the latest state for the adaptation logic and the logger.
"""

from __future__ import annotations

import math
import time
from collections import deque

from .calibration import Baseline
from .features import AU_BLENDSHAPES
from .window import SecondSummary

NAN = float("nan")

# sub-score name -> calibrated feature it is computed from ("increase is bad")
NEGATIVE_FEATURES = {
    "eyes": "perclos",
    "head": "head_dev",
    "yawn": "yawn",
    "fidget": "fidget",
}
AU_FEATURES = [f"au_{n}" for n in AU_BLENDSHAPES]

DEFAULT_WEIGHTS = {"gaze": 0.35, "head": 0.20, "eyes": 0.20, "yawn": 0.10, "fidget": 0.10, "au": 0.05}


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def negative_subscore(z: float, shift: float = 1.0) -> float:
    """1 - sigmoid(z - shift): ~0.73 at baseline (z = 0, shift 1), -> 0 as the feature rises."""
    return NAN if math.isnan(z) else 1.0 - sigmoid(z - shift)


def subscores(row: dict[str, float], baseline: Baseline, shift: float = 1.0) -> dict[str, float]:
    z = baseline.z(row)
    s = {"gaze": row.get("gaze_on_screen", NAN)}
    for name, feat in NEGATIVE_FEATURES.items():
        s[name] = negative_subscore(z.get(feat, NAN), shift)
    au_z = [z[k] for k in AU_FEATURES if k in z and not math.isnan(z[k])]
    s["au"] = negative_subscore(sum(au_z) / len(au_z), shift) if au_z else NAN
    return s


def combine(sub: dict[str, float], weights: dict[str, float]) -> float:
    """Weighted sum; NaN sub-scores are dropped and the remaining weights renormalized."""
    num = den = 0.0
    for name, w in weights.items():
        v = sub.get(name, NAN)
        if not math.isnan(v):
            num += w * v
            den += w
    return num / den if den > 0 else NAN


class EngagementScorer:
    def __init__(self, baseline: Baseline, weights: dict[str, float] | None = None,
                 smoothing_sec: int = 8, sigmoid_shift: float = 1.0):
        self.baseline = baseline
        self.sigmoid_shift = sigmoid_shift
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self._history: deque[float] = deque(maxlen=int(smoothing_sec))  # one E per second
        self._state: dict | None = None

    @classmethod
    def from_config(cls, cfg: dict, baseline: Baseline) -> "EngagementScorer":
        p = cfg["perception"]
        return cls(baseline, cfg.get("weights"), p.get("smoothing_sec", 8), p.get("sigmoid_shift", 1.0))

    def update(self, s: SecondSummary) -> dict:
        """Add one second and return the new state (same as get_state())."""
        row = s.to_row()
        if s.valid:
            sub = subscores(row, self.baseline, self.sigmoid_shift)
            e = combine(sub, self.weights)
        else:
            sub = {name: NAN for name in self.weights}
            e = NAN
        self._history.append(e)

        valid_e = [x for x in self._history if not math.isnan(x)]
        score = sum(valid_e) / len(valid_e) if valid_e else NAN

        self._state = {
            "timestamp": time.time(),                       # wall clock (for the log)
            "t_ms": s.t_start_ms + 1000,                    # end of this second (frame clock)
            "score": score,                                 # smoothed, 0-1, NaN if no valid second
            "instant": e,                                   # this second's E (unsmoothed)
            "valid": s.valid,
            "face_ratio": s.face_ratio,
            "sub": sub,                                     # sub-scores 0-1
            "raw": {k: v for k, v in row.items()
                    if k not in ("t_start_ms", "n_frames", "valid", "face_ratio")},
        }
        return self._state

    def get_state(self) -> dict | None:
        """Latest state: {timestamp, t_ms, score, instant, valid, face_ratio, sub, raw}.
        None before the first update."""
        return self._state

    def reset(self) -> None:
        """Clear the smoothing history (e.g. at the start of a new block)."""
        self._history.clear()
        self._state = None
