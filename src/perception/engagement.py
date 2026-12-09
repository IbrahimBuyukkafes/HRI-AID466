"""Engagement score and smoothing (proposal Sec. 5.2).

Per second:
  1. normalize each feature with the person's calibration: z = (x - mu) / sigma
     (sigma floored per feature, z clipped; see calibration.py)
  2. sub-scores in 0-1, 1 = engaged:
       gaze   = gaze_on_screen                     (already 0-1, not z-scored)
       eyes   = 1 - sigmoid(z_<eyes_feature> - 1)   (perception.eyes_feature: perclos_long
                                             (default), perclos (old, 1-s) or perclos_30s)
       head   = 1 - sigmoid(z_head_dev - 1)
       yawn   = 1 - sigmoid(z_yawn     - 1)
       fidget = 1 - sigmoid(z_fidget   - 1)
       au     = 1 - sigmoid(mean z of the SCORED AU blendshapes - 1)
     The -1 shift (config perception.sigmoid_shift) keeps small fluctuations around
     the baseline from being punished.
     Which AUs are scored is config `scored_aus` (default: none). jawOpen and
     eyeBlinkLeft/Right repeat MAR (yawn) and PERCLOS (eyes); the brow AUs have no
     clear direction (a frown can be effort or confusion, raised brows curiosity), so
     they are only logged. With no scored AU the au weight is set to 0 and the other
     weights are rescaled proportionally so they sum to 1 again.
  3. E = sum(w_i * s_i), weights from config (normalized to sum 1, so E is 0-1).
     If a sub-score is NaN its weight is left out and the rest is renormalized.
     "Away" seconds (the camera delivers frames but no face has been seen for
     perception.face_lost_min_s, see window.py) get E = 0 when
     perception.face_lost_as_disengaged is true; otherwise they stay NaN like other
     seconds without a face.
  4. score = smoothed E, NaN seconds skipped. perception.smoothing chooses how:
       ewma (default): exponentially weighted moving average with time constant
           perception.ewma_tau_s (4 s): score += a * (E - score), a = 1 - exp(-1 s / tau).
           Reacts faster than an 8 s window (a sudden drop is half-way after ~2.8 s
           instead of 4 s) and still damps single noisy seconds. If no valid E arrived in
           the last smoothing_sec seconds the score is NaN and the next E restarts it.
       moving_average (old): mean of E over the last perception.smoothing_sec seconds.
     reset() (block start) clears the smoothing in both modes.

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
SUB_SCORES = ["gaze", "head", "eyes", "yawn", "fidget", "au"]
SMOOTHING_MODES = ("ewma", "moving_average")
EYES_FEATURES = ("perclos_long", "perclos", "perclos_30s")
META_KEYS = ("t_start_ms", "n_frames", "valid", "face_ratio", "away", "face_lost_s")

DEFAULT_WEIGHTS = {"gaze": 0.35, "head": 0.20, "eyes": 0.20, "yawn": 0.10, "fidget": 0.10, "au": 0.05}


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def negative_subscore(z: float, shift: float = 1.0) -> float:
    """1 - sigmoid(z - shift): ~0.73 at baseline (z = 0, shift 1), -> 0 as the feature rises."""
    return NAN if math.isnan(z) else 1.0 - sigmoid(z - shift)


def subscores(row: dict[str, float], baseline: Baseline, shift: float = 1.0,
              scored_aus: list[str] | None = None, eyes_feature: str = "perclos") -> dict[str, float]:
    """Sub-scores of one valid second. scored_aus: blendshape names (without au_) that
    make up the au sub-score; None = all logged AUs (old behaviour), [] = none (NaN).
    eyes_feature: which PERCLOS variant the eyes sub-score uses."""
    z = baseline.z(row)
    s = {"gaze": row.get("gaze_on_screen", NAN)}
    for name, feat in NEGATIVE_FEATURES.items():
        if name == "eyes":
            feat = eyes_feature
        s[name] = negative_subscore(z.get(feat, NAN), shift)
    keys = AU_FEATURES if scored_aus is None else [f"au_{n}" for n in scored_aus]
    au_z = [z[k] for k in keys if k in z and not math.isnan(z[k])]
    s["au"] = negative_subscore(sum(au_z) / len(au_z), shift) if au_z else NAN
    return s


def combine(sub: dict[str, float], weights: dict[str, float]) -> float:
    """Weighted sum; NaN sub-scores are dropped and the remaining weights renormalized."""
    num = den = 0.0
    for name, w in weights.items():
        v = sub.get(name, NAN)
        if w > 0 and not math.isnan(v):
            num += w * v
            den += w
    return num / den if den > 0 else NAN


def effective_weights(weights: dict[str, float] | None, scored_aus: list[str] | None) -> dict[str, float]:
    """Config weights, with au = 0 if no AU is scored, rescaled to sum 1."""
    w = {k: float(v) for k, v in (weights or DEFAULT_WEIGHTS).items()}
    if scored_aus is not None and len(scored_aus) == 0:
        w["au"] = 0.0
    total = sum(v for v in w.values() if v > 0)
    if total <= 0:
        raise ValueError("weights: at least one positive weight is needed")
    return {k: (v / total if v > 0 else 0.0) for k, v in w.items()}


class EngagementScorer:
    def __init__(self, baseline: Baseline, weights: dict[str, float] | None = None,
                 smoothing_sec: int = 8, sigmoid_shift: float = 1.0,
                 scored_aus: list[str] | None = None, face_lost_as_disengaged: bool = False,
                 smoothing: str = "moving_average", ewma_tau_s: float = 4.0, tick_s: float = 1.0,
                 eyes_feature: str = "perclos"):
        if eyes_feature not in EYES_FEATURES:
            raise ValueError(f"eyes_feature must be one of {EYES_FEATURES}, got {eyes_feature!r}")
        self.eyes_feature = eyes_feature
        if smoothing not in SMOOTHING_MODES:
            raise ValueError(f"smoothing must be one of {SMOOTHING_MODES}, got {smoothing!r}")
        if ewma_tau_s <= 0:
            raise ValueError("ewma_tau_s must be > 0")
        self.smoothing = smoothing
        self.ewma_tau_s = float(ewma_tau_s)
        self.alpha = 1.0 - math.exp(-float(tick_s) / self.ewma_tau_s)
        self.nan_hold = int(smoothing_sec)        # EWMA: NaN after this many seconds without E
        self._ewma = NAN
        self._since_valid = 0
        unknown = [a for a in (scored_aus or []) if a not in AU_BLENDSHAPES]
        if unknown:
            raise ValueError(f"scored_aus: unknown blendshapes {unknown} (logged: {AU_BLENDSHAPES})")
        self.baseline = baseline
        self.sigmoid_shift = sigmoid_shift
        self.scored_aus = None if scored_aus is None else list(scored_aus)
        self.weights = effective_weights(weights, self.scored_aus)
        self.face_lost_as_disengaged = bool(face_lost_as_disengaged)
        self._history: deque[float] = deque(maxlen=int(smoothing_sec))  # one E per second
        self._state: dict | None = None

    @classmethod
    def from_config(cls, cfg: dict, baseline: Baseline) -> "EngagementScorer":
        p = cfg["perception"]
        return cls(baseline, cfg.get("weights"), p.get("smoothing_sec", 8), p.get("sigmoid_shift", 1.0),
                   scored_aus=cfg.get("scored_aus"),
                   face_lost_as_disengaged=p.get("face_lost_as_disengaged", False),
                   smoothing=p.get("smoothing", "moving_average"), ewma_tau_s=p.get("ewma_tau_s", 4.0),
                   eyes_feature=p.get("eyes_feature", "perclos"))

    # --- one second ------------------------------------------------------------------
    def instant(self, row: dict[str, float]) -> tuple[float, dict[str, float], bool]:
        """(E, sub-scores, away_scored) of one second given as a row (SecondSummary.to_row()
        or a logged tick row with the same keys)."""
        if row.get("valid"):
            sub = subscores(row, self.baseline, self.sigmoid_shift, self.scored_aus, self.eyes_feature)
            return combine(sub, self.weights), sub, False
        sub = {name: NAN for name in SUB_SCORES}
        if self.face_lost_as_disengaged and row.get("away"):
            return 0.0, sub, True
        return NAN, sub, False

    def _smooth(self, e: float) -> float:
        if self.smoothing == "ewma":
            if math.isnan(e):
                self._since_valid += 1
                if self._since_valid >= self.nan_hold:
                    self._ewma = NAN
                return self._ewma
            self._since_valid = 0
            self._ewma = e if math.isnan(self._ewma) else self._ewma + self.alpha * (e - self._ewma)
            return self._ewma
        self._history.append(e)
        valid_e = [x for x in self._history if not math.isnan(x)]
        return sum(valid_e) / len(valid_e) if valid_e else NAN

    def update_row(self, row: dict[str, float]) -> dict:
        """Add one second given as a row and return the new state."""
        e, sub, away = self.instant(row)
        score = self._smooth(e)
        self._state = {
            "timestamp": time.time(),                       # wall clock (for the log)
            "t_ms": row.get("t_start_ms", 0) + 1000,        # end of this second (frame clock)
            "score": score,                                 # smoothed, 0-1, NaN if no valid second
            "instant": e,                                   # this second's E (unsmoothed)
            "valid": bool(row.get("valid")),
            "away": int(away),                              # 1 = scored as away (E = 0)
            "face_ratio": row.get("face_ratio", NAN),
            "sub": sub,                                     # sub-scores 0-1
            "raw": {k: v for k, v in row.items() if k not in META_KEYS},
        }
        return self._state

    def update(self, s: SecondSummary) -> dict:
        """Add one second and return the new state (same as get_state())."""
        return self.update_row(s.to_row())

    def get_state(self) -> dict | None:
        """Latest state: {timestamp, t_ms, score, instant, valid, away, face_ratio, sub, raw}.
        None before the first update."""
        return self._state

    def reset(self) -> None:
        """Clear the smoothing history (e.g. at the start of a new block)."""
        self._history.clear()
        self._ewma = NAN
        self._since_valid = 0
        self._state = None


def calibration_e_stats(scorer: EngagementScorer, rows: list[dict]) -> tuple[float, float]:
    """Mean and standard deviation of E over the calibration's phase-2 seconds, scored
    with the new baseline (for policy.threshold_mode personal and the log)."""
    es = [e for e in (scorer.instant(r)[0] for r in rows) if not math.isnan(e)]
    if not es:
        return NAN, NAN
    mean = sum(es) / len(es)
    sd = math.sqrt(sum((e - mean) ** 2 for e in es) / (len(es) - 1)) if len(es) > 1 else 0.0
    return mean, sd
