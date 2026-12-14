"""Evidence model: how disengaged does THIS second look? (perception.detector: hmm)

For every 1-second window a logistic model gives
    logit_t = bias + sum_i w_i(context) * f_i
    p_t     = sigmoid(logit_t)  = P(this second looks disengaged)
The logit is the observation of the HMM (hmm.py); p_t is logged as evidence_p.

Features f_i (from the per-second row and the person's calibration baseline;
z = robust z-score of baseline.z(), "+" = only the part above 0):
  gaze_off     1 - gaze_on_screen                       (fraction, not z-scored)
  head         z(head_dev)+                             head turned away from the screen
  eyes         z(<eyes_feature>)+                       long eye closures
  yawn         yawn (0/1)
  fidget       z(fidget)+
  gaze_disp    z(gaze_disp)+                            eyes wander (5 s spread of gaze_h)
  nod          nod (0/1)                                head nodding: listener feedback
  smile        z(smile)+ (clipped)                      reaction, e.g. to a surprising fact
  lean_in      z(iod)+                                  face got bigger: leaning forward
  lean_back    z(iod)- (as a positive number)           leaning back
  talking      z(au_jawOpen)+                           mouth moving (answering a question)
  blink_rate   z(blink_rate)          direction unknown: weight 0 by default, logged
  blink_dur    z(blink_dur_mean)      direction unknown: weight 0 by default
  brow_down    z(mean browDown)+      effort / confusion OR boredom: weight 0 by default
  brow_up      z(browInnerUp)+        curiosity / surprise: weight 0 by default
Features whose value is NaN (e.g. an old log without that signal) contribute 0.

The default weights are PRIORS, chosen to behave like the rule-based score (at the
calibration baseline p ~ 0.1, looking away for a whole second p ~ 0.86); features
whose direction is known get small weights, the others 0. fit_evidence.py learns
the weights from labelled data (scripted sessions or validation ratings).

Context (perception.evidence.context, robot state from run_session, same in A and B):
  question_window  the robot asked a question: during the pause after it and 3 s
                   afterwards, looking away / turning the head is normal (people avert
                   their gaze while thinking), so those weights are scaled down, and
                   talking (answering) and nodding count as engagement.
  post_event       2 s after a curious/surprised expression: a smile or nod is a
                   reaction, so those weights are scaled up (responsiveness).
  speaking / idle  no change.

"Away" seconds (no face for perception.face_lost_min_s, see window.py) give
p = perception.evidence.away_p when face_lost_as_disengaged is on; other invalid
seconds give no observation (None).
"""

from __future__ import annotations

import math

NAN = float("nan")

FEATURE_NAMES = ["gaze_off", "head", "eyes", "yawn", "fidget", "gaze_disp", "nod", "smile",
                 "lean_in", "lean_back", "talking", "blink_rate", "blink_dur", "brow_down", "brow_up"]

DEFAULT_WEIGHTS = {
    "gaze_off": 4.0, "head": 0.8, "eyes": 0.8, "yawn": 1.5, "fidget": 0.4, "gaze_disp": 0.4,
    "nod": -1.0, "smile": -0.3, "lean_in": -0.2, "lean_back": 0.3,
    "talking": 0.0, "blink_rate": 0.0, "blink_dur": 0.0, "brow_down": 0.0, "brow_up": 0.0,
}
DEFAULT_BIAS = -2.2
DEFAULT_CONTEXT = {
    "question_window": {"scale": {"gaze_off": 0.3, "head": 0.3, "gaze_disp": 0.3, "fidget": 0.5, "nod": 1.5},
                        "add": {"talking": -0.6}},
    "post_event": {"scale": {"nod": 2.0, "smile": 2.0}, "add": {}},
}
CONTEXTS = ("idle", "speaking", "question_window", "post_event")
LOGIT_CLIP = 8.0
Z_FEATURE_CLIP = 4.0


def _pos(x: float) -> float:
    return NAN if math.isnan(x) else min(max(x, 0.0), Z_FEATURE_CLIP)


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return NAN


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def feature_vector(row: dict, z: dict, eyes_feature: str = "perclos_long") -> dict[str, float]:
    """The evidence features of one VALID second. row: raw per-second values; z: the
    baseline z-scores of the same second (Baseline.z(row))."""
    g = lambda k: _num(z.get(k, NAN))                                    # noqa: E731
    gaze = _num(row.get("gaze_on_screen"))
    iod = g("iod")
    brow_down = [x for x in (g("au_browDownLeft"), g("au_browDownRight")) if not math.isnan(x)]
    return {
        "gaze_off": NAN if math.isnan(gaze) else 1.0 - gaze,
        "head": _pos(g("head_dev")),
        "eyes": _pos(g(eyes_feature)),
        "yawn": _num(row.get("yawn")),
        "fidget": _pos(g("fidget")),
        "gaze_disp": _pos(g("gaze_disp")),
        "nod": _num(row.get("nod")),
        "smile": _pos(g("smile")),
        "lean_in": _pos(iod),
        "lean_back": _pos(-iod) if not math.isnan(iod) else NAN,
        "talking": _pos(g("au_jawOpen")),
        "blink_rate": max(min(g("blink_rate"), Z_FEATURE_CLIP), -Z_FEATURE_CLIP) if not math.isnan(g("blink_rate")) else NAN,
        "blink_dur": max(min(g("blink_dur_mean"), Z_FEATURE_CLIP), -Z_FEATURE_CLIP) if not math.isnan(g("blink_dur_mean")) else NAN,
        "brow_down": _pos(sum(brow_down) / len(brow_down)) if brow_down else NAN,
        "brow_up": _pos(g("au_browInnerUp")),
    }


class EvidenceModel:
    def __init__(self, weights: dict | None = None, bias: float = DEFAULT_BIAS, context: dict | None = None,
                 away_p: float = 0.95, eyes_feature: str = "perclos_long"):
        w = dict(DEFAULT_WEIGHTS)
        unknown = [k for k in (weights or {}) if k not in DEFAULT_WEIGHTS]
        if unknown:
            raise ValueError(f"evidence.weights: unknown features {unknown} (known: {FEATURE_NAMES})")
        w.update({k: float(v) for k, v in (weights or {}).items()})
        self.weights = w
        self.bias = float(bias)
        self.context_rules = DEFAULT_CONTEXT if context is None else context
        for name in self.context_rules:
            if name not in CONTEXTS:
                raise ValueError(f"evidence.context: unknown context {name!r} (known: {CONTEXTS})")
        self.away_logit = logit(float(away_p))
        self.eyes_feature = eyes_feature

    @classmethod
    def from_config(cls, cfg: dict) -> "EvidenceModel":
        p = cfg.get("perception") or {}
        e = p.get("evidence") or {}
        return cls(e.get("weights"), e.get("bias", DEFAULT_BIAS), e.get("context"),
                   e.get("away_p", 0.95), p.get("eyes_feature", "perclos_long"))

    def weights_for(self, context: str | None) -> dict[str, float]:
        w = dict(self.weights)
        rule = self.context_rules.get(context or "", None)
        if rule:
            for k, s in (rule.get("scale") or {}).items():
                w[k] = w.get(k, 0.0) * float(s)
            for k, a in (rule.get("add") or {}).items():
                w[k] = w.get(k, 0.0) + float(a)
        return w

    def logit_of(self, feats: dict[str, float], context: str | None = None) -> float:
        w = self.weights_for(context)
        x = self.bias
        for k, v in feats.items():
            if not math.isnan(v):
                x += w.get(k, 0.0) * v
        return max(-LOGIT_CLIP, min(LOGIT_CLIP, x))

    def observe(self, row: dict, z: dict | None, away: bool, context: str | None = None
                ) -> tuple[float | None, dict[str, float]]:
        """(logit or None, features) of one second. None = no observation."""
        if row.get("valid"):
            feats = feature_vector(row, z or {}, self.eyes_feature)
            return self.logit_of(feats, context), feats
        if away:
            return self.away_logit, {}
        return None, {}
