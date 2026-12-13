"""Temporal model of engagement: a 3-state hidden Markov model, filtered online.

States (index order):
  0 engaged      listening
  1 drifting     attention starts to go (a transition state)
  2 disengaged   bored / looking elsewhere / gone

Observation: one number per second, the evidence logit l_t from evidence.py
(l = log(p / (1 - p)), p = P(this second looks disengaged)). Each state emits l_t
from a Student-t distribution with its own centre and scale. Student-t instead of a
Gaussian: a single extreme second (a sneeze, a tracking glitch) has heavy-tailed
likelihood under every state, so it cannot flip the state on its own, while a
sustained run of disengaged evidence still moves the belief quickly.

Online forward filtering (one step per second):
  predict:  prior_t = alpha_{t-1} @ A                      (A = transition matrix)
  update:   alpha_t = prior_t * f(l_t | state) / sum(...)   (skipped if l_t is None)
A second without a valid observation (no face, tracking failure) only does the
predict step, so the belief drifts slowly towards the stationary distribution
instead of jumping.

The output used by the rest of the system:
  score = P(engaged) + 0.5 * P(drifting)            (0-1, like the rule-based score)
so the adaptation policy (8 s below 0.4) works unchanged: score < 0.4 means roughly
"P(disengaged) is clearly higher than P(engaged)".

forecast(k): P(state at t + k) = alpha_t @ A^k, the k-second-ahead belief. With the
same matrix A this costs nothing extra; it is logged as forecast_p (P(disengaged) in
k seconds) for the forecasting analysis.

All parameters come from config perception.hmm (see config/default.yaml); fit_hmm.py
estimates them from scripted (acted) sessions.
"""

from __future__ import annotations

import math

import numpy as np

STATES = ("engaged", "drifting", "disengaged")

DEFAULT_TRANSITION = [
    [0.950, 0.045, 0.005],   # engaged    -> engaged / drifting / disengaged
    [0.060, 0.900, 0.040],   # drifting
    [0.020, 0.050, 0.930],   # disengaged
]
DEFAULT_INITIAL = [0.90, 0.09, 0.01]
DEFAULT_MEANS = [-2.2, 0.0, 2.5]      # evidence logit centre per state
DEFAULT_SCALES = [1.0, 1.2, 1.2]
DEFAULT_DF = 4.0


def _student_t_logpdf(x: float, loc: np.ndarray, scale: np.ndarray, df: float) -> np.ndarray:
    z = (x - loc) / scale
    return (math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
            - np.log(scale) - (df + 1) / 2 * np.log1p(z * z / df))


class HMMFilter:
    def __init__(self, transition=None, initial=None, means=None, scales=None, df: float = DEFAULT_DF,
                 forecast_s: int = 10):
        self.A = np.asarray(transition if transition is not None else DEFAULT_TRANSITION, dtype=float)
        self.pi = np.asarray(initial if initial is not None else DEFAULT_INITIAL, dtype=float)
        self.mu = np.asarray(means if means is not None else DEFAULT_MEANS, dtype=float)
        self.sigma = np.asarray(scales if scales is not None else DEFAULT_SCALES, dtype=float)
        self.df = float(df)
        self.forecast_s = int(forecast_s)
        self._check()
        self.A_k = np.linalg.matrix_power(self.A, max(self.forecast_s, 0))
        self.alpha = self.pi.copy()

    def _check(self) -> None:
        n = len(STATES)
        if self.A.shape != (n, n) or self.pi.shape != (n,) or self.mu.shape != (n,) or self.sigma.shape != (n,):
            raise ValueError("hmm: transition must be 3x3, initial/means/scales length 3")
        if np.any(self.A < 0) or not np.allclose(self.A.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("hmm: every transition row must be >= 0 and sum to 1")
        if np.any(self.pi < 0) or not math.isclose(float(self.pi.sum()), 1.0, abs_tol=1e-6):
            raise ValueError("hmm: initial must be >= 0 and sum to 1")
        if np.any(self.sigma <= 0) or self.df <= 0:
            raise ValueError("hmm: scales and df must be > 0")

    @classmethod
    def from_config(cls, cfg: dict) -> "HMMFilter":
        h = (cfg.get("perception") or {}).get("hmm") or {}
        return cls(h.get("transition"), h.get("initial"), h.get("means"), h.get("scales"),
                   h.get("df", DEFAULT_DF), h.get("forecast_s", 10))

    def reset(self) -> None:
        self.alpha = self.pi.copy()

    def step(self, obs: float | None) -> np.ndarray:
        """One second. obs: evidence logit, or None/NaN for a second without observation."""
        prior = self.alpha @ self.A
        if obs is None or (isinstance(obs, float) and math.isnan(obs)):
            self.alpha = prior / prior.sum()
            return self.alpha
        loglik = _student_t_logpdf(float(obs), self.mu, self.sigma, self.df)
        post = np.log(np.maximum(prior, 1e-300)) + loglik
        post = np.exp(post - post.max())
        self.alpha = post / post.sum()
        return self.alpha

    @property
    def probs(self) -> dict[str, float]:
        return {s: float(p) for s, p in zip(STATES, self.alpha)}

    @property
    def score(self) -> float:
        return float(self.alpha[0] + 0.5 * self.alpha[1])

    def forecast(self, k: int | None = None) -> np.ndarray:
        """Belief k seconds ahead (default perception.hmm.forecast_s)."""
        Ak = self.A_k if k is None or k == self.forecast_s else np.linalg.matrix_power(self.A, int(k))
        return self.alpha @ Ak

    def stationary(self) -> np.ndarray:
        w, v = np.linalg.eig(self.A.T)
        s = np.real(v[:, np.argmin(np.abs(w - 1.0))])
        return s / s.sum()
