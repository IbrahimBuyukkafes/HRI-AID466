"""Offline estimation of the engagement HMM (src/perception/hmm.py).

- fit_em(): Baum-Welch (EM) on unlabelled evidence-logit sequences with Student-t
  emissions (ECM: the t distribution as a scale mixture of Gaussians, fixed df).
  None / NaN observations are "missing": the forward-backward pass only predicts there.
- supervised_emissions(): centres/scales of the engaged and disengaged states from
  labelled seconds (acted sessions); drifting = in between.
- log_likelihood(): of sequences under given parameters (to compare fits).

The order of the states is kept by sorting the means after every EM step (engaged =
lowest logit, disengaged = highest).
"""

from __future__ import annotations

import math

import numpy as np

from src.perception.hmm import _student_t_logpdf


def _emis(x, mu, sigma, df) -> np.ndarray:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return np.ones(len(mu))
    return np.exp(_student_t_logpdf(float(x), mu, sigma, df))


def forward_backward(seq, A, pi, mu, sigma, df):
    """Scaled forward-backward. Returns gamma (T x K), xi_sum (K x K), log-likelihood."""
    T, K = len(seq), len(pi)
    B = np.array([_emis(x, mu, sigma, df) for x in seq]) + 1e-300
    alpha = np.zeros((T, K))
    c = np.zeros(T)
    alpha[0] = pi * B[0]
    c[0] = alpha[0].sum()
    alpha[0] /= c[0]
    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ A) * B[t]
        c[t] = alpha[t].sum()
        alpha[t] /= c[t]
    beta = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    xi = np.zeros((K, K))
    for t in range(T - 1):
        x = (alpha[t][:, None] * A) * (B[t + 1] * beta[t + 1])[None, :] / c[t + 1]
        xi += x
    return gamma, xi, float(np.log(c).sum())


def log_likelihood(seqs, A, pi, mu, sigma, df) -> float:
    return sum(forward_backward(s, np.asarray(A), np.asarray(pi), np.asarray(mu), np.asarray(sigma), df)[2]
               for s in seqs if len(s))


def fit_em(seqs, A, pi, mu, sigma, df: float = 4.0, n_iter: int = 50, tol: float = 1e-3,
           fix_emissions: bool = False, min_scale: float = 0.3, min_self: float = 0.5) -> dict:
    """Baum-Welch with Student-t emissions. seqs: list of lists of logits (None = missing)."""
    A, pi = np.array(A, float), np.array(pi, float)
    mu, sigma = np.array(mu, float), np.array(sigma, float)
    seqs = [list(s) for s in seqs if len(s) > 1]
    history = []
    for _ in range(n_iter):
        A_num = np.zeros_like(A)
        pi_num = np.zeros_like(pi)
        wx = np.zeros(len(mu))
        w = np.zeros(len(mu))
        g_sum = np.zeros(len(mu))
        obs_cache = []
        ll = 0.0
        for s in seqs:
            gamma, xi, l = forward_backward(s, A, pi, mu, sigma, df)
            ll += l
            A_num += xi
            pi_num += gamma[0]
            obs_cache.append((s, gamma))
            for x, g in zip(s, gamma):
                if x is None or (isinstance(x, float) and math.isnan(x)):
                    continue
                z = (x - mu) / sigma
                u = (df + 1) / (df + z * z)                    # latent precision weight
                wx += g * u * x
                w += g * u
                g_sum += g
        history.append(ll)
        A = A_num / A_num.sum(axis=1, keepdims=True)
        for k in range(len(A)):                                # keep states persistent
            if A[k, k] < min_self:
                A[k] = A[k] * (1 - min_self) / max(1e-12, A[k].sum() - A[k, k])
                A[k, k] = min_self
        pi = pi_num / pi_num.sum()
        if not fix_emissions and np.all(w > 0):
            mu = wx / w
            var = np.zeros(len(mu))
            for s, gamma in obs_cache:
                for x, g in zip(s, gamma):
                    if x is None or (isinstance(x, float) and math.isnan(x)):
                        continue
                    z = (x - mu) / sigma
                    u = (df + 1) / (df + z * z)
                    var += g * u * (x - mu) ** 2
            sigma = np.maximum(np.sqrt(var / np.maximum(g_sum, 1e-12)), min_scale)
            order = np.argsort(mu)
            if not np.array_equal(order, np.arange(len(mu))):
                mu, sigma, pi = mu[order], sigma[order], pi[order]
                A = A[np.ix_(order, order)]
        if len(history) > 1 and abs(history[-1] - history[-2]) < tol * max(1.0, abs(history[-2])):
            break
    return {"transition": A.tolist(), "initial": pi.tolist(), "means": mu.tolist(), "scales": sigma.tolist(),
            "df": df, "log_likelihood": history[-1] if history else float("nan"), "history": history}


def supervised_emissions(logits_engaged, logits_disengaged, min_scale: float = 0.3) -> tuple[list, list]:
    """Robust (median, 1.4826*MAD) centres/scales; drifting halfway, with the wider scale."""
    def rob(v):
        v = np.asarray([x for x in v if x is not None and not math.isnan(x)], float)
        if len(v) < 5:
            raise ValueError("too few labelled seconds")
        med = float(np.median(v))
        return med, max(min_scale, float(1.4826 * np.median(np.abs(v - med))))
    m0, s0 = rob(logits_engaged)
    m2, s2 = rob(logits_disengaged)
    return [m0, (m0 + m2) / 2, m2], [s0, max(s0, s2), s2]
