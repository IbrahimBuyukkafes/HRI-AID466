"""Metrics for comparing detectors on labelled (acted / --scripted) sessions.

All functions take the per-second rows of src.analysis.replay.ReplayResult.seconds
(keys: pid, t, score, label, label_transition, ... and for the HMM detector evidence_p,
p_disengaged, forecast_p). "positive" = the label counts as disengaged (protocol file,
positive: 1); transition seconds (label_transition = 1) are left out of every metric.

- auc            P(score of a random disengaged second < score of a random engaged one)
- latency        per disengaged episode: seconds from the step start until the score first
                 falls below the threshold, and until a policy flag would fire (leaky
                 counter reaching low_duration_s); missed = never within the episode
- false alarms   policy flags that fire during engaged steps, per minute of engaged time
- ece            expected calibration error of a probability column (10 equal-width bins)
- forecast       AUC of a probability at t for "disengaged at t + h"
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

NAN = float("nan")


def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def auc(y: list[int], s: list[float]) -> float:
    """Area under the ROC curve of score s for label y=1 (Mann-Whitney, ties = 0.5)."""
    pairs = [(a, b) for a, b in zip(y, s) if _ok(b)]
    pos = [b for a, b in pairs if a == 1]
    neg = [b for a, b in pairs if a == 0]
    if not pos or not neg:
        return NAN
    allv = np.array(pos + neg, dtype=float)
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):                       # average ranks for ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def roc_points(y: list[int], s: list[float], n: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """(fpr, tpr) for thresholds over the range of s (higher s = more positive)."""
    pairs = [(a, b) for a, b in zip(y, s) if _ok(b)]
    if not pairs:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])
    ya = np.array([a for a, _ in pairs])
    sa = np.array([b for _, b in pairs], dtype=float)
    thr = np.unique(np.concatenate([[-np.inf], np.quantile(sa, np.linspace(0, 1, n)), [np.inf]]))[::-1]
    P, N = max(1, ya.sum()), max(1, (1 - ya).sum())
    tpr = np.array([((sa >= t) & (ya == 1)).sum() / P for t in thr])
    fpr = np.array([((sa >= t) & (ya == 0)).sum() / N for t in thr])
    return fpr, tpr


def ece(y: list[int], p: list[float], bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error and the reliability table (bin, n, mean p, observed rate)."""
    pairs = [(a, min(max(b, 0.0), 1.0)) for a, b in zip(y, p) if _ok(b)]
    if not pairs:
        return NAN, []
    table, total, n_all = [], 0.0, len(pairs)
    for k in range(bins):
        lo, hi = k / bins, (k + 1) / bins
        inb = [(a, b) for a, b in pairs if (lo <= b < hi) or (k == bins - 1 and b == 1.0)]
        if not inb:
            continue
        mp = float(np.mean([b for _, b in inb]))
        obs = float(np.mean([a for a, _ in inb]))
        total += len(inb) / n_all * abs(mp - obs)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": len(inb), "mean_p": mp, "observed": obs})
    return float(total), table


def labelled(rows: list[dict], positives: dict[str, int]) -> list[dict]:
    """Rows with a known label outside transitions, with y (1 = disengaged) added."""
    out = []
    for r in rows:
        lab = r.get("label") or ""
        if not lab or lab not in positives or r.get("label_transition") == 1:
            continue
        out.append(dict(r, y=int(positives[lab])))
    return out


def episodes(rows: list[dict]) -> list[list[dict]]:
    """Consecutive runs of the same label (transition seconds included) per pid and block."""
    eps: list[list[dict]] = []
    prev = None
    for r in rows:
        key = (r.get("pid"), r.get("block"), r.get("label"))
        if not r.get("label"):
            prev = None
            continue
        if prev is not None and key == prev and r["t"] - eps[-1][-1]["t"] <= 1.5:
            eps[-1].append(r)
        else:
            eps.append([r])
        prev = key
    return eps


def flag_times(rows: list[dict], threshold: float, low_duration_s: float, leaky: bool = True) -> list[float]:
    """Times a policy flag would fire on this score sequence (counter reset after a flag,
    as after an adaptation). NaN seconds leave the counter unchanged."""
    out, run, prev_key = [], 0.0, None
    for r in rows:
        key = (r.get("pid"), r.get("block"))
        if key != prev_key:
            run, prev_key = 0.0, key
        s = r.get("score", NAN)
        if not _ok(s):
            continue
        if s < threshold:
            run += 1.0
            if run >= low_duration_s:
                out.append(r["t"])
                run = 0.0
        else:
            run = max(0.0, run - 1.0) if leaky else 0.0
    return out


def evaluate(rows: list[dict], positives: dict[str, int], threshold: float = 0.4,
             low_duration_s: float = 8.0, leaky: bool = True, horizon_s: int = 10) -> dict:
    """All metrics of one detector variant over the given per-second rows."""
    lab = labelled(rows, positives)
    y = [r["y"] for r in lab]
    neg_score = [1.0 - r["score"] if _ok(r.get("score")) else NAN for r in lab]
    res: dict = {"n_seconds": len(lab), "n_pos": int(sum(y)), "auc": auc(y, neg_score)}
    # per-label mean score and % below threshold
    by: dict[str, list[float]] = defaultdict(list)
    for r in lab:
        if _ok(r.get("score")):
            by[r["label"]].append(r["score"])
    res["per_label"] = {k: {"mean": float(np.mean(v)), "low_pct": 100.0 * float(np.mean(np.array(v) < threshold)),
                            "n": len(v)} for k, v in by.items()}
    # AUC of each disengaged label against the engaged seconds only
    res["auc_by_label"] = {}
    for k, pos in positives.items():
        if pos != 1:
            continue
        sub = [r for r in lab if r["label"] == k or r["y"] == 0]
        res["auc_by_label"][k] = auc([r["y"] for r in sub],
                                     [1.0 - r["score"] if _ok(r.get("score")) else NAN for r in sub])
    # latency + false alarms
    flags = flag_times(rows, threshold, low_duration_s, leaky)
    lat_low, lat_flag, missed = [], [], 0
    neg_seconds, fa = 0, 0
    for ep in episodes(rows):
        labl = ep[0]["label"]
        if labl not in positives:
            continue
        t0, t1 = ep[0]["t"] - 1.0, ep[-1]["t"]
        if positives[labl] == 1:
            first_low = next((r["t"] - t0 for r in ep if _ok(r.get("score")) and r["score"] < threshold), None)
            first_flag = next((f - t0 for f in flags if t0 < f <= t1
                               and any(r["t"] == f for r in ep)), None)
            if first_low is not None:
                lat_low.append(first_low)
            if first_flag is not None:
                lat_flag.append(first_flag)
            else:
                missed += 1
        else:
            core = [r for r in ep if r.get("label_transition") != 1]
            neg_seconds += len(core)
            ts = {r["t"] for r in core}
            fa += sum(1 for f in flags if f in ts)
    n_pos_eps = sum(1 for ep in episodes(rows) if positives.get(ep[0]["label"]) == 1)
    res.update(latency_low_s=float(np.median(lat_low)) if lat_low else NAN,
               latency_flag_s=float(np.median(lat_flag)) if lat_flag else NAN,
               episodes_pos=n_pos_eps, missed=missed,
               false_alarms_per_min=60.0 * fa / neg_seconds if neg_seconds else NAN, false_alarms=fa)
    # calibration of a probability of "disengaged"
    for col in ("evidence_p", "p_disengaged"):
        if any(_ok(r.get(col)) for r in lab):
            e, _ = ece(y, [r.get(col, NAN) for r in lab])
            res[f"ece_{col}"] = e
    e, _ = ece(y, neg_score)
    res["ece_1-score"] = e
    # forecasting: probability at t vs label at t + horizon
    idx = {(r.get("pid"), r.get("block"), round(r["t"])): r for r in lab}
    fut_y, now_p, fc_p = [], [], []
    for r in lab:
        fut = idx.get((r.get("pid"), r.get("block"), round(r["t"]) + horizon_s))
        if fut is None:
            continue
        fut_y.append(fut["y"])
        now_p.append(1.0 - r["score"] if _ok(r.get("score")) else NAN)
        fc_p.append(r.get("forecast_p", NAN))
    res["forecast_auc_now"] = auc(fut_y, now_p)
    res["forecast_auc"] = auc(fut_y, fc_p) if any(_ok(x) for x in fc_p) else NAN
    return res
