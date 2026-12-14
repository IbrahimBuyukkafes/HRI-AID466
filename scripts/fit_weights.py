r"""Exploratory: which sub-score weights would predict boredom best? (validation data)

    python scripts/fit_weights.py "data/V*_ticks.csv" [--label rating|observer] [--cut 3] [--set ...]

Uses the detector-validation sessions (run_session --validation). Every segment is one
sample: the mean of each sub-score (gaze, head, eyes, yawn, fidget, au) over the segment,
recomputed with the current config by the replay (src/analysis/replay.py), and a label:
  rating   (default) boredom rating >= --cut (3) -> bored = 1
  observer the observer's "looks bored" label for the segment
A logistic regression (L2, numpy; features standardized) predicts "bored". It is
evaluated with leave-one-participant-out cross-validation (train on all others, predict
the held-out person): AUC over all held-out predictions. For comparison, the AUC of the
current engagement score (segment mean, lower = more bored) is printed.

Suggested weights: the negative coefficients on the original sub-score scale (a
sub-score whose increase lowers the boredom probability gets a weight), clipped at 0 and
normalized to sum 1. With 5-6 validation participants this is EXPLORATORY: the numbers
are printed only, never written to the config.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.analysis.logs import find_logs, load_session  # noqa: E402
from src.analysis.replay import patched, replay  # noqa: E402

SUBS = ["gaze", "head", "eyes", "yawn", "fidget", "au"]
MIN_PARTICIPANTS = 5
MIN_SEGMENTS = 40


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney, ties count 1/2). s: higher = more likely 1."""
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return math.nan
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50) -> np.ndarray:
    """L2-penalized logistic regression by Newton's method; returns [intercept, coefs...].
    The intercept is not penalized."""
    n, k = X.shape
    A = np.hstack([np.ones((n, 1)), X])
    beta = np.zeros(k + 1)
    pen = np.full(k + 1, l2)
    pen[0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ beta, -30, 30)))
        grad = A.T @ (p - y) + pen * beta
        H = A.T @ (A * (p * (1 - p))[:, None]) + np.diag(pen) + 1e-9 * np.eye(k + 1)
        step = np.linalg.solve(H, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def predict(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(beta[0] + X @ beta[1:], -30, 30)))


def prepare(train: np.ndarray, test: np.ndarray):
    """Impute NaN with the training mean, standardize with the training mean/sd."""
    mu = np.nanmean(train, axis=0)
    tr = np.where(np.isnan(train), mu, train)
    te = np.where(np.isnan(test), mu, test)
    sd = tr.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return (tr - mu) / sd, (te - mu) / sd, mu, sd


def main() -> int:
    ap = argparse.ArgumentParser(description="Exploratory logistic regression of boredom on sub-scores.")
    ap.add_argument("logs", nargs="+", help="validation sessions: data/<ID> or a pattern")
    ap.add_argument("--label", choices=["rating", "observer"], default="rating")
    ap.add_argument("--cut", type=float, default=3.0, help="rating >= cut -> bored (default 3)")
    ap.add_argument("--l2", type=float, default=1.0, help="L2 penalty (standardized features)")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg = patched(cfg, {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)})
    rows = []
    for p in find_logs(args.logs, ROOT):
        try:
            s = load_session(p)
        except FileNotFoundError as e:
            print(f"ATLANDI: {e}")
            continue
        if not s.validation:
            print(f"ATLANDI: {s.pid} dogrulama oturumu degil (boredom_rating yok)")
            continue
        if not s.has_raw:
            print(f"ATLANDI: {s.pid} ham sinyal yok (mock)")
            continue
        rows += replay(s, cfg).segment_scores

    key = "rating" if args.label == "rating" else "observer"
    data = [r for r in rows if not math.isnan(r.get(key, math.nan))]
    if not data:
        print("HATA: etiketli bolum yok (validation oturumlari gerekli).")
        return 2
    y = np.array([int(r[key] >= args.cut) if key == "rating" else int(r[key]) for r in data])
    pids = np.array([r["pid"] for r in data])
    X_all = np.array([[r.get(f"sub_{k}", math.nan) for k in SUBS] for r in data], dtype=float)
    use = [i for i, k in enumerate(SUBS) if not np.all(np.isnan(X_all[:, i]))]
    feats = [SUBS[i] for i in use]
    X_all = X_all[:, use]
    score = np.array([r["score"] for r in data], dtype=float)

    n_p = len(set(pids))
    print(f"{len(data)} bolum, {n_p} katilimci, etiket {args.label}"
          + (f" (puan >= {args.cut:g} = sikilmis)" if key == "rating" else "")
          + f": sikilmis {int(y.sum())}, sikilmamis {int(len(y) - y.sum())}")
    print(f"Ozellikler: {', '.join('sub_' + f for f in feats)}")
    if n_p < MIN_PARTICIPANTS or len(data) < MIN_SEGMENTS or min(y.sum(), len(y) - y.sum()) < 10:
        print(f"UYARI: az veri (onerilen en az {MIN_PARTICIPANTS} katilimci, {MIN_SEGMENTS} bolum, her sinifta 10). "
              "Sonuclar KESIFSEL; config'e yazilmaz, raporda boyle sunun.")
    if len(set(y)) < 2:
        print("HATA: tek sinif var, regresyon kurulamaz.")
        return 2

    cur = auc(y, -np.where(np.isnan(score), np.nanmean(score), score))
    print(f"\nMevcut skorun AUC'u (dusuk skor = sikilmis): {cur:.3f}")

    held = np.full(len(y), np.nan)
    for p in sorted(set(pids)):
        tr, te = pids != p, pids == p
        if len(set(y[tr])) < 2:
            continue
        Xtr, Xte, _, _ = prepare(X_all[tr], X_all[te])
        held[te] = predict(fit_logistic(Xtr, y[tr], args.l2), Xte)
    ok = ~np.isnan(held)
    print(f"Lojistik regresyon, katilimci-disarida-birakmali CV AUC: {auc(y[ok], held[ok]):.3f} "
          f"({int(ok.sum())} tahmin, {n_p} katman)")

    Xs, _, mu, sd = prepare(X_all, X_all)
    beta = fit_logistic(Xs, y, args.l2)
    raw = beta[1:] / sd
    print("\nTum veriyle katsayilar (sikilma log-odds'u):")
    print(f"  {'ozellik':10s} {'standart':>9s} {'ham olcek':>10s}")
    for f, b, r in zip(feats, beta[1:], raw):
        print(f"  {f:10s} {b:9.3f} {r:10.3f}")
    w = np.clip(-raw, 0, None)
    if w.sum() <= 0:
        print("\nOnerilen agirlik yok: hicbir alt skor sikilmayi beklenen yonde (negatif) tahmin etmiyor.")
    else:
        w = w / w.sum()
        cfg_w = cfg.get("weights", {})
        print("\nOnerilen normalize agirliklar (config'e YAZILMADI):")
        for f, v in zip(feats, w):
            print(f"  {f:10s} {v:.3f}   (config: {cfg_w.get(f, 0)})")
        print("Uygulamadan once replay ile kontrol edin, ornek:")
        print("  python scripts/replay.py <loglar> " + " ".join(f"--set weights.{f}={v:.3f}" for f, v in zip(feats, w)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
