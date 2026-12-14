r"""Is the detector's probability a real probability? Reliability diagram + ECE + Platt.

    python scripts/calibration_report.py "data/scripted/*_ticks.csv"
    python scripts/calibration_report.py --synthetic 6             # tooling check only

On labelled acted sessions (run_session --scripted), replayed with perception.detector = hmm,
three numbers per second are compared with the label (1 = disengaged step, transition
seconds left out):
  evidence_p     P(disengaged | this second)       evidence model alone
  p_disengaged   P(disengaged state | so far)      after the HMM
  1 - score      the rule-based score, as a pseudo-probability (perception.detector = rule)

For each: the reliability table (10 bins: mean predicted vs observed rate), ECE (expected
calibration error, 0 = perfect), Brier score, and the same after Platt scaling
(logit' = a * logit + b) fitted leave-one-person-out, so the "after" numbers are honest.

For evidence_p, Platt scaling is the same as multiplying all evidence weights by a and
setting bias' = a * bias + b, so the script prints that config change. Note: the acted
base rate (share of disengaged seconds) is not the natural one; the bias correction
moves probabilities towards the acted rate. Check on pilot data before using it in the
main study.

Output: analysis_out/calibration/reliability.png, calibration.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.analysis.detector_eval import ece, labelled  # noqa: E402
from src.analysis.logs import find_logs, load_session  # noqa: E402
from src.analysis.replay import patched, replay  # noqa: E402
from src.perception.evidence import EvidenceModel  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_detectors import load_positives  # noqa: E402


def _lg(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def platt_lopo(pids, p, y) -> tuple[np.ndarray, tuple[float, float]]:
    """Held-out Platt-scaled probabilities (leave one person out) and (a, b) on all data."""
    from sklearn.linear_model import LogisticRegression
    x = np.array([_lg(v) for v in p]).reshape(-1, 1)
    y = np.asarray(y)
    pids = np.asarray(pids)
    out = np.full(len(y), np.nan)
    for pid in sorted(set(pids)):
        tr, te = pids != pid, pids == pid
        if len(set(y[tr])) < 2:
            continue
        m = LogisticRegression(C=1e6, max_iter=1000).fit(x[tr], y[tr])
        out[te] = m.predict_proba(x[te])[:, 1]
    m = LogisticRegression(C=1e6, max_iter=1000).fit(x, y)
    return out, (float(m.coef_[0][0]), float(m.intercept_[0]))


def brier(y, p) -> float:
    pairs = [(a, b) for a, b in zip(y, p) if b == b]
    return float(np.mean([(b - a) ** 2 for a, b in pairs])) if pairs else math.nan


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--protocol", default=str(ROOT / "protocols" / "acted_v1.yaml"))
    ap.add_argument("--synthetic", type=int, default=0, metavar="N")
    ap.add_argument("--out-dir", default=str(ROOT / "analysis_out" / "calibration"))
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.synthetic:
        from src.analysis.synthetic import write_synthetic_set
        paths = write_synthetic_set(ROOT / "analysis_out" / "synthetic_logs", args.synthetic)
        print("UYARI: SENTETIK veri; sadece arac denemesi.")
    else:
        if not args.logs:
            ap.error("log verin (or --synthetic N)")
        paths = find_logs(args.logs, ROOT)
    sessions = [load_session(p) for p in paths]
    positives = load_positives(Path(args.protocol))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hmm_rows, rule_rows = [], []
    for s in sessions:
        a = replay(s, patched(cfg, {"perception.detector": "hmm"}))
        b = replay(s, patched(cfg, {"perception.detector": "rule"}))
        if a.mode == "full":
            hmm_rows += labelled(a.seconds, positives)
            rule_rows += labelled(b.seconds, positives)
    if not hmm_rows:
        print("Etiketli saniye yok.")
        return 1

    series = {
        "evidence_p": [(r["pid"], r.get("evidence_p", math.nan), r["y"]) for r in hmm_rows],
        "p_disengaged": [(r["pid"], r.get("p_disengaged", math.nan), r["y"]) for r in hmm_rows],
        "1-score (rule)": [(r["pid"], 1 - r["score"], r["y"]) for r in rule_rows],
    }
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(series), figsize=(4.2 * len(series), 4.2))
    rows_out = []
    platt_ev = None
    print(f"{'olasilik':16s} {'ECE':>6s} {'Brier':>6s} {'ECE (Platt, LOPO)':>18s} {'Brier (Platt)':>14s}   a, b")
    for ax, (name, trip) in zip(axes, series.items()):
        trip = [(p, v, y) for p, v, y in trip if v == v]
        pids, pv, yv = [t[0] for t in trip], [t[1] for t in trip], [t[2] for t in trip]
        e0, tab0 = ece(yv, pv)
        cal, (a, b) = platt_lopo(pids, pv, yv)
        e1, tab1 = ece(yv, list(cal))
        print(f"{name:16s} {e0:6.3f} {brier(yv, pv):6.3f} {e1:18.3f} {brier(yv, list(cal)):14.3f}   {a:.2f}, {b:+.2f}")
        rows_out.append({"probability": name, "ece": e0, "brier": brier(yv, pv), "ece_platt_lopo": e1,
                         "brier_platt_lopo": brier(yv, list(cal)), "platt_a": a, "platt_b": b, "n": len(yv)})
        if name == "evidence_p":
            platt_ev = (a, b)
        ax.plot([0, 1], [0, 1], color="#999", lw=0.8, ls="--")
        for tab, lab, st in ((tab0, f"ham (ECE {e0:.3f})", "o-"), (tab1, f"Platt LOPO (ECE {e1:.3f})", "s--")):
            if tab:
                ax.plot([t["mean_p"] for t in tab], [t["observed"] for t in tab], st, ms=4, label=lab)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("tahmin edilen olasilik")
        ax.set_ylabel("gozlenen ilgisiz orani")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "reliability.png", dpi=120)
    plt.close(fig)
    with open(out_dir / "calibration.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)

    if platt_ev:
        a, b = platt_ev
        ev = EvidenceModel.from_config(cfg)
        print(f"\nevidence_p icin Platt = agirliklar x {a:.3f}, bias {ev.bias:+.3f} -> {a * ev.bias + b:+.3f}")
        print("perception.evidence (once pilotta kontrol edin):")
        print(yaml.safe_dump({"bias": round(a * ev.bias + b, 3),
                              "weights": {k: round(a * v, 3) for k, v in ev.weights.items()}},
                             sort_keys=False, default_flow_style=None))
    print(f"Ciktilar: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
