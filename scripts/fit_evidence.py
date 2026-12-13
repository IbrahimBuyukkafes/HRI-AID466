r"""Learn the evidence-model weights (perception.evidence) from labelled acted sessions.

    python scripts/fit_evidence.py "data/scripted/*_ticks.csv"
    python scripts/fit_evidence.py "data/scripted/*_ticks.csv" --C 0.3 --write-config config/fitted.yaml
    python scripts/fit_evidence.py --synthetic 6            # tooling check only

Each session is replayed with perception.detector = hmm, which gives the evidence features
of every second (src/perception/evidence.py: gaze_off, head, eyes, yawn, ... as calibrated
z-scores). A logistic regression (L2, balanced classes) predicts the label's "positive"
(protocol file: 1 = disengaged) from them; transition seconds and seconds without a face
are left out. Seconds in the question_window / post_event context are left out too
(--all-contexts keeps them), because the context rules in the config rescale the weights
there.

Reported: leave-one-person-out AUC of the fitted model next to the AUC of the weights now
in the config on the same held-out seconds (honest comparison: every person is scored by
a model that never saw them), the fitted weights, and a YAML block to paste under
perception.evidence (or --write-config writes a copy of the config with it).

With few people the weights are noisy: prefer a stronger penalty (smaller --C), and keep
the sign constraints in mind (e.g. nod and smile should not come out positive). Features
listed in --drop are fixed at 0.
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

from src.analysis.detector_eval import auc, labelled  # noqa: E402
from src.analysis.logs import find_logs, load_session  # noqa: E402
from src.analysis.replay import patched, replay  # noqa: E402
from src.perception.evidence import FEATURE_NAMES, EvidenceModel  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_detectors import load_positives  # noqa: E402


def collect(sessions, cfg: dict, positives: dict, all_contexts: bool) -> list[dict]:
    c = patched(cfg, {"perception.detector": "hmm"})
    rows = []
    for s in sessions:
        r = replay(s, c)
        if r.mode != "full":
            print(f"  {s.pid}: ham sinyal yok, atlandi")
            continue
        for x in labelled(r.seconds, positives):
            if not any(k.startswith("f_") for k in x):
                continue                                   # no face this second
            if not all_contexts and x.get("context") in ("question_window", "post_event"):
                continue
            rows.append(x)
    return rows


def matrix(rows: list[dict], feats: list[str]) -> np.ndarray:
    X = np.array([[r.get(f"f_{f}", 0.0) for f in feats] for r in rows], dtype=float)
    X[~np.isfinite(X)] = 0.0
    return X


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--protocol", default=str(ROOT / "protocols" / "acted_v1.yaml"))
    ap.add_argument("--C", type=float, default=1.0, help="inverse L2 strength (smaller = smaller weights)")
    ap.add_argument("--drop", nargs="*", default=[], help="features fixed at weight 0")
    ap.add_argument("--all-contexts", action="store_true")
    ap.add_argument("--synthetic", type=int, default=0, metavar="N")
    ap.add_argument("--write-config", default=None, metavar="YAML",
                    help="write a copy of --config with the fitted perception.evidence weights/bias")
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.synthetic:
        from src.analysis.synthetic import write_synthetic_set
        paths = write_synthetic_set(ROOT / "analysis_out" / "synthetic_logs", args.synthetic)
        print("UYARI: SENTETIK veri; agirliklar anlamsiz, sadece arac denemesi.")
    else:
        if not args.logs:
            ap.error("log verin (or --synthetic N)")
        paths = find_logs(args.logs, ROOT)
    sessions = [load_session(p) for p in paths]
    positives = load_positives(Path(args.protocol))
    rows = collect(sessions, cfg, positives, args.all_contexts)
    if not rows:
        print("Etiketli saniye yok (--scripted loglari mi?).")
        return 1
    feats = [f for f in FEATURE_NAMES if f not in set(args.drop)]
    X, y = matrix(rows, feats), np.array([r["y"] for r in rows])
    pids = np.array([r["pid"] for r in rows])
    print(f"{len(rows)} saniye, {int(y.sum())} ilgisiz, {len(set(pids))} kisi; ozellikler: {', '.join(feats)}")
    if len(set(y)) < 2:
        print("Iki sinif da gerekli.")
        return 1

    current = EvidenceModel.from_config(cfg)
    cur_logit = np.array([current.bias + sum(current.weights[f] * x for f, x in zip(feats, row)) for row in X])

    # leave-one-person-out
    held_fit, held_cur, held_y = [], [], []
    for p in sorted(set(pids)):
        tr, te = pids != p, pids == p
        if len(set(y[tr])) < 2 or te.sum() == 0:
            continue
        m = LogisticRegression(C=args.C, class_weight="balanced", max_iter=2000).fit(X[tr], y[tr])
        held_fit.extend(m.decision_function(X[te]).tolist())
        held_cur.extend(cur_logit[te].tolist())
        held_y.extend(y[te].tolist())
    if held_y:
        print(f"Kisi-disari (LOPO) AUC: ogrenilen {auc(held_y, held_fit):.3f}  |  config'teki agirliklar "
              f"{auc(held_y, held_cur):.3f}  ({len(set(pids))} kisi)")
    else:
        print("LOPO icin en az 2 kisi gerekli; sadece tum veriyle uyum yapildi.")

    m = LogisticRegression(C=args.C, class_weight="balanced", max_iter=2000).fit(X, y)
    # class_weight=balanced shifts the intercept: correct it back to the real base rate,
    # so evidence_p stays a probability (prior correction, King & Zeng 2001)
    pi = y.mean()
    bias = float(m.intercept_[0] + math.log(pi / (1 - pi)))
    w = {f: round(float(c), 3) for f, c in zip(feats, m.coef_[0])}
    for f in args.drop:
        w[f] = 0.0
    print("\nAgirliklar (pozitif = ilgisizlik kaniti):")
    for f in FEATURE_NAMES:
        flag = "  <- beklenen isaretin tersi" if (f in ("nod", "smile", "lean_in") and w.get(f, 0) > 0) or \
            (f in ("gaze_off", "head", "eyes", "yawn") and w.get(f, 0) < 0) else ""
        print(f"  {f:12s} {w.get(f, 0.0):+.3f}   (simdiki {current.weights.get(f, 0.0):+.2f}){flag}")
    print(f"  bias         {bias:+.3f}   (simdiki {current.bias:+.2f})")
    snippet = {"bias": round(bias, 3), "weights": {f: w.get(f, 0.0) for f in FEATURE_NAMES}}
    print("\nconfig/default.yaml -> perception.evidence altina:\n")
    print(yaml.safe_dump(snippet, sort_keys=False, default_flow_style=None, allow_unicode=True))
    if args.write_config:
        new = patched(cfg, {"perception.evidence.bias": snippet["bias"],
                            "perception.evidence.weights": snippet["weights"]})
        Path(args.write_config).write_text(yaml.safe_dump(new, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"Yazildi: {args.write_config} (yorumlar kopyalanmaz; default.yaml'i elle guncelleyin)")
    print("Not: HMM'in means/scales degerleri bu logit olcegine bagli; agirliklari degistirdiyseniz "
          "fit_hmm.py --supervised ile yeniden ayarlayin.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
