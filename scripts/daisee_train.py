r"""Learn evidence weights on DAiSEE (transfer to our detector), person-disjoint evaluation.

    python scripts/daisee_train.py                                  # analysis_out/daisee/daisee_seconds.csv
    python scripts/daisee_train.py --labels D:\datasets\DAiSEE\Labels\AllLabels.csv --target boredom
    python scripts/daisee_train.py --synthetic                      # tooling check only

Input: the per-second signals from daisee_extract.py and DAiSEE's label file
(ClipID,Boredom,Engagement,Confusion,Frustration, levels 0-3 per 10-s clip).

1. Subject normalisation (instead of our 30-s calibration): for every subject, median /
   1.4826*MAD of each signal over all their valid seconds, with the sigma floors of
   config perception.sigma_floor -> z-scores exactly like Baseline.z(). gaze_on_screen is
   recomputed against the subject's own median gaze direction (|gaze_h - med| <= 20 deg,
   |gaze_v - med| <= 15 deg), because there is no straight-ahead reference in DAiSEE.
2. The evidence features of every second (src/perception/evidence.py feature_vector), and
   their mean over the clip (the label is per clip), plus the share of no-face seconds.
3. Target (binary):  engagement: Engagement <= 1 (low)   boredom: Boredom >= 2 (high)
   DAiSEE is very imbalanced (few low-engagement clips): balanced class weights, AUC.
4. Logistic regression (L2), evaluated person-disjoint: GroupKFold over subjects
   (default 5 folds) and the official Train+Validation -> Test split. The weights now in
   the config are scored on the same clips for comparison.
5. Prints the weights trained on all clips as a perception.evidence block.

Use it as a PRIOR, not as the final model: DAiSEE students watch a video alone at home,
our participants sit in front of a talking robot. The bias in particular depends on the
DAiSEE base rate; keep the bias from the acted/pilot data (fit_evidence.py) and compare
weights. Transfer test: write them to a config (--write-config) and run
evaluate_detectors.py --config <that file> on the acted sessions.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.analysis.detector_eval import auc  # noqa: E402
from src.analysis.replay import patched  # noqa: E402
from src.perception.calibration import FEATURES, sigma_floors  # noqa: E402
from src.perception.evidence import FEATURE_NAMES, EvidenceModel, feature_vector  # noqa: E402

EXTRA = ["no_face"]


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load_labels(path: Path) -> dict[str, dict[str, float]]:
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            r = {k.strip(): v for k, v in r.items()}
            clip = Path(r["ClipID"].strip()).stem
            out[clip] = {k: _f(r.get(k)) for k in ("Boredom", "Engagement", "Confusion", "Frustration")}
    return out


def load_seconds(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = {k: (v if k in ("split", "subject", "clip") else _f(v)) for k, v in r.items()}
            rows.append(d)
    return rows


def subject_features(rows: list[dict], cfg: dict) -> dict[str, dict]:
    """clip -> {split, subject, feats(mean), n} using per-subject robust normalisation."""
    p = cfg["perception"]
    floors = sigma_floors(p.get("sigma_floor"), p.get("fidget_mode", "rigid_velocity"))
    zc = float(p.get("z_clip", 6.0))
    th = cfg.get("thresholds", {})
    gh_max, gv_max = float(th.get("gaze_h_max_deg", 20)), float(th.get("gaze_v_max_deg", 15))
    eyes = p.get("eyes_feature", "perclos_long")
    by_subj = defaultdict(list)
    for r in rows:
        by_subj[r["subject"]].append(r)
    clips: dict[str, dict] = {}
    for subj, rs in by_subj.items():
        valid = [r for r in rs if r.get("valid") == 1]
        if len(valid) < 10:
            continue
        med_h = float(np.nanmedian([r.get("gaze_h", math.nan) for r in valid]))
        med_v = float(np.nanmedian([r.get("gaze_v", math.nan) for r in valid]))
        for r in valid:
            gh, gv = r.get("gaze_h", math.nan), r.get("gaze_v", math.nan)
            if not (math.isnan(gh) or math.isnan(gv) or math.isnan(med_h) or math.isnan(med_v)):
                r["gaze_on_screen"] = float(abs(gh - med_h) <= gh_max and abs(gv - med_v) <= gv_max)
        mu, sd = {}, {}
        for k in FEATURES:
            v = np.array([r.get(k, math.nan) for r in valid], dtype=float)
            v = v[~np.isnan(v)]
            if len(v) == 0:
                continue
            m = float(np.median(v))
            mu[k] = m
            sd[k] = max(float(1.4826 * np.median(np.abs(v - m))), floors.get(k, 0.001))
        for r in rs:
            c = clips.setdefault(r["clip"], {"split": r["split"], "subject": subj, "f": defaultdict(list), "n": 0,
                                             "no_face": 0})
            c["n"] += 1
            if r.get("valid") != 1:
                c["no_face"] += 1
                continue
            z = {k: max(-zc, min(zc, (r[k] - mu[k]) / sd[k])) for k in mu if not math.isnan(r.get(k, math.nan))}
            for k, v in feature_vector(r, z, eyes).items():
                if not math.isnan(v):
                    c["f"][k].append(v)
    out = {}
    for clip, c in clips.items():
        feats = {k: (float(np.mean(c["f"][k])) if c["f"].get(k) else 0.0) for k in FEATURE_NAMES}
        feats["no_face"] = c["no_face"] / max(1, c["n"])
        out[clip] = {"split": c["split"], "subject": c["subject"], "feats": feats}
    return out


def target_of(lab: dict, target: str) -> int | None:
    if target == "engagement":
        v = lab.get("Engagement", math.nan)
        return None if math.isnan(v) else int(v <= 1)
    v = lab.get("Boredom", math.nan)
    return None if math.isnan(v) else int(v >= 2)


def write_synthetic(out_csv: Path, labels_csv: Path, n_subj: int = 20, clips: int = 12, seed: int = 0) -> None:
    """Fake daisee_seconds.csv + labels (tooling check)."""
    from src.datalog.session_logger import RAW_SIGNALS
    rng = random.Random(seed)
    cols = ["split", "subject", "clip", "second", "valid", "face_ratio", "n_frames"] + RAW_SIGNALS
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f, open(labels_csv, "w", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        g.write("ClipID,Boredom,Engagement,Confusion,Frustration\n")
        for s in range(n_subj):
            subj = f"{500000 + s}"
            split = "Test" if s % 5 == 0 else "Train"
            for c in range(clips):
                clip = f"{subj}{c:04d}"
                eng = rng.choices([0, 1, 2, 3], [0.05, 0.1, 0.45, 0.4])[0]
                low = eng <= 1
                g.write(f"{clip}.avi,{rng.randint(0, 3)},{eng},0,0\n")
                for k in range(10):
                    off = low and rng.random() < 0.6
                    row = {c2: "" for c2 in cols}
                    row.update(split=split, subject=subj, clip=clip, second=k, valid=int(rng.random() > 0.03),
                               face_ratio=1, n_frames=15, gaze_h=rng.gauss(30 if off else 0, 5),
                               gaze_v=rng.gauss(-10 if off else 0, 4), head_dev=abs(rng.gauss(15 if off else 4, 3)),
                               perclos=abs(rng.gauss(0.05, 0.03)), perclos_long=abs(rng.gauss(0.1 if low else 0.0, 0.05)),
                               yawn=int(rng.random() < (0.1 if low else 0.01)), fidget=abs(rng.gauss(0.03, 0.01)),
                               iod=rng.gauss(0.12, 0.003), smile=abs(rng.gauss(0.05, 0.02)), nod=0,
                               nod_energy=abs(rng.gauss(0.5, 0.2)), blink_rate=abs(rng.gauss(15, 3)),
                               blink_dur_mean=abs(rng.gauss(0.15, 0.03)), gaze_disp=abs(rng.gauss(5 if low else 3, 1)),
                               au_jawOpen=abs(rng.gauss(0.05, 0.02)))
                    w.writerow(row)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", default=str(ROOT / "analysis_out" / "daisee" / "daisee_seconds.csv"))
    ap.add_argument("--labels", default=None, help="DAiSEE Labels/AllLabels.csv")
    ap.add_argument("--target", choices=["engagement", "boredom"], default="engagement")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--no-extra", action="store_true", help="leave out no_face (not in our evidence model)")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--write-config", default=None, metavar="YAML",
                    help="config copy with the DAiSEE weights (bias kept from --config)")
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seconds_csv = Path(args.seconds)
    labels_csv = Path(args.labels) if args.labels else None
    if args.synthetic:
        seconds_csv = ROOT / "analysis_out" / "daisee_synthetic" / "daisee_seconds.csv"
        labels_csv = seconds_csv.parent / "AllLabels.csv"
        write_synthetic(seconds_csv, labels_csv)
        print("UYARI: SENTETIK veri; sadece arac denemesi.")
    if labels_csv is None or not labels_csv.exists():
        ap.error("--labels <DAiSEE>/Labels/AllLabels.csv gerekli")
    if not seconds_csv.exists():
        ap.error(f"{seconds_csv} yok: once daisee_extract.py")

    labels = load_labels(labels_csv)
    clips = subject_features(load_seconds(seconds_csv), cfg)
    feats = FEATURE_NAMES + ([] if args.no_extra else EXTRA)
    data = [(c, d, target_of(labels[c], args.target)) for c, d in clips.items() if c in labels]
    data = [x for x in data if x[2] is not None]
    if not data:
        print("Etiketle eslesen klip yok (ClipID'ler tutuyor mu?).")
        return 1
    X = np.array([[d["feats"].get(f, 0.0) for f in feats] for _, d, _ in data])
    y = np.array([t for _, _, t in data])
    groups = np.array([d["subject"] for _, d, _ in data])
    split = np.array([d["split"] for _, d, _ in data])
    print(f"{len(data)} klip, {len(set(groups))} kisi, hedef {args.target}: {int(y.sum())} pozitif "
          f"({100 * y.mean():.1f}%)")
    if len(set(y)) < 2:
        print("Iki sinif da gerekli.")
        return 1

    ev = EvidenceModel.from_config(cfg)
    cur = np.array([ev.bias + sum(ev.weights.get(f, 0.0) * x for f, x in zip(feats, row)) for row in X])

    def model():
        return LogisticRegression(C=args.C, class_weight="balanced", max_iter=3000)

    nf = min(args.folds, len(set(groups)))
    held = np.full(len(y), np.nan)
    fold_auc = []
    for tr, te in GroupKFold(n_splits=nf).split(X, y, groups):
        if len(set(y[tr])) < 2:
            continue
        m = model().fit(X[tr], y[tr])
        held[te] = m.decision_function(X[te])
        fold_auc.append(auc(y[te].tolist(), held[te].tolist()))
    ok = ~np.isnan(held)
    print(f"GroupKFold ({nf} kat, kisi-ayrik) AUC: ogrenilen {auc(y[ok].tolist(), held[ok].tolist()):.3f} "
          f"(katlar {', '.join(f'{a:.2f}' for a in fold_auc)})  |  config agirliklari "
          f"{auc(y.tolist(), cur.tolist()):.3f}")
    tr = np.isin(split, ["Train", "Validation"])
    te = split == "Test"
    if tr.any() and te.any() and len(set(y[tr])) == 2 and len(set(y[te])) == 2:
        m = model().fit(X[tr], y[tr])
        print(f"Resmi ayirim (Train+Validation -> Test) AUC: {auc(y[te].tolist(), m.decision_function(X[te]).tolist()):.3f}"
              f"  |  config agirliklari {auc(y[te].tolist(), cur[te].tolist()):.3f}")

    m = model().fit(X, y)
    w = {f: round(float(c), 3) for f, c in zip(feats, m.coef_[0])}
    print("\nDAiSEE agirliklari (klip ortalamasi uzerinde; pozitif = ilgisizlik kaniti):")
    for f in feats:
        print(f"  {f:12s} {w[f]:+.3f}   (config {ev.weights.get(f, 0.0):+.2f})")
    snippet = {"weights": {f: w.get(f, 0.0) for f in FEATURE_NAMES}}
    print("\nperception.evidence.weights (bias config'tekinde kalsin; fit_evidence.py / pilot ile ayarlayin):\n")
    print(yaml.safe_dump(snippet, sort_keys=False, default_flow_style=None))
    if args.write_config:
        new = patched(cfg, {"perception.evidence.weights": snippet["weights"]})
        Path(args.write_config).write_text(yaml.safe_dump(new, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"Yazildi: {args.write_config}  ->  python scripts/evaluate_detectors.py \"data/scripted/*_ticks.csv\" "
              f"--config {args.write_config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
