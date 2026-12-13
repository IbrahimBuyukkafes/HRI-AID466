r"""Compare detectors on labelled acted sessions (run_session --scripted).

    python scripts/evaluate_detectors.py "data/scripted/*_ticks.csv"
    python scripts/evaluate_detectors.py "data/scripted/*_ticks.csv" --variant hmm_tau=perception.detector=hmm,perception.hmm.forecast_s=5
    python scripts/evaluate_detectors.py --synthetic 6        # tooling check on simulated data only

Every session is replayed (src/analysis/replay.py: calibration recomputed from the logged
calibration phase, then the raw per-second signals through the detector) once per
variant. Default variants:
  rule        config/default.yaml with perception.detector = rule (the current score)
  hmm         perception.detector = hmm (evidence model + HMM + robot context)
  hmm_noctx   hmm without the context rules (shows what the robot context adds)
--variant name=key=value,key=value adds one (keys as in --set of replay.py).

Metrics (src/analysis/detector_eval.py), pooled over sessions, transition seconds left out:
AUC, AUC per disengaged label vs engaged seconds, mean score / % below the threshold per
label (thinking / answering are hard negatives: they should NOT go low), median latency
until the score is below the threshold and until a policy flag would fire, missed
episodes, false alarms per minute of engaged time, ECE of the probabilities, and the
forecast AUC (probability at t for "disengaged at t + 10 s") of forecast_p vs the
current score.

Leave-one-person-out: only the fitted parameters (fit_evidence.py) need it; this script
uses the parameters in the config as they are, so if those were fitted on the same
sessions, the numbers are optimistic. Use --exclude to leave sessions out.

Outputs (analysis_out/detectors/): summary.csv, per_label.csv, report.md,
roc.png, timeline_<ID>.png (score of every variant over time with the label steps).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.analysis.detector_eval import auc, evaluate, labelled, roc_points  # noqa: E402
from src.analysis.logs import find_logs, load_session  # noqa: E402
from src.analysis.replay import patched, replay  # noqa: E402

DEFAULT_VARIANTS = {
    "rule": {"perception.detector": "rule"},
    "hmm": {"perception.detector": "hmm"},
    "hmm_noctx": {"perception.detector": "hmm", "perception.evidence.context": {}},
}
LABEL_COLORS = {"engaged": "#e8f5e9", "phone": "#ffcdd2", "look_away": "#ffe0b2", "drowsy": "#e1bee7",
                "thinking": "#bbdefb", "answering": "#b2ebf2", "lean_back": "#fff9c4"}


def parse_variant(s: str) -> tuple[str, dict]:
    if "=" not in s:
        raise SystemExit(f"--variant needs name=key=value,..., got {s!r}")
    name, rest = s.split("=", 1)
    patch = {}
    for kv in rest.split(","):
        if "=" not in kv:
            raise SystemExit(f"--variant {name}: {kv!r} is not key=value")
        k, v = kv.split("=", 1)
        patch[k.strip()] = yaml.safe_load(v)
    return name.strip(), patch


def load_positives(path: Path) -> dict[str, int]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    out: dict[str, int] = {}
    for st in data.get("steps") or []:
        lab, pos = st["label"], int(st["positive"])
        if out.get(lab, pos) != pos:
            raise SystemExit(f"{path.name}: label {lab!r} is both positive and negative")
        out[lab] = pos
    return out


def fmt(v, nd=2) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", help='IDs, data/scripted/<ID> or globs like "data/scripted/*_ticks.csv"')
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--protocol", default=str(ROOT / "protocols" / "acted_v1.yaml"),
                    help="which labels count as disengaged (positive: 1)")
    ap.add_argument("--variant", action="append", default=[], help="name=key=value,... (repeatable)")
    ap.add_argument("--only", nargs="*", default=None, help="run only these variant names")
    ap.add_argument("--exclude", nargs="*", default=[], help="participant IDs to leave out")
    ap.add_argument("--synthetic", type=int, default=0, metavar="N",
                    help="simulate N acted sessions (tooling check; the numbers mean nothing)")
    ap.add_argument("--out-dir", default=str(ROOT / "analysis_out" / "detectors"))
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        from src.analysis.synthetic import write_synthetic_set
        paths = write_synthetic_set(out_dir / "synthetic_logs", args.synthetic)
        print(f"UYARI: {args.synthetic} SENTETIK oturum ({out_dir / 'synthetic_logs'}). "
              f"Sonuclar sadece araclarin calistigini gosterir, dedektor hakkinda bir sey soylemez.")
    else:
        if not args.logs:
            ap.error("log verin (or --synthetic N)")
        paths = find_logs(args.logs, ROOT)
    sessions = [load_session(p) for p in paths]
    sessions = [s for s in sessions if s.pid not in set(args.exclude)]
    sessions = [s for s in sessions if any(t.get("label") for t in s.ticks)] or sessions
    if not sessions:
        print("Oturum bulunamadi.")
        return 1
    if not any(any(t.get("label") for t in s.ticks) for s in sessions):
        print("UYARI: loglarda label yok (--scripted ile kaydedilmemis). Metrikler hesaplanamaz.")
        return 1
    positives = load_positives(Path(args.protocol))

    variants = dict(DEFAULT_VARIANTS)
    for v in args.variant:
        n, p = parse_variant(v)
        variants[n] = p
    if args.only:
        variants = {k: v for k, v in variants.items() if k in args.only}

    thr = float(cfg["policy"]["threshold"])
    low_s = float(cfg["policy"]["low_duration_s"])
    leaky = cfg["policy"].get("counter", "leaky") == "leaky"
    all_rows: dict[str, list[dict]] = {}
    results: dict[str, dict] = {}
    per_session: list[dict] = []
    for name, patch in variants.items():
        c = patched(cfg, patch)
        rows = []
        for s in sessions:
            r = replay(s, c)
            if r.mode != "full":
                print(f"  {s.pid}: ham sinyal yok, atlandi ({'; '.join(r.notes)})")
                continue
            rows.extend(r.seconds)
            m = evaluate(r.seconds, positives, thr, low_s, leaky)
            per_session.append({"variant": name, "pid": s.pid, "auc": m["auc"],
                                "false_alarms_per_min": m["false_alarms_per_min"],
                                "latency_flag_s": m["latency_flag_s"], "missed": m["missed"]})
        all_rows[name] = rows
        results[name] = evaluate(rows, positives, thr, low_s, leaky)

    # --- print + write -------------------------------------------------------------------
    keys = ["auc", "latency_low_s", "latency_flag_s", "missed", "episodes_pos", "false_alarms_per_min",
            "ece_1-score", "ece_evidence_p", "ece_p_disengaged", "forecast_auc_now", "forecast_auc"]
    print(f"\n{len(sessions)} oturum; esik {thr}, low_duration_s {low_s}, sayac {'leaky' if leaky else 'reset'}")
    print(f"{'varyant':12s} " + " ".join(f"{k[:14]:>14s}" for k in keys))
    for n, m in results.items():
        print(f"{n:12s} " + " ".join(f"{fmt(m.get(k, math.nan)):>14s}" for k in keys))
    labels = sorted({lab for m in results.values() for lab in m["per_label"]},
                    key=lambda x: (positives.get(x, 2), x))
    print("\nEtiket basina ort skor / esik alti % (thinking ve answering dusmemeli):")
    print(f"{'varyant':12s} " + " ".join(f"{lab[:12]:>16s}" for lab in labels))
    for n, m in results.items():
        cells = []
        for lab in labels:
            d = m["per_label"].get(lab)
            cells.append(f"{fmt(d['mean'])}/{fmt(d['low_pct'], 0)}%" if d else "-")
        print(f"{n:12s} " + " ".join(f"{c:>16s}" for c in cells))

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant"] + keys + [f"auc_{k}" for k in positives if positives[k] == 1])
        for n, m in results.items():
            w.writerow([n] + [m.get(k, "") for k in keys]
                       + [m["auc_by_label"].get(k, "") for k in positives if positives[k] == 1])
    with open(out_dir / "per_label.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "label", "positive", "n", "mean_score", "low_pct"])
        for n, m in results.items():
            for lab, d in m["per_label"].items():
                w.writerow([n, lab, positives.get(lab, ""), d["n"], d["mean"], d["low_pct"]])
    with open(out_dir / "per_session.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_session[0]) if per_session else ["variant"])
        w.writeheader()
        w.writerows(per_session)
    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write(f"# Dedektor karsilastirmasi\n\n{len(sessions)} oturum: {', '.join(s.pid for s in sessions)}"
                + (" (SENTETIK)" if args.synthetic else "") + f"\n\nEsik {thr}, low_duration_s {low_s}.\n\n")
        f.write("| varyant | " + " | ".join(keys) + " |\n|" + "---|" * (len(keys) + 1) + "\n")
        for n, m in results.items():
            f.write(f"| {n} | " + " | ".join(fmt(m.get(k, math.nan)) for k in keys) + " |\n")
        f.write("\n## Etiket basina ortalama skor / esik alti %\n\n| varyant | " + " | ".join(labels)
                + " |\n|" + "---|" * (len(labels) + 1) + "\n")
        for n, m in results.items():
            f.write(f"| {n} | " + " | ".join(
                f"{fmt(m['per_label'][lab]['mean'])} / {fmt(m['per_label'][lab]['low_pct'], 0)}%"
                if lab in m["per_label"] else "-" for lab in labels) + " |\n")
        f.write("\nVaryantlar:\n\n" + "\n".join(f"- {n}: {p}" for n, p in variants.items()) + "\n")

    if not args.no_plots:
        _plots(all_rows, positives, sessions, out_dir, thr)
    print(f"\nCiktilar: {out_dir}")
    return 0


def _plots(all_rows: dict[str, list[dict]], positives: dict[str, int], sessions, out_dir: Path, thr: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    for n, rows in all_rows.items():
        lab = labelled(rows, positives)
        y = [r["y"] for r in lab]
        s = [1.0 - r["score"] if r.get("score") == r.get("score") else math.nan for r in lab]
        fpr, tpr = roc_points(y, s)
        ax.plot(fpr, tpr, label=f"{n} (AUC {fmt(auc(y, s))})")
    ax.plot([0, 1], [0, 1], color="#999", lw=0.8, ls="--")
    ax.set_xlabel("yanlis alarm orani (ilgili saniyeler)")
    ax.set_ylabel("yakalama orani (ilgisiz saniyeler)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("ROC (gecis saniyeleri haric)")
    fig.tight_layout()
    fig.savefig(out_dir / "roc.png", dpi=120)
    plt.close(fig)

    for s in sessions:
        fig, ax = plt.subplots(figsize=(12, 3.2))
        first = next(iter(all_rows.values()))
        mine = [r for r in first if r["pid"] == s.pid]
        if not mine:
            plt.close(fig)
            continue
        start, cur_lab = mine[0]["t"], None
        for r in mine + [{"t": mine[-1]["t"] + 1, "label": None}]:
            if r["label"] != cur_lab:
                if cur_lab:
                    ax.axvspan(start, r["t"], color=LABEL_COLORS.get(cur_lab, "#eee"), lw=0)
                    ax.text((start + r["t"]) / 2, 1.02, cur_lab, ha="center", va="bottom", fontsize=7)
                start, cur_lab = r["t"], r["label"]
        for n, rows in all_rows.items():
            mr = [r for r in rows if r["pid"] == s.pid]
            ax.plot([r["t"] for r in mr], [r["score"] for r in mr], label=n, lw=1.2)
            if n == "hmm":
                ax.plot([r["t"] for r in mr], [1 - r.get("forecast_p", math.nan) for r in mr],
                        label="hmm: 1 - forecast_p", lw=0.8, ls=":")
        ax.axhline(thr, color="#c62828", lw=0.8, ls="--")
        ax.set_ylim(-0.02, 1.12)
        ax.set_xlabel("oturum zamani (sn)")
        ax.set_ylabel("ilgi skoru")
        ax.legend(loc="lower left", fontsize=7, ncol=4)
        ax.set_title(s.pid, fontsize=9, loc="left")
        fig.tight_layout()
        fig.savefig(out_dir / f"timeline_{s.pid}.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
