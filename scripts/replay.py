r"""Replay logged sessions with other settings and compare old vs new.

    python scripts/replay.py data/T10 [data/P01 ...] [--set policy.threshold=0.35 ...]
    python scripts/replay.py "data/*_ticks.csv" --grid policy.threshold=0.3,0.35,0.4 --grid perception.ewma_tau_s=2,4,6

For each session the raw per-second signals of the tick log go again through the
calibration (recomputed from the logged calibration phase), the EngagementScorer and
the AdaptationPolicy (src/analysis/replay.py), twice:
  eski = config/default.yaml with the old behaviour of every replayable setting
         (moving average, reset counter, mean/std baseline, all AUs, no face-lost rule,
         1-s PERCLOS, fixed threshold; src/analysis/replay.py LEGACY)
  yeni = config/default.yaml plus every --set
and prints, per block, the logged run next to both: mean score, % of seconds below the
threshold, flags, adaptations (in A blocks: how many the policy WOULD have made), away
seconds and the correlation with the logged score.

Validation sessions (run_session --validation): the per-segment mean score is correlated
with the boredom ratings (Spearman rho) and the observer labels (point-biserial r),
pooled over all given sessions. Claim 0 (proposal Sec. 3): rho <= -0.4 (higher
engagement score <-> less boredom).

--grid key=v1,v2,...  (repeatable) replays every combination and writes one CSV row per
combination and session (plus "ALL" rows with the pooled validation statistics) to
--out (default analysis_out/replay_grid.csv).

Outputs go to analysis_out/ (not data/): <ID>_replay.csv with the per-second scores.
Frame-level settings (iris_ratio, fidget_mode, gaze_model, ...) cannot be replayed,
because they changed the raw signals themselves. Logs without raw signals (--mock)
are replayed for the policy only, on the logged score.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.analysis.logs import find_logs, load_session  # noqa: E402
from src.analysis.replay import LEGACY, patched, replay, validation_stats  # noqa: E402


def parse_set(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--set needs key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def parse_grid(items: list[str]) -> list[tuple[str, list]]:
    out = []
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--grid needs key=v1,v2,..., got {it!r}")
        k, v = it.split("=", 1)
        out.append((k.strip(), [yaml.safe_load(x) for x in v.split(",")]))
    return out


def fmt(v, nd=2) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def print_session(name: str, old, new) -> None:
    print(f"\n=== {name}  (replay: {new.mode}; kalibrasyon E ort {fmt(new.e_mean)}, sd {fmt(new.e_sd)})")
    for n in dict.fromkeys(old.notes + new.notes):
        print(f"    not: {n}")
    hdr = (f"  {'blok':10s} {'':6s} {'ort skor':>8s} {'esik alti%':>10s} {'bayrak':>6s} {'uyarlama':>8s} "
           f"{'away sn':>7s} {'r(log)':>7s}")
    print(hdr)
    for bo, bn in zip(old.blocks, new.blocks):
        so, sn = bo.summary(), bn.summary()
        tag = f"{bn.no}-{bn.condition} {bn.topic}"[:10]
        print(f"  {tag:10s} {'log':6s} {fmt(sn['logged_mean']):>8s} {fmt(sn['logged_low_pct'], 0):>10s} "
              f"{'':>6s} {sn['logged_adapt']:>8d} {'':>7s} {'':>7s}")
        for lab, s in (("eski", so), ("yeni", sn)):
            print(f"  {'':10s} {lab:6s} {fmt(s['mean']):>8s} {fmt(s['low_pct'], 0):>10s} {s['flags']:>6d} "
                  f"{s['adapt']:>8d} {s['away_s']:>7d} {fmt(s['r_logged']):>7s}")
        if bn.adaptations or bn.logged_adaptations:
            def lst(a):
                return ", ".join(f"b{seg}:{st}@{t:.0f}s" for t, seg, st in a) or "-"
            print(f"  {'':10s} uyarlama anlari  log: {lst(bn.logged_adaptations)}")
            print(f"  {'':10s}                  eski: {lst(bo.adaptations)}")
            print(f"  {'':10s}                  yeni: {lst(bn.adaptations)}")
        if bn.flags:
            print(f"  {'':10s} yeni bayrak anlari: " + ", ".join(f"{t:.0f}s" for t in bn.flags))


def write_scores(path: Path, old, new) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["block", "condition", "window_t", "score_logged", "score_old", "score_new"])
        for bo, bn in zip(old.blocks, new.blocks):
            olds = dict(bo.scores)
            for (wt, sn), (_, sl) in zip(bn.scores, bn.logged):
                w.writerow([bn.no, bn.condition, f"{wt:.3f}", fmt(sl, 4), fmt(olds.get(wt, math.nan), 4), fmt(sn, 4)])


def print_validation(label: str, rows: list[dict], key: str) -> dict:
    v = validation_stats(rows, key)
    if v["n_rating"] or v["n_observer"]:
        print(f"  {label:12s} Spearman rho = {fmt(v['rho'])} (p {fmt(v['rho_p'], 3)}, n {v['n_rating']} bolum)   "
              f"point-biserial r = {fmt(v['r_pb'])} (p {fmt(v['r_pb_p'], 3)}, n {v['n_observer']})   "
              f"Claim 0 (rho <= -0.4): {'EVET' if v['claim0'] else 'HAYIR'}")
    return v


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay logged sessions with other settings.")
    ap.add_argument("logs", nargs="+", help="data/<ID>, <ID> or a pattern like \"data/*_ticks.csv\"")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="change a setting for 'yeni', e.g. policy.threshold=0.35 (repeatable)")
    ap.add_argument("--grid", action="append", default=[], metavar="KEY=V1,V2",
                    help="parameter grid (repeatable); writes --out")
    ap.add_argument("--out", default=str(ROOT / "analysis_out" / "replay_grid.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "analysis_out"), help="per-session score CSVs")
    args = ap.parse_args()

    base = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    new_cfg = patched(base, parse_set(args.set))
    old_cfg = patched(base, LEGACY)
    paths = find_logs(args.logs, ROOT)
    if not paths:
        print("HATA: log bulunamadi")
        return 2
    sessions = []
    for p in paths:
        try:
            sessions.append(load_session(p))
        except FileNotFoundError as e:
            print(f"ATLANDI: {e}")
    if args.set:
        print("yeni = config + " + ", ".join(args.set))

    grid = parse_grid(args.grid)
    if not grid:
        all_new, all_old, all_rows = [], [], []
        for s in sessions:
            if not s.blocks:
                print(f"\n=== {s.pid}: blok yok, atlandi")
                continue
            old, new = replay(s, old_cfg), replay(s, new_cfg)
            print_session(s.pid, old, new)
            write_scores(Path(args.out_dir) / f"{s.pid}_replay.csv", old, new)
            all_old += old.segment_scores
            all_new += new.segment_scores
            all_rows.append(s)
        if any(s.validation for s in all_rows):
            print("\nDogrulama (bolum ortalamasi skor <-> etiket, tum oturumlar birlikte):")
            print_validation("log", all_new, "logged_score")
            print_validation("eski", all_old, "score")
            print_validation("yeni", all_new, "score")
        print(f"\nSkor dizileri: {Path(args.out_dir)}/<ID>_replay.csv")
        return 0

    keys = [k for k, _ in grid]
    out_rows = []
    for combo in itertools.product(*[v for _, v in grid]):
        patch = dict(zip(keys, combo))
        cfg = patched(new_cfg, patch)
        seg_all = []
        for s in sessions:
            if not s.blocks:
                continue
            res = replay(s, cfg)
            seg_all += res.segment_scores
            for b in res.blocks:
                sm = b.summary()
                out_rows.append({**patch, "session": s.pid, "mode": res.mode, "block": b.no, "condition": b.condition,
                                 "mean": sm["mean"], "low_pct": sm["low_pct"], "flags": sm["flags"],
                                 "adapt": sm["adapt"], "away_s": sm["away_s"], "threshold": sm["threshold"]})
        v = validation_stats(seg_all, "score")
        out_rows.append({**patch, "session": "ALL", "rho": v["rho"], "rho_p": v["rho_p"], "n_rating": v["n_rating"],
                         "r_pb": v["r_pb"], "r_pb_p": v["r_pb_p"], "n_observer": v["n_observer"]})
        print("  " + ", ".join(f"{k}={c}" for k, c in patch.items())
              + f": B uyarlama toplam {sum(r.get('adapt', 0) for r in out_rows if r.get('condition') == 'B' and all(r.get(k) == c for k, c in patch.items()))}"
              + (f", rho {fmt(v['rho'])}" if v["n_rating"] else ""))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = keys + ["session", "mode", "block", "condition", "mean", "low_pct", "flags", "adapt", "away_s",
                   "threshold", "rho", "rho_p", "n_rating", "r_pb", "r_pb_p", "n_observer"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: (fmt(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\nIzgara: {len(out_rows)} satir -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
