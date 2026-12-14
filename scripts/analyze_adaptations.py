r"""Engagement score around the adaptations (proposal Sec. 5.5, manipulation check).

    python scripts/analyze_adaptations.py                 # all logs in data/ (mock logs skipped)
    python scripts/analyze_adaptations.py data/P01 data/P02 --window 10
    python scripts/analyze_adaptations.py "data/P*_ticks.csv" --include-mock

For every segment boundary in the blocks, the logged smoothed score (`score`) and the
per-second score (`instant`) from `--window` seconds before to `--window` seconds after
the start of the next segment are aligned on that moment. Boundaries are grouped:

  B <strategy>        adaptation in B (reason disengaged)
  C <strategy>        adaptation in C (random or yoked)
  flag, no adaptation the policy flag was on at the boundary but nothing changed
                      (A blocks: the robot never adapts; B: cooldown). The most direct
                      control for "the score would have risen anyway" (regression to
                      the mean), together with yoked C.
  no flag             ordinary boundaries (reference, gray in the plot)

Output (folder --out-dir, default analysis_out/, ignored by git):
  adaptations_events.csv   one row per boundary: participant, block, condition, segment,
                           group, mean before / after (score and instant), delta
  adaptations_summary.csv  per group: n boundaries, n participants, mean before / after,
                           mean delta with a 95 % t confidence interval
  adaptations_aligned.png  mean score and instant per second (-W..+W) with 95 % bands,
                           one panel per group, the "no flag" mean in gray in every panel
Several boundaries of one participant are not independent; with few participants read
the intervals as descriptive.

--ips (policy.strategy_order: random; the choice probability p of every adaptation is in
the adaptation_triggered event): off-policy estimate of "what would the score change be if
the robot ALWAYS used strategy s when it detects disengagement", for every s, from the B
adaptations:  IPS(s) = 1/N * sum 1[a_i = s] / p_i * delta_i   and the self-normalised
SNIPS(s) = sum(1[a_i = s] / p_i * delta_i) / sum(1[a_i = s] / p_i), with a bootstrap 95 %
interval over participants. With strategy_order rotate the choice is deterministic (p = 1)
and the estimate is biased by the order: the script says so. Output: adaptations_ips.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.logs import fnum, find_logs, load_session  # noqa: E402

NAN = float("nan")
SIGNALS = ("score", "instant")
# fixed group order -> fixed colour (reference categorical palette, slots 1-8)
GROUP_ORDER = ["B short_summary", "B question", "B surprising_fact",
               "C short_summary", "C question", "C surprising_fact", "flag, no adaptation"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
REF_GROUP = "no flag"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def mean(v):
    v = [x for x in v if not math.isnan(x)]
    return sum(v) / len(v) if v else NAN


def ci95(v):
    """(mean, half-width) with the t distribution; NaN half-width for n < 2."""
    v = [x for x in v if not math.isnan(x)]
    n = len(v)
    if n == 0:
        return NAN, NAN
    m = sum(v) / n
    if n < 2:
        return m, NAN
    from scipy import stats
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    return m, stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)


def boundaries(session, with_p: bool = False):
    """[(block, condition, segment number, group, t)] for every segment start but the first.
    with_p: a 6th item, (p, order) of the adaptation_triggered event before it, or None."""
    out = []
    cur = None
    last_trig = None
    for e in session.events:
        if e.event == "adaptation_triggered":
            last_trig = (fnum(e.d.get("p", "nan")), e.d.get("order", ""), e.t)
            continue
        if e.event == "block_start":
            cur = e.d.get("condition", "?"), int(fnum(e.d.get("block", 0)))
        elif e.event in ("block_end", "aborted"):
            cur = None
        elif e.event == "segment_start" and cur is not None:
            reason = e.d.get("reason", "")
            if reason == "block_start":
                continue
            cond, blk = cur
            strat = e.d.get("strategy", "?")
            if reason in ("disengaged", "random", "yoked"):
                group = f"{cond} {strat}"
            elif e.d.get("flag") == "1":
                group = "flag, no adaptation"
            else:
                group = REF_GROUP
            item = (blk, cond, int(fnum(e.d.get("segment", 0))), group, e.t)
            if with_p:
                trig = last_trig if (reason == "disengaged" and last_trig is not None
                                     and abs(last_trig[2] - e.t) < 1.0) else None
                item = item + ((trig[0], trig[1]) if trig else None,)
            out.append(item)
            last_trig = None
    return out


def aligned(session, t0, block, w):
    """{signal: {offset s: value}} of the fresh block ticks within +-w s of t0."""
    out = {s: {} for s in SIGNALS}
    for r in session.ticks:
        if r.get("phase") != "block" or r.get("block") != block or r.get("fresh") != 1:
            continue
        t = r.get("window_t", r["t_session"])
        t = r["t_session"] if math.isnan(t) else t
        k = round(t - t0)
        if -w <= k <= w:
            for s in SIGNALS:
                v = r.get(s, NAN)
                if not math.isnan(v):
                    out[s][k] = v
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", default=["data/*_ticks.csv"], help="log IDs / bases / globs")
    ap.add_argument("--window", type=int, default=10, help="seconds before / after (default 10)")
    ap.add_argument("--out-dir", default=str(ROOT / "analysis_out"))
    ap.add_argument("--include-mock", action="store_true", help="also use --mock logs (keyboard scores)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--ips", action="store_true", help="off-policy strategy comparison (strategy_order random)")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples for --ips")
    args = ap.parse_args()
    w = args.window

    rows, series = [], defaultdict(lambda: {s: defaultdict(list) for s in SIGNALS})
    used = []
    for tp in find_logs(args.logs, ROOT):
        try:
            ses = load_session(tp)
        except FileNotFoundError as e:
            print(f"atlandi: {e}")
            continue
        if ses.start.get("perception") == "mock" and not args.include_mock:
            continue
        used.append(ses.pid)
        for blk, cond, seg, group, t0, pr in boundaries(ses, with_p=True):
            al = aligned(ses, t0, blk, w)
            row = dict(participant=ses.pid, block=blk, condition=cond, segment=seg, group=group, t=round(t0, 3),
                       p=pr[0] if pr else NAN, order=pr[1] if pr else "")
            for s in SIGNALS:
                before = mean([v for k, v in al[s].items() if k < 0])
                after = mean([v for k, v in al[s].items() if k > 0])
                row.update({f"{s}_before": before, f"{s}_after": after, f"{s}_delta": after - before})
                for k, v in al[s].items():
                    series[group][s][k].append(v)
            rows.append(row)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("Hic bolum siniri bulunamadi (mock loglar icin --include-mock).")
        return 1

    with open(out / "adaptations_events.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    groups = [g for g in GROUP_ORDER + [REF_GROUP] if any(r["group"] == g for r in rows)]
    summary = []
    print(f"Loglar ({len(used)}): {', '.join(used)}   pencere +-{w} sn")
    print(f"{'grup':22s} {'n':>3s} {'kisi':>4s}   {'skor once':>9s} {'sonra':>6s} {'fark [%95 GA]':>22s}   "
          f"{'anlik fark [%95 GA]':>22s}")
    for g in groups:
        rs = [r for r in rows if r["group"] == g]
        rec = dict(group=g, n=len(rs), n_participants=len({r["participant"] for r in rs}))
        for s in SIGNALS:
            m, h = ci95([r[f"{s}_delta"] for r in rs])
            rec.update({f"{s}_before": mean([r[f"{s}_before"] for r in rs]),
                        f"{s}_after": mean([r[f"{s}_after"] for r in rs]),
                        f"{s}_delta": m, f"{s}_delta_ci_lo": m - h, f"{s}_delta_ci_hi": m + h})
        summary.append(rec)

        def fmt(s):
            lo, hi = rec[f"{s}_delta_ci_lo"], rec[f"{s}_delta_ci_hi"]
            ci = f"[{lo:+.3f}, {hi:+.3f}]" if not math.isnan(hi) else "[n<2]"
            return f"{rec[f'{s}_delta']:+.3f} {ci}"
        print(f"{g:22s} {rec['n']:3d} {rec['n_participants']:4d}   {rec['score_before']:9.3f} "
              f"{rec['score_after']:6.3f} {fmt('score'):>22s}   {fmt('instant'):>22s}")
    with open(out / "adaptations_summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary[0]))
        wr.writeheader()
        for r in summary:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    if not args.no_plot:
        plot(series, [g for g in groups if g != REF_GROUP], w, out / "adaptations_aligned.png",
             {r["group"]: r["n"] for r in summary})
    if args.ips:
        ips(rows, out, args.boot)
    print(f"Yazildi: {out / 'adaptations_events.csv'}, {out / 'adaptations_summary.csv'}"
          + ("" if args.no_plot else f", {out / 'adaptations_aligned.png'}"))
    return 0


def ips_estimates(rows, strategies, signal="score"):
    """{s: (IPS, SNIPS, n_chosen)} over B adaptations with a known p."""
    rs = [r for r in rows if r["condition"] == "B" and r["group"].startswith("B ")
          and not math.isnan(r.get("p", NAN)) and r["p"] > 0 and not math.isnan(r[f"{signal}_delta"])]
    out = {}
    n = len(rs)
    for s in strategies:
        num = sum(r[f"{signal}_delta"] / r["p"] for r in rs if r["group"] == f"B {s}")
        den = sum(1.0 / r["p"] for r in rs if r["group"] == f"B {s}")
        k = sum(1 for r in rs if r["group"] == f"B {s}")
        out[s] = (num / n if n else NAN, num / den if den else NAN, k)
    return out, rs


def ips(rows, out: Path, n_boot: int) -> None:
    import random
    strategies = sorted({r["group"][2:] for r in rows if r["group"].startswith("B ")})
    est, used = ips_estimates(rows, strategies)
    if not used:
        print("\nIPS: olasilik (p) iceren B uyarlamasi yok (eski log veya hic uyarlama yok).")
        return
    orders = {r["order"] for r in used}
    print(f"\nIPS / SNIPS (B uyarlamalari, n = {len(used)}, strategy_order: {', '.join(sorted(orders))})")
    if orders != {"random"}:
        print("  UYARI: strategy_order random degil (p = 1): secim deterministik, tahmin sira etkisiyle yanli.")
    pids = sorted({r["participant"] for r in used})
    rng = random.Random(0)
    boots = {s: [] for s in strategies}
    for _ in range(n_boot):
        samp = [r for p in (rng.choice(pids) for _ in pids) for r in used if r["participant"] == p]
        e, _ = ips_estimates(samp, strategies)
        for s in strategies:
            if not math.isnan(e[s][1]):
                boots[s].append(e[s][1])
    recs = []
    print(f"  {'strateji':18s} {'n':>3s} {'IPS':>8s} {'SNIPS':>8s}   {'SNIPS %95 GA (bootstrap, kisi)':>30s}")
    for s in strategies:
        b = sorted(boots[s])
        lo, hi = (b[int(0.025 * len(b))], b[int(0.975 * len(b)) - 1]) if len(b) > 20 else (NAN, NAN)
        i, sn, k = est[s]
        print(f"  {s:18s} {k:3d} {i:+8.3f} {sn:+8.3f}   [{lo:+.3f}, {hi:+.3f}]")
        recs.append(dict(strategy=s, n=k, ips=i, snips=sn, snips_ci_lo=lo, snips_ci_hi=hi))
    with open(out / "adaptations_ips.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(recs[0]))
        wr.writeheader()
        wr.writerows(recs)
    print("  (aralik sifiri iceriyorsa stratejiler arasinda fark iddia edilemez)")


def plot(series, groups, w, path, ns):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not groups:
        groups = [REF_GROUP]
    xs = list(range(-w, w + 1))
    fig, axes = plt.subplots(2, len(groups), figsize=(3.2 * len(groups) + 0.6, 5.6), sharex=True, sharey="row",
                             squeeze=False)

    def band(g, s):
        m, lo, hi = [], [], []
        for k in xs:
            mu, h = ci95(series[g][s].get(k, []))
            m.append(mu)
            # the score is bounded: the band is drawn within 0-1
            lo.append(max(0.0, mu - h) if not math.isnan(h) else NAN)
            hi.append(min(1.0, mu + h) if not math.isnan(h) else NAN)
        return m, lo, hi

    for j, g in enumerate(groups):
        color = COLORS[GROUP_ORDER.index(g)] if g in GROUP_ORDER else TEXT2
        for i, s in enumerate(SIGNALS):
            ax = axes[i][j]
            if REF_GROUP in series and g != REF_GROUP:
                rm, _, _ = band(REF_GROUP, s)
                ax.plot(xs, rm, color="#9c9c9c", lw=1.5, ls="--", label="no flag (ref.)")
            m, lo, hi = band(g, s)
            ax.fill_between(xs, lo, hi, color=color, alpha=0.18, lw=0)
            ax.plot(xs, m, color=color, lw=2, label=g)
            ax.axvline(0, color=TEXT2, lw=1)
            ax.set_ylim(-0.02, 1.02)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#bbbbbb")
            ax.tick_params(colors=TEXT2, labelsize=8)
            if i == 0:
                ax.set_title(f"{g} (n={ns.get(g, 0)})", fontsize=10, color=TEXT, loc="left")
            if j == 0:
                ax.set_ylabel("smoothed score" if s == "score" else "instant score", color=TEXT2, fontsize=9)
            if i == 1:
                ax.set_xlabel("s from next segment start", color=TEXT2, fontsize=9)
            if i == 0 and j == 0 and REF_GROUP in series and g != REF_GROUP:
                ax.legend(frameon=False, fontsize=8, labelcolor=TEXT2, loc="lower left")
    fig.suptitle("Engagement around segment boundaries (mean, 95% CI band)", fontsize=11, color=TEXT,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="#ffffff")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
