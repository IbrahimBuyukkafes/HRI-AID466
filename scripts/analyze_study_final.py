r"""Final A/B analysis for the AID 466 report (P01-P13; the participant is the unit).

    python scripts/analyze_adaptations.py "data/study/P*_ticks.csv" --out-dir analysis_out/report/adaptation_windows
    python scripts/evaluate_detectors.py "data/scripted/ACT*_ticks.csv" --out-dir analysis_out/report/detectors
    python scripts/analyze_study_final.py

The two scripts above must run first (their CSVs are read here). Raw logs are only read.
Everything is written to analysis_out/report/.

Statistics follow analyze_study_pilot.py (paired t interval, dz, exact sign-flip test of the
mean difference, Holm), with these differences: all 13 participants are in the main analysis
(the proposal's face-tracking exclusion is a sensitivity analysis), only fresh and unpaused
seconds count, the quiz is scored with and without volcanoes items 6 and 8, and all UES-SF
subscales are included.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

from src.analysis.detector_eval import auc, labelled, roc_points  # noqa: E402
from src.analysis.logs import find_logs, load_session  # noqa: E402
from src.analysis.replay import patched, replay, validation_stats  # noqa: E402

STUDY = ROOT / "data" / "study"
OUT = ROOT / "analysis_out" / "report"
PIDS = [f"P{i:02d}" for i in range(1, 14)]          # DEM1111 is a demo recording: never read
DROP = {("volcanoes", "6"), ("volcanoes", "8")}     # items reworded after P05
FACE_MIN = 0.80                                     # proposal Sec. 5.3
GRAY, MEAN, BLUE, ORANGE = "#9c9c9c", "#257de0", "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

# column, label, decimals, in the Holm family
METRICS = [
    ("quiz_b", "Recall quiz (%), items 6 and 8 removed", 1, True),
    ("quiz_a", "Recall quiz (%), all items", 1, False),
    ("engagement", "Observed engagement score (0-1)", 3, True),
    ("low_pct", "Time below threshold (%)", 1, True),
    ("ues_sf_total", "UES-SF total (1-5)", 2, True),
    ("ues_sf_focused_attention", "UES-SF focused attention (1-5)", 2, True),
    ("ues_sf_perceived_usability", "UES-SF perceived usability (1-5)", 2, True),
    ("ues_sf_aesthetic_appeal", "UES-SF aesthetic appeal (1-5)", 2, True),
    ("ues_sf_reward", "UES-SF reward (1-5)", 2, True),
    ("godspeed_likeability", "Godspeed likeability (1-5)", 2, True),
    ("godspeed_perceived_intelligence", "Godspeed perceived intelligence (1-5)", 2, True),
    ("manipulation_check", "Perceived adaptation (1-7)", 2, True),
]
# proposal Sec. 5.7: UES-SF total is the primary outcome; these four are Holm corrected
PLANNED_SECONDARY = ["low_pct", "quiz_b", "godspeed_likeability", "godspeed_perceived_intelligence"]


def load_blocks() -> tuple[pd.DataFrame, dict]:
    rows, sessions = [], {}
    for pid in PIDS:
        ses = sessions[pid] = load_session(STUDY / pid)
        ans = pd.read_csv(STUDY / f"{pid}_answers.csv", dtype={"item_id": str})
        sco = pd.read_csv(STUDY / f"{pid}_scores.csv")
        thr = ses.threshold(0.40)
        for b in ses.blocks:
            ticks = [r for r in ses.ticks if r["phase"] == "block" and r["block"] == b.no]
            s = np.array([r["score"] for r in ticks if r["fresh"] == 1 and r["paused"] != 1])
            s = s[~np.isnan(s)]
            q = ans[(ans.block == b.no) & (ans.group == "quiz")]
            ok = pd.to_numeric(q.scored)
            keep = np.array([(t, i) not in DROP for t, i in zip(q.topic, q.item_id)])
            assert len(q) == 10 and keep.sum() == (8 if b.topic == "volcanoes" else 10), (pid, b.no)
            sc = sco[sco.block == b.no].set_index("measure").value.astype(float)
            assert ok.sum() == sc["quiz_total"], (pid, b.no)
            row = dict(participant=pid, sequence=int(ses.start["sequence"]), block=b.no,
                       condition=b.condition, topic=b.topic,
                       familiarity=float(ans[ans.item_id == f"familiarity_{b.topic}"].response.iloc[0]),
                       face_ratio=float(np.nanmean([r["face_ratio"] for r in ticks])),
                       away_s=sum(r["away"] == 1 for r in ticks), scored_seconds=len(s),
                       listened_s=sum(g.t1 - g.t0 for g in b.segments),
                       quiz_a=100 * ok.mean(), quiz_b=100 * ok[keep].mean(),
                       engagement=s.mean(), low_pct=100 * (s < thr).mean())
            row.update({m: sc[m] for m, *_ in METRICS if m in sc.index})
            rows.append(row)
    return pd.DataFrame(rows), sessions


def signflip(d: np.ndarray) -> float:
    n = len(d)
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    return float(np.mean(np.abs(signs @ d / n) >= abs(d.mean()) - 1e-12))


def holm(p: pd.Series) -> pd.Series:
    out, run, ranked = {}, 0.0, p.sort_values()
    for k, (i, v) in enumerate(ranked.items()):
        run = max(run, min(1.0, v * (len(ranked) - k)))
        out[i] = run
    return pd.Series(out)


def compare(df: pd.DataFrame, analysis: str) -> pd.DataFrame:
    rows = []
    a_topic = df[df.condition == "A"].set_index("participant").topic
    for m, label, _, _ in METRICS:
        w = df.pivot(index="participant", columns="condition", values=m)
        d = (w.B - w.A).to_numpy()
        n, sd = len(d), d.std(ddof=1)
        h = stats.t.ppf(.975, n - 1) * sd / math.sqrt(n)
        # B-A with both topic assignments weighted equally (removes the topic main effect)
        g1, g2 = d[(a_topic[w.index] == "bees").to_numpy()], d[(a_topic[w.index] == "volcanoes").to_numpy()]
        n1, n2 = len(g1), len(g2)
        sp = math.sqrt(((n1 - 1) * g1.var(ddof=1) + (n2 - 1) * g2.var(ddof=1)) / (n1 + n2 - 2))
        ta, th = (g1.mean() + g2.mean()) / 2, stats.t.ppf(.975, n - 2) * sp * math.sqrt(1 / n1 + 1 / n2) / 2
        rows.append(dict(analysis=analysis, measure=m, label=label, n=n, mean_A=w.A.mean(), sd_A=w.A.std(),
                         mean_B=w.B.mean(), sd_B=w.B.std(), diff_B_minus_A=d.mean(), ci95_low=d.mean() - h,
                         ci95_high=d.mean() + h, cohen_dz=d.mean() / sd, p_signflip=signflip(d),
                         topic_adj_diff=ta, topic_adj_ci95_low=ta - th, topic_adj_ci95_high=ta + th))
    r = pd.DataFrame(rows).set_index("measure", drop=False)
    r["p_holm"] = holm(r.p_signflip[[m for m, _, _, f in METRICS if f]])
    r["p_holm_planned4"] = holm(r.p_signflip[PLANNED_SECONDARY])
    return r.reset_index(drop=True)


def pfmt(p: float) -> str:
    return "--" if math.isnan(p) else "<.001" if p < .001 else f"{p:.3f}"


def write_tex(r: pd.DataFrame) -> None:
    dec = {m: k for m, _, k, _ in METRICS}
    n = int(r.n.iloc[0])
    lines = [r"% needs \usepackage{booktabs}", r"\begin{table}[t]", r"\centering", r"\small",
             rf"\caption{{Fixed (A) versus adaptive (B) explanations, $N={n}$, within participants. "
             r"CI: paired $t$ interval of the mean difference; $p$: exact sign-flip permutation test; "
             r"$p_\mathrm{Holm}$: corrected over the 11 measures of the main analysis. "
             r"The quiz with all items is a sensitivity analysis outside the Holm family.}",
             r"\label{tab:ab}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Measure & A, $M$ ($SD$) & B, $M$ ($SD$) & B$-$A [95\% CI] & $d_z$ & $p$ & $p_\mathrm{Holm}$ \\",
             r"\midrule"]
    for x in r.itertuples():
        k = dec[x.measure]
        num = lambda v: f"${v:.{k}f}$"  # noqa: E731
        lines.append(f"{x.label.replace('%', chr(92) + '%').replace('0-1', '0--1').replace('1-', '1--')} & "
                     f"{x.mean_A:.{k}f} ({x.sd_A:.{k}f}) & {x.mean_B:.{k}f} ({x.sd_B:.{k}f}) & "
                     f"{num(x.diff_B_minus_A)} [{num(x.ci95_low)}, {num(x.ci95_high)}] & ${x.cohen_dz:.2f}$ & "
                     f"{pfmt(x.p_signflip)} & {pfmt(x.p_holm)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (OUT / "ab_results.tex").write_text("\n".join(lines), encoding="utf-8")


# --- figures ---------------------------------------------------------------------------------
def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def paired_axes(ax, w, ylabel, dashed=()):
    for pid, x in w.iterrows():
        ax.plot([0, 1], [x.A, x.B], color=GRAY, lw=1, marker="o", ms=3.5, alpha=.8,
                ls="--" if pid in dashed else "-")
    ax.plot([0, 1], [w.A.mean(), w.B.mean()], color=MEAN, lw=3.5, marker="o", ms=8, zorder=5)
    ax.set_xticks([0, 1], ["Fixed (A)", "Adaptive (B)"])
    ax.set_xlim(-.2, 1.2)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=10)
    h = [plt.Line2D([], [], color=GRAY, lw=1, marker="o", ms=3.5, label="Participant"),
         plt.Line2D([], [], color=MEAN, lw=3.5, marker="o", ms=8, label="Mean")]
    if dashed:
        h.insert(1, plt.Line2D([], [], color=GRAY, lw=1, ls="--", label="Participant, face tracked < 80%"))
    ax.legend(handles=h, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.1),
              ncol=1 if dashed else 2)
    style(ax)


def fig_paired(df, m, ylabel, ylim, name, dashed=()):
    fig, ax = plt.subplots(figsize=(4, 4.4))
    paired_axes(ax, df.pivot(index="participant", columns="condition", values=m), ylabel, dashed)
    ax.set_ylim(*ylim)
    save(fig, name)


def fig_questionnaires(r):
    ms = [m for m, *_ in METRICS if m.startswith(("ues", "godspeed"))]
    df, names = r, [dict((m, lb) for m, lb, *_ in METRICS)[m].replace(" (1-5)", "") for m in ms]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for off, c, col, lab in ((-.13, "A", ORANGE, "Fixed (A)"), (.13, "B", BLUE, "Adaptive (B)")):
        for i, m in enumerate(ms):
            v = df[df.condition == c][m]
            h = stats.t.ppf(.975, len(v) - 1) * v.std() / math.sqrt(len(v))
            ax.errorbar(v.mean(), i + off, xerr=h, color=col, marker="o" if c == "A" else "s", ms=7, lw=2,
                        label=lab if i == 0 else None)
    ax.axhline(4.5, color="#bbbbbb", lw=.8)
    ax.set_yticks(range(len(ms)), names)
    ax.invert_yaxis()
    ax.set_xlim(1, 5)
    ax.set_xlabel("Mean rating (1-5), 95% CI", color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.4, -.14), ncol=2)
    style(ax, "x")
    save(fig, "fig_questionnaires")


def fig_adaptations(df, ev, low_face):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.4), gridspec_kw=dict(width_ratios=[1, 1, 1]))
    for ax, sel, title in ((axes[0], ev.group.str.startswith("B "), "Adapted boundaries"),
                           (axes[1], ev.group == "flag, no adaptation", "Flagged, not adapted")):
        e = ev[sel]
        for x in e.itertuples():
            ax.plot([0, 1], [x.score_before, x.score_after], color=GRAY, lw=1, marker="o", ms=3.5, alpha=.8,
                    ls="--" if x.participant in low_face else "-")
        ax.plot([0, 1], [e.score_before.mean(), e.score_after.mean()], color=MEAN, lw=3.5, marker="o", ms=8, zorder=5)
        ax.axhline(.4, color=TEXT2, lw=.8, ls=":")
        ax.set_xticks([0, 1], ["10 s before", "10 s after"])
        ax.set_xlim(-.2, 1.2)
        ax.set_ylim(-.02, 1.02)
        ax.set_ylabel("Engagement score (0-1)", color=TEXT)
        ax.set_title(f"{title} (n = {len(e)})", fontsize=10, color=TEXT, loc="left")
        style(ax)
    ax = axes[2]
    w = df.pivot(index="participant", columns="condition", values="listened_s")
    for pid, x in w.iterrows():
        ax.plot([0, 1], [x.A, x.B], color=GRAY, lw=1, marker="o", ms=3.5, alpha=.8, ls="--" if pid in low_face else "-")
    ax.plot([0, 1], [w.A.mean(), w.B.mean()], color=MEAN, lw=3.5, marker="o", ms=8, zorder=5)
    ax.set_xticks([0, 1], ["Fixed (A)", "Adaptive (B)"])
    ax.set_xlim(-.2, 1.2)
    ax.set_ylim(110, 170)
    ax.set_ylabel("Narration heard per block (s)", color=TEXT)
    ax.set_title("Exposure time", fontsize=10, color=TEXT, loc="left")
    style(ax)
    fig.legend(handles=[plt.Line2D([], [], color=GRAY, lw=1, marker="o", ms=3.5, label="Boundary / participant"),
                        plt.Line2D([], [], color=GRAY, lw=1, ls="--", label="Face tracked < 80%"),
                        plt.Line2D([], [], color=MEAN, lw=3.5, marker="o", ms=8, label="Mean"),
                        plt.Line2D([], [], color=TEXT2, lw=.8, ls=":", label="Threshold 0.40")],
               frameon=False, fontsize=9, ncol=4, loc="lower center")
    fig.tight_layout(rect=(0, .07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_adaptations.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


# --- parts -----------------------------------------------------------------------------------
def qc() -> None:
    logs = [f"data/study/{p}" for p in PIDS] + [f"data/validation/V0{i}" for i in (1, 2)] \
        + [f"data/scripted/ACT0{i}" for i in (1, 2)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")

    def run(log):
        p = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_session_log.py"), log], cwd=ROOT,
                           env=env, capture_output=True, text=True, encoding="utf-8")
        if "SONUC:" not in p.stdout:
            raise RuntimeError(f"{log}: {p.stdout}\n{p.stderr}")
        return p.stdout
    with ThreadPoolExecutor(4) as ex:
        outs = list(ex.map(run, logs))
    rows = []
    for log, o in zip(logs, outs):
        warn = [re.sub(r"\s{2,}", ": ", x[8:]) for x in o.splitlines() if x.startswith("[UYARI]")]
        fail = [re.sub(r"\s{2,}", ": ", x[8:]) for x in o.splitlines() if x.startswith("[KALDI]")]
        rows.append(dict(participant=Path(log).name, sequence=re.search(r"sequence=(\d)", o).group(1),
                         result=re.search(r"SONUC: (\w+)", o).group(1), n_warnings=len(warn), n_failed_checks=len(fail),
                         failed_checks=" | ".join(fail), warnings=" | ".join(warn)))
    q = pd.DataFrame(rows)
    q.to_csv(OUT / "qc.csv", index=False, encoding="utf-8-sig")
    (OUT / "qc_full_log.txt").write_text("\n\n".join(outs), encoding="utf-8")
    print(q[["participant", "sequence", "result", "n_warnings", "n_failed_checks"]].to_string(index=False))
    for x in q[q.n_failed_checks > 0].itertuples():
        print(f"  {x.participant}: {x.failed_checks}")


def adaptations(df, sessions) -> pd.DataFrame:
    rows = []
    for pid, ses in sessions.items():
        a, b = (df[(df.participant == pid) & (df.condition == c)].iloc[0] for c in "AB")
        blk = next(x for x in ses.blocks if x.condition == "B")
        ev = [e for e in ses.events if blk.t0 <= e.t <= blk.t1]
        flags = [e for e in ev if e.event == "disengaged"]
        rows.append(dict(
            participant=pid, sequence=a.sequence, topic_B=b.topic, flags_B=len(flags),
            adaptations=len(blk.adaptations), strategies=" > ".join(e.d["strategy"] for e in blk.adaptations),
            boundaries_blocked_by_cooldown=sum(e.event == "segment_start" and e.d.get("reason") == "cooldown" for e in ev),
            flags_in_last_segment=sum(int(e.d["segment"]) == blk.n_segments for e in flags),
            away_s_B=b.away_s, face_ratio_A=a.face_ratio, face_ratio_B=b.face_ratio,
            below_face_criterion=int(min(a.face_ratio, b.face_ratio) < FACE_MIN),
            listened_s_A=a.listened_s, listened_s_B=b.listened_s, listened_diff_s=b.listened_s - a.listened_s))
    t = pd.DataFrame(rows)
    t.round(3).to_csv(OUT / "adaptations.csv", index=False)
    return t


def detectors() -> pd.DataFrame:
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    rows, seg = [], {}
    add = lambda **k: rows.append(k)  # noqa: E731
    val = [load_session(ROOT / "data" / "validation" / v) for v in ("V01", "V02")]
    for det in ("rule", "hmm"):
        c = patched(cfg, {"perception.detector": det})
        seg[det] = {s.pid: replay(s, c).segment_scores for s in val}
        for scope, rs in [("pooled", sum(seg[det].values(), []))] + list(seg[det].items()):
            v = validation_stats(rs)
            add(source="validation", detector=det, scope=scope, metric="spearman_rho_score_vs_boredom",
                value=v["rho"], p=v["rho_p"], n=v["n_rating"])
    d = OUT / "detectors"
    for x in pd.read_csv(d / "summary.csv").to_dict("records"):
        for m in ("auc", "latency_low_s", "latency_flag_s", "missed", "episodes_pos", "false_alarms_per_min"):
            add(source="acted", detector=x["variant"], scope="ACT01+ACT02", metric=m, value=x[m])
    for x in pd.read_csv(d / "per_session.csv").to_dict("records"):
        for m in ("auc", "latency_flag_s", "missed", "false_alarms_per_min"):
            add(source="acted", detector=x["variant"], scope=x["pid"], metric=m, value=x[m])
    # copied from docs/daisee_results.md (not recomputed here)
    for target, learned, conf in (("engagement", .697, .671), ("boredom", .604, .576)):
        for det, v in (("learned weights", learned), ("config weights", conf)):
            add(source="DAiSEE (docs/daisee_results.md)", detector=det, scope="8924 clips, 112 people, 5-fold by person",
                metric=f"auc_{target}", value=v)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "detector_validation.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9), sharey=True)
    for ax, det in zip(axes, ("rule", "hmm")):
        for pid, col, mk, dx in (("V01", BLUE, "o", -.05), ("V02", ORANGE, "s", .05)):
            ax.scatter([r["rating"] + dx for r in seg[det][pid]], [r["score"] for r in seg[det][pid]], color=col,
                       marker=mk, s=45, edgecolor="white", lw=1, label=pid, zorder=3)
        rho = t[(t.source == "validation") & (t.detector == det) & (t.scope == "pooled")].iloc[0]
        ax.set_title(f"{det}: pooled ρ = {rho.value:+.2f} (n = {rho.n:.0f})", fontsize=9.5,
                     color=TEXT, loc="left")
        ax.set_xlabel("Boredom rating (1-5)", color=TEXT)
        ax.set_xticks(range(1, 6))
        ax.set_ylim(-.02, 1.02)
        style(ax)
    axes[0].set_ylabel("Mean engagement score of segment", color=TEXT)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "fig_validation_boredom")

    act = [load_session(p) for p in find_logs([str(ROOT / "data" / "scripted" / "ACT*_ticks.csv")], ROOT)]
    prot = yaml.safe_load((ROOT / "protocols" / "acted_v1.yaml").read_text(encoding="utf-8"))
    pos = {s["label"]: int(s["positive"]) for s in prot["steps"]}
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    for det, col, ls in (("rule", ORANGE, "-"), ("hmm", BLUE, "--")):
        c = patched(cfg, {"perception.detector": det})
        lab = labelled([r for s in act for r in replay(s, c).seconds], pos)
        y, s = [r["y"] for r in lab], [1 - r["score"] for r in lab]
        a = auc(y, s)
        logged = t[(t.source == "acted") & (t.detector == det) & (t.scope == "ACT01+ACT02") & (t.metric == "auc")]
        assert abs(a - logged.value.iloc[0]) < 1e-6
        ax.plot(*roc_points(y, s), color=col, lw=2, ls=ls, label=f"{det} (AUC {a:.2f})")
    ax.plot([0, 1], [0, 1], color=GRAY, lw=.8, ls=":")
    ax.set_xlabel("False positive rate (engaged seconds)", color=TEXT)
    ax.set_ylabel("True positive rate (disengaged seconds)", color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style(ax, "both")
    save(fig, "fig_detector_roc")
    return t


def cronbach(sel) -> dict:
    ans = pd.concat([pd.read_csv(STUDY / f"{p}_answers.csv") for p in PIDS])
    out = {}
    for c in "AB":
        w = ans[(ans.condition == c) & sel(ans)].assign(scored=lambda x: x.scored.astype(float)) \
            .pivot(index="participant_id", columns="item_id", values="scored")
        k = w.shape[1]
        out[c] = k / (k - 1) * (1 - w.var().sum() / w.sum(axis=1).var())
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print("== QC"); qc()
    df, sessions = load_blocks()
    df.round(4).to_csv(OUT / "participant_blocks.csv", index=False)
    print("\n== sequences", df.drop_duplicates("participant").groupby("sequence").participant.apply(list).to_dict())
    low_face = set(df[df.face_ratio < FACE_MIN].participant)
    print("face ratio < 0.80:", sorted(low_face))

    main_r = compare(df, "main_N13")
    sens = compare(df[~df.participant.isin(low_face)], f"sensitivity_face80_N{13 - len(low_face)}")
    pd.concat([main_r, sens]).to_csv(OUT / "ab_results.csv", index=False)
    write_tex(main_r)
    cols = ["measure", "n", "mean_A", "sd_A", "mean_B", "sd_B", "diff_B_minus_A", "ci95_low", "ci95_high", "cohen_dz",
            "p_signflip", "p_holm", "p_holm_planned4", "topic_adj_diff", "topic_adj_ci95_low", "topic_adj_ci95_high"]
    for r in (main_r, sens):
        print("\n==", r.analysis.iloc[0]); print(r[cols].round(3).to_string(index=False))

    qs = []
    for by in (["topic"], ["sequence"], ["block"]):
        for k, g in df.groupby(by + ["condition"]):
            qs.append(dict(grouping=by[0], level=k[0], condition=k[1], n=len(g), quiz_b_mean=g.quiz_b.mean(),
                           quiz_b_sd=g.quiz_b.std(), quiz_a_mean=g.quiz_a.mean(), quiz_a_sd=g.quiz_a.std()))
    qs = pd.DataFrame(qs).round(2)
    qs.to_csv(OUT / "quiz_by_topic_sequence.csv", index=False)
    print("\n== quiz by topic / sequence / block"); print(qs.to_string(index=False))
    w = df.pivot(index="participant", columns="condition", values=["quiz_b", "listened_s"])
    dq, dl = w.quiz_b.B - w.quiz_b.A, w.listened_s.B - w.listened_s.A
    print("quiz B-A by sequence:", dq.groupby(df.drop_duplicates("participant").set_index("participant").sequence)
          .agg(["mean", "std", "count"]).round(2).to_dict("index"))

    ad = adaptations(df, sessions)
    print("\n== adaptations"); print(ad.round(2).to_string(index=False))
    print(f"adapted participants {(ad.adaptations > 0).sum()}/13, adaptations {ad.adaptations.sum()}, "
          f"flags {ad.flags_B.sum()}, blocked {ad.boundaries_blocked_by_cooldown.sum()}")
    h = stats.t.ppf(.975, 12) * dl.std() / math.sqrt(13)
    print(f"listened A {w.listened_s.A.mean():.1f} ({w.listened_s.A.std():.1f}), B {w.listened_s.B.mean():.1f} "
          f"({w.listened_s.B.std():.1f}), diff {dl.mean():.1f} [{dl.mean() - h:.1f}, {dl.mean() + h:.1f}], "
          f"p {signflip(dl.to_numpy()):.4f}")
    adapted = ad.set_index("participant").adaptations > 0
    print("listened diff adapted / not:", round(dl[adapted].mean(), 1), round(dl[~adapted].mean(), 1),
          "| quiz diff adapted / not:", round(dq[adapted].mean(), 1), round(dq[~adapted].mean(), 1),
          "| spearman(listened diff, quiz diff):", stats.spearmanr(dl, dq))

    ev = pd.read_csv(OUT / "adaptation_windows" / "adaptations_events.csv")
    for name, e in (("all", ev), ("face >= 80%", ev[~ev.participant.isin(low_face)])):
        for g, x in (("adapted", e[e.group.str.startswith("B ")]), ("flag, no adaptation", e[e.group == "flag, no adaptation"])):
            pm = x.groupby("participant").score_delta.mean()
            hh = stats.t.ppf(.975, len(pm) - 1) * pm.std() / math.sqrt(len(pm))
            print(f"boundary score [{name}] {g}: n={len(x)} from {len(pm)} people, before {x.score_before.mean():.3f} "
                  f"after {x.score_after.mean():.3f}, delta {x.score_delta.mean():+.3f}; person means "
                  f"{pm.mean():+.3f} [{pm.mean() - hh:+.3f}, {pm.mean() + hh:+.3f}]")

    print("\n== Cronbach alpha (A, B)")
    for n, f in (("UES-SF total", lambda a: a.group == "ues_sf"), ("likeability", lambda a: a.subscale == "likeability"),
                 ("perceived intelligence", lambda a: a.subscale == "perceived_intelligence")):
        print(n, {k: round(v, 2) for k, v in cronbach(f).items()})

    fig_paired(df, "quiz_b", "Recall quiz (% correct)", (0, 104), "fig_paired_quiz")
    fig_paired(df, "engagement", "Observed engagement score (0-1)", (-.02, 1.02), "fig_paired_engagement", low_face)
    fig_questionnaires(df)
    fig_adaptations(df, ev, low_face)
    print("\n== detectors"); print(detectors().to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
