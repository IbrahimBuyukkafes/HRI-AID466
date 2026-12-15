"""AID 466 Deney Analiz ve Istatistik Boru Hatti (A vs B Karsilastirmasi & Recovery Analizi).

Kullanim:
  python scripts/analyze_study.py
  python scripts/analyze_study.py --data-dir data --out-dir results
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def parse_detail(s: str) -> dict[str, str]:
    out = {}
    for part in (s or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def discover_participants(data_dir: Path) -> list[str]:
    pids = set()
    for p in data_dir.glob("*_ticks.csv"):
        pids.add(p.name.replace("_ticks.csv", ""))
    return sorted(pids)


def compute_recovery_events(pid: str, ticks: pd.DataFrame, events: pd.DataFrame,
                            pre_window_s: float = 8.0, post_window_s: float = 15.0) -> list[dict]:
    """B kosulundaki her adaptasyon tetiklemesi icin oncesi ve sonrasi skor degisimini hesaplar."""
    rows = []
    block_ticks = ticks[(ticks["phase"] == "block") & (ticks["paused"] != 1)].copy()
    if block_ticks.empty:
        return rows

    adapts = events[events["event"] == "adaptation_triggered"]
    for _, ev in adapts.iterrows():
        t_ev = float(ev["t_session"])
        d = parse_detail(str(ev["detail"]))
        strategy = d.get("strategy", "unknown")
        seg = d.get("segment", "")

        # Olayin hangi blokta gerceklestigini bul
        near = block_ticks[(block_ticks["t_session"] >= t_ev - 2.0) & (block_ticks["t_session"] <= t_ev + 2.0)]
        block_no = int(near["block"].iloc[0]) if not near.empty and not pd.isna(near["block"].iloc[0]) else -1
        bt = block_ticks[block_ticks["block"] == block_no] if block_no != -1 else block_ticks

        pre = bt[(bt["t_session"] >= t_ev - pre_window_s) & (bt["t_session"] < t_ev)]["score"].dropna()
        post = bt[(bt["t_session"] > t_ev) & (bt["t_session"] <= t_ev + post_window_s)]["score"].dropna()

        pre_mean = float(pre.mean()) if len(pre) > 0 else math.nan
        post_mean = float(post.mean()) if len(post) > 0 else math.nan
        delta = post_mean - pre_mean if not (math.isnan(pre_mean) or math.isnan(post_mean)) else math.nan

        rows.append({
            "participant_id": pid,
            "block": block_no,
            "segment": seg,
            "t_trigger": round(t_ev, 2),
            "strategy": strategy,
            "pre_score_mean": round(pre_mean, 4) if not math.isnan(pre_mean) else math.nan,
            "post_score_mean": round(post_mean, 4) if not math.isnan(post_mean) else math.nan,
            "recovery_delta": round(delta, 4) if not math.isnan(delta) else math.nan,
        })
    return rows


def analyze_participant(pid: str, data_dir: Path, threshold: float, min_face_ratio: float) -> tuple[list[dict], list[dict]]:
    ticks_path = data_dir / f"{pid}_ticks.csv"
    events_path = data_dir / f"{pid}_events.csv"
    forms_path = data_dir / f"{pid}_forms.csv"

    ticks = pd.read_csv(ticks_path)
    events = pd.read_csv(events_path) if events_path.exists() else pd.DataFrame(columns=["t_session", "event", "detail"])
    forms = pd.read_csv(forms_path) if forms_path.exists() else pd.DataFrame()

    # Oturum tamamlama ve dislama kontrolu
    end_ev = events[events["event"] == "session_end"]
    completed = bool(not end_ev.empty and parse_detail(str(end_ev["detail"].iloc[-1])).get("status") == "completed")

    fam_scores = {}
    if not forms.empty and "stage" in forms.columns:
        pre_df = forms[forms["stage"] == "pre"]
        if not pre_df.empty:
            for col in ("fam_bees", "fam_volcanoes"):
                if col in pre_df.columns and not pd.isna(pre_df[col].iloc[0]):
                    fam_scores[col.replace("fam_", "")] = float(pre_df[col].iloc[0])

    answers_path = data_dir / f"{pid}_answers.csv"
    scores_path = data_dir / f"{pid}_scores.csv"
    answers = pd.read_csv(answers_path) if answers_path.exists() else pd.DataFrame()
    scores = pd.read_csv(scores_path) if scores_path.exists() else pd.DataFrame()
    if not answers.empty:
        pre = answers[answers["group"] == "pre"]
        for topic in ("bees", "volcanoes"):
            vals = pd.to_numeric(pre.loc[pre["item_id"] == f"familiarity_{topic}", "response"], errors="coerce").dropna()
            if len(vals) == 1:
                fam_scores[topic] = float(vals.iloc[0])
    mapping = {"ues_sf_total":"ues_total_mean", "ues_sf_focused_attention":"ues_focused_attention_mean",
               "ues_sf_perceived_usability":"ues_perceived_usability_mean", "ues_sf_aesthetic_appeal":"ues_aesthetic_appeal_mean",
               "ues_sf_reward":"ues_reward_mean", "godspeed_likeability":"gs_likeability_mean",
               "godspeed_perceived_intelligence":"gs_perceived_intelligence_mean", "manipulation_check":"mc_adaptation", "quiz_total":"quiz_pct"}
    block_rows = []
    block_ticks = ticks[ticks["phase"] == "block"].copy()
    for block_no in sorted(block_ticks["block"].dropna().unique()):
        bt = block_ticks[block_ticks["block"] == block_no]
        active = bt[bt["paused"] != 1]
        valid_scores = active["score"].dropna()
        face_mean = float(bt["face_ratio"].dropna().mean()) if "face_ratio" in bt else math.nan
        cond = str(bt["condition"].dropna().iloc[0]) if not bt["condition"].dropna().empty else "?"
        topic = str(bt["topic"].dropna().iloc[0]) if not bt["topic"].dropna().empty else "?"

        n_adapt = 0
        if not events.empty:
            b_start = events[(events["event"] == "block_start") & (events["detail"].str.contains(f"block={int(block_no)}", na=False))]
            b_end = events[(events["event"] == "block_end") & (events["detail"].str.contains(f"block={int(block_no)}", na=False))]
            if not b_start.empty and not b_end.empty:
                t0, t1 = float(b_start["t_session"].iloc[0]), float(b_end["t_session"].iloc[0])
                n_adapt = int(((events["event"] == "adaptation_triggered") & (events["t_session"] >= t0) & (events["t_session"] <= t1)).sum())

        row = {
            "participant_id": pid,
            "session_completed": int(completed),
            "block": int(block_no),
            "condition": cond,
            "topic": topic,
            "topic_familiarity": fam_scores.get(topic, math.nan),
            "excluded_by_familiarity": int(fam_scores.get(topic, 0) >= 4),
            "excluded_by_face_ratio": int(not math.isnan(face_mean) and face_mean < min_face_ratio),
            "mean_face_ratio": round(face_mean, 3) if not math.isnan(face_mean) else math.nan,
            "mean_engagement": round(float(valid_scores.mean()), 4) if len(valid_scores) > 0 else math.nan,
            "std_engagement": round(float(valid_scores.std()), 4) if len(valid_scores) > 1 else math.nan,
            "pct_below_threshold": round(100.0 * float((valid_scores < threshold).mean()), 2) if len(valid_scores) > 0 else math.nan,
            "n_adaptations": n_adapt,
            "quiz_pct": math.nan,
            "mc_adaptation": math.nan,
            "ues_total_mean": math.nan,
            "ues_focused_attention_mean": math.nan,
            "ues_perceived_usability_mean": math.nan,
            "ues_aesthetic_appeal_mean": math.nan,
            "ues_reward_mean": math.nan,
            "gs_likeability_mean": math.nan,
            "gs_perceived_intelligence_mean": math.nan,
        }

        # Anket ve quiz sonuclarini ilgili blokla eslestir
        if not forms.empty and "stage" in forms.columns:
            stage_name = f"block{int(block_no)}"
            f_blk = forms[forms["stage"] == stage_name]
            if not f_blk.empty:
                r0 = f_blk.iloc[0]
                for col in [
                    "quiz_pct", "mc_adaptation", "ues_total_mean",
                    "ues_focused_attention_mean", "ues_perceived_usability_mean",
                    "ues_aesthetic_appeal_mean", "ues_reward_mean",
                    "gs_likeability_mean", "gs_perceived_intelligence_mean",
                ]:
                    if col in r0 and not pd.isna(r0[col]):
                        row[col] = float(r0[col])

        if not scores.empty:
            subset = scores[(scores["block"] == block_no) & (scores["condition"] == cond) & (scores["topic"] == topic)]
            for measure, col in mapping.items():
                vals = pd.to_numeric(subset.loc[subset["measure"] == measure, "value"], errors="coerce").dropna()
                if len(vals) == 1:
                    value = float(vals.iloc[0])
                    row[col] = value * 10 if measure == "quiz_total" else value
                elif len(vals) > 1:
                    raise ValueError(f"Duplicate score: {pid}, block {block_no}, {measure}")
        row["sequence"] = int(bt["sequence"].dropna().iloc[0]) if "sequence" in bt and not bt["sequence"].dropna().empty else math.nan
        row["missing_familiarity"] = int(topic not in fam_scores)
        block_rows.append(row)

    recovery_rows = compute_recovery_events(pid, ticks, events)
    return block_rows, recovery_rows


METRICS = [
    ("mean_engagement", "Observed engagement", (0,1)),
    ("pct_below_threshold", "Time below threshold (%)", (0,100)),
    ("quiz_pct", "Recall quiz (%)", (0,100)),
    ("mc_adaptation", "Perceived adaptation", (1,7)),
    ("ues_total_mean", "UES-SF total", (1,5)),
    ("ues_focused_attention_mean", "UES-SF focused attention", (1,5)),
    ("gs_likeability_mean", "Godspeed likeability", (1,5)),
    ("gs_perceived_intelligence_mean", "Godspeed perceived intelligence", (1,5)),
]

def paired_summary(df, out_dir):
    rows = []
    for col, label, limits in METRICS:
        pairs = df.pivot(index="participant_id", columns="condition", values=col).reindex(columns=["A","B"]).dropna()
        a, b = pairs.A.to_numpy(), pairs.B.to_numpy()
        d = b-a; n=len(d)
        ma, mb, delta = (float(np.mean(a)),float(np.mean(b)),float(np.mean(d))) if n else (math.nan,)*3
        sd=float(np.std(d,ddof=1)) if n>=2 else math.nan
        lo=hi=dz=p=math.nan
        test="Insufficient pairs"
        if n>=2:
            if sd>1e-12:
                dz=delta/sd
                margin=stats.t.ppf(.975,n-1)*sd/np.sqrt(n)
                lo,hi=delta-margin,delta+margin
            if np.allclose(d,0,atol=1e-12,rtol=0):
                test="All differences zero"; p=1.0
            elif n>=3:
                # Pilot: exact paired sign-flip test of the mean, no normality pre-test.
                # Exact for small samples under sign exchangeability; seeded MC otherwise.
                obs=abs(delta)
                if n<=16:
                    signs=((np.arange(2**n)[:,None] >> np.arange(n))&1)*2-1
                    p=float(np.mean(np.abs(signs@d/n)>=obs-1e-12))
                    test="Exact paired sign-flip"
                else:
                    signs=np.random.default_rng(466).choice([-1,1],size=(50000,n))
                    p=float((1+np.sum(np.abs(signs@d/n)>=obs-1e-12))/50001)
                    test="Monte Carlo paired sign-flip"
        rows.append(dict(metric=col,label=label,n_pairs=n,mean_A=ma,mean_B=mb,delta_B_minus_A=delta,sd_difference=sd,cohen_dz=dz,ci95_low=lo,ci95_high=hi,test=test,p=p))
        if n:
            fig, ax=plt.subplots(figsize=(7,4.5))
            for av,bv in zip(a,b): ax.plot([0,1],[av,bv],marker="o",alpha=.55,color="#64748b")
            ax.plot([0,1],[ma,mb],marker="D",linewidth=3,color="#007c91",label="Paired mean")
            ax.set(xticks=[0,1],xticklabels=["Fixed (A)","Adaptive (B)"],ylim=limits,ylabel=label,title=f"Pilot: {label} | n={n} pairs")
            ax.set_xlim(-.25,1.25); ax.grid(axis="y",alpha=.2); ax.legend(loc="best")
            fig.tight_layout(); fig.savefig(out_dir/f"pilot_{col}.png",dpi=220); plt.close(fig)
    result=pd.DataFrame(rows); result["p_holm"]=np.nan
    ranked=result.p.dropna().sort_values(); running=0
    for rank,(idx,p) in enumerate(ranked.items()):
        running=max(running,min(1.,p*(len(ranked)-rank))); result.loc[idx,"p_holm"]=running
    return result

def main() -> int:
    ap = argparse.ArgumentParser(description="AID 466 Deney Veri Analizi ve Istatistik Boru Hatti")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "study"), help="CSV log klasoru (varsayilan: data)")
    ap.add_argument("--out-dir", default=str(ROOT / "results"), help="Cikti klasoru (varsayilan: results)")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"), help="Yapilandirma dosyasi")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    threshold = float(cfg["policy"]["threshold"])
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pids = discover_participants(data_dir)
    pids = [pid for pid in pids if pid.upper().startswith("P")]
    if not pids:
        print(f"UYARI: {data_dir} klasorunde hic *_ticks.csv dosyasi bulunamadi.")
        return 1

    all_blocks: list[dict] = []
    all_rec: list[dict] = []
    for pid in pids:
        b_rows, r_rows = analyze_participant(pid, data_dir, threshold, min_face_ratio=0.80)
        all_blocks.extend(b_rows)
        all_rec.extend(r_rows)

    df_blocks = pd.DataFrame(all_blocks)
    df_rec = pd.DataFrame(all_rec)

    df_blocks.to_csv(out_dir / "summary_by_participant.csv", index=False, encoding="utf-8-sig")
    df_rec.to_csv(out_dir / "adaptation_recovery.csv", index=False, encoding="utf-8-sig")

    # Proposal Sec 5.3 dislama kriterleri uygulanmis temiz alt kume
    df_valid = df_blocks[
        (df_blocks["session_completed"] == 1)
        & (df_blocks["excluded_by_familiarity"] == 0)
        & (df_blocks["excluded_by_face_ratio"] == 0)
        & (df_blocks["missing_familiarity"] == 0)
    ].copy()

    # Only complete A/B pairs; no pooling of seconds as independent people.
    if df_valid.duplicated(["participant_id","condition"]).any():
        raise ValueError("Duplicate participant-condition blocks")
    complete = df_valid.groupby("participant_id")["condition"].agg(lambda x: set(x)=={"A","B"})
    eligible = complete[complete].index
    df_valid = df_valid[df_valid.participant_id.isin(eligible)]
    df_valid.to_csv(out_dir / "eligible_blocks.csv", index=False)
    summary=paired_summary(df_valid,out_dir)
    summary.to_csv(out_dir / "paired_metrics.csv",index=False)
    lines=["PILOT RESULTS — exploratory, not confirmatory",f"Sessions found: {len(pids)} | Eligible A/B pairs: {len(eligible)}",
           "Screening: completed session, familiarity <4, mean face ratio >=0.80 per block; unknown familiarity excluded and flagged in block CSV.",
           "Differences B-A. CI: descriptive paired t interval, dz undefined for zero variance. Sign-flip p-values exploratory; Holm across reported metrics.",
           "Observed engagement is not validated subjective boredom. No causal strategy comparison from recovery events.",
           "Sequence counts (eligible): " + str(df_valid.drop_duplicates("participant_id").sequence.value_counts().sort_index().to_dict()),"",
           summary.to_string(index=False,float_format=lambda x:f"{x:.4f}")]
    if not df_rec.empty:
        rec=df_rec[df_rec.participant_id.isin(eligible)]
        lines += ["", "Adaptation recovery (descriptive events; not independent):",rec.groupby("strategy").recovery_delta.agg(["count","mean"]).to_string()]
    report="\n".join(lines)
    (out_dir/"statistical_report.txt").write_text(report,encoding="utf-8")
    print(report); return 0

if __name__ == "__main__":
    sys.exit(main())
