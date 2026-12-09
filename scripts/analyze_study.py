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
    completed = bool(not end_ev.empty and "completed" in str(end_ev["detail"].iloc[-1]))

    fam_scores = {}
    if not forms.empty and "stage" in forms.columns:
        pre_df = forms[forms["stage"] == "pre"]
        if not pre_df.empty:
            for col in ("fam_bees", "fam_volcanoes"):
                if col in pre_df.columns and not pd.isna(pre_df[col].iloc[0]):
                    fam_scores[col.replace("fam_", "")] = float(pre_df[col].iloc[0])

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

        block_rows.append(row)

    recovery_rows = compute_recovery_events(pid, ticks, events)
    return block_rows, recovery_rows


def run_paired_test(a_vals: np.ndarray, b_vals: np.ndarray, label: str) -> str:
    mask = ~(np.isnan(a_vals) | np.isnan(b_vals))
    a, b = a_vals[mask], b_vals[mask]
    n = len(a)
    if n < 2:
        return f"- {label}: Yetersiz eslesmis veri (n={n}).\n"
    diff = b - a
    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    sd_a, sd_b = float(np.std(a, ddof=1)), float(np.std(b, ddof=1))

    # Normallik kontrolu (Shapiro-Wilk, n >= 3 ise)
    normal = True
    if n >= 3 and np.ptp(diff) > 1e-9:
        _, p_norm = stats.shapiro(diff)
        normal = p_norm >= 0.05

    if np.ptp(diff) <= 1e-9:
        test_name, stat_v, p_v = "Sabit fark", 0.0, 1.0
    elif normal:
        t_res = stats.ttest_rel(b, a)
        test_name, stat_v, p_v = "Paired t-test", float(t_res.statistic), float(t_res.pvalue)
    else:
        w_res = stats.wilcoxon(b, a)
        test_name, stat_v, p_v = "Wilcoxon signed-rank", float(w_res.statistic), float(w_res.pvalue)

    sig = "ANLAMLI (p < 0.05)" if p_v < 0.05 else "anlamli degil"
    return (
        f"- {label} (n={n}):\n"
        f"    A (Sabit)     = {mean_a:.3f} (SS={sd_a:.3f})\n"
        f"    B (Uyarlamali)= {mean_b:.3f} (SS={sd_b:.3f})\n"
        f"    Fark (B - A)  = {mean_b - mean_a:+.3f} | {test_name}: stat={stat_v:.3f}, p={p_v:.4f} [{sig}]\n"
    )


def generate_plots(df_valid: pd.DataFrame, df_rec: pd.DataFrame, out_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. A vs B Katilim Skoru ve Quiz Basarisi Karsilastirmasi
    ab = df_valid[df_valid["condition"].isin(["A", "B"])]
    if not ab.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

        for ax, col, title, ylabel in [
            (axes[0], "mean_engagement", "Ortalama Katılım Skoru (A vs B)", "Katılım Skoru (0–1)"),
            (axes[1], "quiz_pct", "Hatırlama Testi Başarısı (A vs B)", "Doğru Yüzdesi (%)"),
        ]:
            sub = ab.dropna(subset=[col])
            if sub.empty:
                ax.set_title(f"{title}\n(Henüz veri yok)")
                continue
            groups = [sub[sub["condition"] == c][col].values for c in ("A", "B")]
            means = [np.mean(g) if len(g) else 0 for g in groups]
            sds = [np.std(g, ddof=1) if len(g) > 1 else 0 for g in groups]
            bars = ax.bar(["Koşul A\n(Sabit)", "Koşul B\n(Uyarlamalı)"], means, yerr=sds,
                          capsize=6, color=["#64748b", "#0284c7"], width=0.5, alpha=0.9)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_ylabel(ylabel)
            for bar, m in zip(bars, means):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02 * max(means or [1]),
                        f"{m:.2f}", ha="center", va="bottom", fontweight="bold")

        plt.tight_layout()
        plt.savefig(out_dir / "fig1_condition_comparison.png", dpi=200)
        plt.close(fig)

    # 2. Strateji Bazli Toparlanma (Adaptation Recovery Delta)
    if not df_rec.empty and not df_rec["recovery_delta"].dropna().empty:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        rec_clean = df_rec.dropna(subset=["recovery_delta"])
        strategies = ["short_summary", "question", "surprising_fact"]
        labels = ["Kısa Özet\n(short_summary)", "Soru Sorma\n(question)", "Şaşırtıcı Bilgi\n(surprising_fact)"]
        means, sds, counts = [], [], []
        for s in strategies:
            vals = rec_clean[rec_clean["strategy"] == s]["recovery_delta"].values
            means.append(float(np.mean(vals)) if len(vals) else 0.0)
            sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            counts.append(len(vals))

        colors = ["#0ea5e9", "#10b981", "#f59e0b"]
        bars = ax.bar(labels, means, yerr=sds, capsize=6, color=colors, width=0.5)
        ax.axhline(0, color="#334155", linewidth=1)
        ax.set_title("Stratejiye Göre Uyarlama Sonrası Katılım Toparlanması (ΔE)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Katılım Değişimi (Sonrası 15 sn − Öncesi 8 sn)")
        for bar, m, n in zip(bars, means, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{m:+.3f}\n(n={n})", ha="center", va="bottom", fontsize=9, fontweight="bold")

        plt.tight_layout()
        plt.savefig(out_dir / "fig2_strategy_recovery.png", dpi=200)
        plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="AID 466 Deney Veri Analizi ve Istatistik Boru Hatti")
    ap.add_argument("--data-dir", default=str(ROOT / "data"), help="CSV log klasoru (varsayilan: data)")
    ap.add_argument("--out-dir", default=str(ROOT / "results"), help="Cikti klasoru (varsayilan: results)")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"), help="Yapilandirma dosyasi")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    threshold = float(cfg["policy"]["threshold"])
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pids = discover_participants(data_dir)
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
    ].copy()

    # Katilimci ici (within-subject) A vs B eslestirmesi
    piv = df_valid.pivot_table(index="participant_id", columns="condition", aggfunc="first")

    lines = [
        "======================================================================",
        "AID 466 — DENEYSEL ANALIZ VE ISTATISTIK RAPORU",
        "======================================================================",
        f"Toplam taranan katilimci : {len(pids)} ({', '.join(pids)})",
        f"Toplam blok kaydi        : {len(df_blocks)} | Gecerli (dislama sonrasi): {len(df_valid)}",
        "",
        "1. HIPOTEZ TESTLERI (KATILIMCI ICI / WITHIN-SUBJECT: A vs B)",
        "----------------------------------------------------------------------",
    ]

    metrics = [
        ("mean_engagement", "Ortalama Katilim Skoru (0-1)"),
        ("pct_below_threshold", "Esik Alti Sure Yuzdesi (%)"),
        ("quiz_pct", "Hatirlama Testi Basarisi (%)"),
        ("mc_adaptation", "Manipulasyon Kontrolu (1-7)"),
        ("ues_total_mean", "UES-SF Toplam Katilim Puani (1-5)"),
        ("ues_focused_attention_mean", "UES-SF Odaklanmis Dikkat (FA)"),
        ("gs_likeability_mean", "Godspeed Hoslanilabilirlik (1-5)"),
        ("gs_perceived_intelligence_mean", "Godspeed Algilanan Zeka (1-5)"),
    ]

    for col, label in metrics:
        if ("A" in piv.columns.get_level_values(1)) and ("B" in piv.columns.get_level_values(1)) and (col in piv.columns.get_level_values(0)):
            a_arr = piv[(col, "A")].to_numpy(dtype=float)
            b_arr = piv[(col, "B")].to_numpy(dtype=float)
            lines.append(run_paired_test(a_arr, b_arr, label))
        else:
            lines.append(f"- {label}: A ve B kosullari henuz eslesmedi.\n")

    lines.extend([
        "2. ADAPTASYON TOPARLANMA ANALIZI (B KOSULU — RECOVERY DELTA)",
        "----------------------------------------------------------------------",
    ])
    if df_rec.empty:
        lines.append("Henuz uyarlama olayi (adaptation_triggered) kaydedilmemis.\n")
    else:
        for strat, grp in df_rec.groupby("strategy"):
            vals = grp["recovery_delta"].dropna()
            if len(vals) > 0:
                lines.append(
                    f"- {strat:16s}: n={len(vals):2d} | Ort. Toparlanma (Delta E) = {vals.mean():+.4f} "
                    f"(SS={vals.std():.4f})"
                )

    report_text = "\n".join(lines)
    (out_dir / "statistical_report.txt").write_text(report_text, encoding="utf-8")
    generate_plots(df_valid, df_rec, out_dir)

    print(report_text)
    print(f"\nTum tablolar ve grafikler kaydedildi: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())