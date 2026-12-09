"""AID 466 Adaptasyon Politikasi Duyarlilik ve Simulasyon Araci.

src/adaptation/policy.py modulunu hic degistirmeden farkli dinleyici profilleri
ve parametre kombinasyonlari uzerinde test eder.

Kullanim:
  python scripts/simulate_policy.py
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adaptation.policy import AdaptationPolicy  # noqa: E402

NAN = float("nan")


def generate_profile_scores(profile: str, n_segments: int = 6, seg_len_s: int = 45, seed: int = 42) -> list[float]:
    """270 saniyelik (6 segment x 45 sn) sentetik katilim skoru dizisi uretir."""
    rng = np.random.default_rng(seed)
    total_s = n_segments * seg_len_s
    scores = np.clip(rng.normal(0.74, 0.06, total_s), 0.05, 0.98).tolist()

    if profile == "odakli":
        # Kisa (3-4 sn) anlik dikkat dagilmalari: 8 sn esigini asmamali (false positive = 0)
        for start in (30, 110, 195):
            for t in range(start, min(start + 4, total_s)):
                scores[t] = 0.28

    elif profile == "dalgalanan":
        # 2. ve 4. segmentlerde 11 sn suren belirgin sikilma -> adaptasyon tetiklemeli
        for start in (55, 150):
            for t in range(start, min(start + 11, total_s)):
                scores[t] = 0.24

    elif profile == "cabuk_sikilan":
        # 20. saniyeden itibaren surekli dusuk dikkat -> cooldown ve rotasyon testi
        for t in range(20, total_s):
            scores[t] = float(np.clip(rng.normal(0.25, 0.05), 0.05, 0.38))

    elif profile == "gurultulu_yuz":
        # 60-65 arasi dusuk (6 sn), 66-69 arasi yuz kaybi (NaN), 70-73 arasi dusuk (4 sn -> toplam 10 sn)
        for t in range(60, 66):
            scores[t] = 0.22
        for t in range(66, 70):
            scores[t] = NAN
        for t in range(70, 74):
            scores[t] = 0.22
    else:
        raise ValueError(f"Bilinmeyen profil: {profile}")

    return scores


def simulate_single_block(
    scores: list[float],
    condition: str,
    threshold: float,
    low_duration_s: float,
    cooldown_s: float,
    default_strategy: str,
    alt_strategies: list[str],
    n_segments: int = 6,
    seg_len_s: int = 45,
    seed: int = 42,
) -> dict:
    pol = AdaptationPolicy(
        threshold=threshold,
        low_duration_s=low_duration_s,
        cooldown_s=cooldown_s,
        default_strategy=default_strategy,
        alt_strategies=alt_strategies,
        random_switches=2,
        tick_s=1.0,
        rng=random.Random(seed),
    )

    strategies_used = [pol.start_block(condition, n_segments)]
    n_disengaged_events = 0
    n_adaptations = 0
    n_cooldown_blocks = 0

    for t_idx, sc in enumerate(scores, start=1):
        t = float(t_idx)
        if pol.update(sc, t):
            n_disengaged_events += 1

        # Segment siniri kontrolu (son saniye haric)
        if t_idx % seg_len_s == 0 and len(strategies_used) < n_segments:
            st = pol.decide_next_strategy(t)
            strategies_used.append(st)
            if pol.last_reason in ("disengaged", "random"):
                n_adaptations += 1
            elif pol.last_reason == "cooldown":
                n_cooldown_blocks += 1

    consecutive_repeats = sum(
        1 for a, b in zip(strategies_used, strategies_used[1:])
        if a == b and a != default_strategy
    )

    return {
        "condition": condition,
        "threshold": threshold,
        "low_duration_s": low_duration_s,
        "cooldown_s": cooldown_s,
        "disengaged_triggers": n_disengaged_events,
        "adaptations_applied": n_adaptations,
        "cooldown_blocked": n_cooldown_blocks,
        "consecutive_alt_repeats": consecutive_repeats,
        "strategy_sequence": " -> ".join(strategies_used),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AID 466 Adaptasyon Politikasi Simulasyonu")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    pol_cfg = cfg["policy"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    profiles = ["odakli", "dalgalanan", "cabuk_sikilan", "gurultulu_yuz"]

    print("======================================================================")
    print("1. VARSAYILAN PARAMETRELERLE DINLEYICI PROFILI TESTI (A vs B vs C)")
    print(f"   (threshold={pol_cfg['threshold']}, low_duration_s={pol_cfg['low_duration_s']}, cooldown_s={pol_cfg['cooldown_s']})")
    print("======================================================================")

    profile_rows = []
    for prof in profiles:
        scores = generate_profile_scores(prof)
        for cond in ("A", "B", "C"):
            res = simulate_single_block(
                scores=scores,
                condition=cond,
                threshold=pol_cfg["threshold"],
                low_duration_s=pol_cfg["low_duration_s"],
                cooldown_s=pol_cfg["cooldown_s"],
                default_strategy=pol_cfg["default_strategy"],
                alt_strategies=pol_cfg["alt_strategies"],
            )
            res["profile"] = prof
            profile_rows.append(res)
            if cond == "B":
                print(
                    f"[{prof:14s}] Kosul B -> Uyarlama: {res['adaptations_applied']} | "
                    f"Cooldown Engeli: {res['cooldown_blocked']} | "
                    f"Tekrar Hatasi: {res['consecutive_alt_repeats']} | "
                    f"Akis: {res['strategy_sequence']}"
                )

    # 2. Parametre Duyarlilik Taramasi (Kosul B uzerinde)
    grid_rows = []
    for thr in (0.35, 0.40, 0.45):
        for low_d in (5, 8, 12):
            for cool in (15, 20, 30):
                for prof in profiles:
                    scores = generate_profile_scores(prof)
                    r = simulate_single_block(
                        scores=scores,
                        condition="B",
                        threshold=thr,
                        low_duration_s=low_d,
                        cooldown_s=cool,
                        default_strategy=pol_cfg["default_strategy"],
                        alt_strategies=pol_cfg["alt_strategies"],
                    )
                    r["profile"] = prof
                    grid_rows.append(r)

    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(out_dir / "policy_simulation.csv", index=False, encoding="utf-8-sig")

    # Duyarlilik grafigi (low_duration_s vs threshold)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sub = df_grid[(df_grid["cooldown_s"] == 20) & (df_grid["profile"].isin(["odakli", "dalgalanan", "cabuk_sikilan"]))]
    piv = sub.pivot_table(index="low_duration_s", columns="profile", values="adaptations_applied", aggfunc="mean")

    x = np.arange(len(piv.index))
    w = 0.25
    colors = {"odakli": "#10b981", "dalgalanan": "#0284c7", "cabuk_sikilan": "#f59e0b"}
    labels = {"odakli": "Odaklı (Yanlış Alarm Testi)", "dalgalanan": "Dalgalanan Dikkat", "cabuk_sikilan": "Çabuk Sıkılan"}

    for idx, col in enumerate(["odakli", "dalgalanan", "cabuk_sikilan"]):
        if col in piv.columns:
            ax.bar(x + (idx - 1) * w, piv[col].values, width=w, label=labels[col], color=colors[col])

    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(d)} sn" for d in piv.index])
    ax.set_xlabel("Kesintisiz Düşük Dikkat Süresi Eşiği (low_duration_s)")
    ax.set_ylabel("Ortalama Tetiklenen Uyarlama Sayısı (6 Segmentte)")
    ax.set_title("Politika Parametre Duyarlılığı (cooldown = 20 sn)", fontsize=11, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig3_policy_sensitivity.png", dpi=200)
    plt.close(fig)

    print("\nSimulasyon tamamlandi:")
    print(f"- Tablo : {out_dir / 'policy_simulation.csv'}")
    print(f"- Grafik: {out_dir / 'fig3_policy_sensitivity.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())