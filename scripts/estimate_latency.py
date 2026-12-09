r"""How fast does the system react to a drop in engagement? Old vs new settings.

    python scripts/estimate_latency.py [--seeds 300] [--csv analysis_out/latency.csv]

No camera, no pygame window: synthetic per-second engagement values (E) go through the
real smoothing (src/perception/engagement.py) and the real policy counter
(src/adaptation/policy.py).

Part 1 - "drop -> flag": seconds from the first low second to the window that sets
the disengaged flag, for each scenario and setting:
  ani        sudden drop 0.80 -> 0.20
  kademeli   gradual drop 0.80 -> 0.20 over 20 s
  gurultulu  sudden drop to 0.25 with noise (sd 0.12), mean over --seeds runs
  esige_yakin drop to 0.32 with noise (sd 0.15): bored, but the score keeps touching
             the threshold; mean over --seeds runs
  aralikli   low 0.25, but every 6th second the person looks back (E 0.90); mean 0.36
Settings: old = 8 s moving average + reset counter; new = EWMA tau 4 s + leaky counter
(and the two mixed variants, to show what each change contributes). Values come from
config/default.yaml (threshold, low_duration_s, smoothing_sec, ewma_tau_s).

Part 2 - "drop -> adaptive segment": the adaptation is applied at the next segment
boundary. The real segment durations are read from the mp3 files of content/topics.json
(standard variant, the one played until the first adaptation). The drop moment is drawn
uniformly over each block; reported is the time until the next segment starts
(mean, median, 90th percentile) and how often the block ends before that.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.adaptation.policy import AdaptationPolicy  # noqa: E402
from src.perception.engagement import EngagementScorer  # noqa: E402
from src.robot.audio_info import mp3_duration_s  # noqa: E402
from src.robot.narration import audio_filename  # noqa: E402
from src.robot.settings import AUDIO_DIR  # noqa: E402

PRE_S = 30           # engaged seconds before the drop
POST_S = 120         # seconds simulated after the drop


def scenario(name: str, rng: random.Random) -> list[float]:
    pre = [0.80] * PRE_S
    if name == "ani":
        post = [0.20] * POST_S
    elif name == "kademeli":
        post = [0.80 - 0.60 * min(1.0, (k + 1) / 20) for k in range(POST_S)]
    elif name == "gurultulu":
        pre = [min(1, max(0, 0.80 + rng.gauss(0, 0.12))) for _ in range(PRE_S)]
        post = [min(1, max(0, 0.25 + rng.gauss(0, 0.12))) for _ in range(POST_S)]
    elif name == "esige_yakin":
        pre = [min(1, max(0, 0.80 + rng.gauss(0, 0.12))) for _ in range(PRE_S)]
        post = [min(1, max(0, 0.32 + rng.gauss(0, 0.15))) for _ in range(POST_S)]
    elif name == "aralikli":
        post = [0.90 if k % 6 == 5 else 0.25 for k in range(POST_S)]
    else:
        raise ValueError(name)
    return pre + post


SCENARIOS = ["ani", "kademeli", "gurultulu", "esige_yakin", "aralikli"]
NOISY = ("gurultulu", "esige_yakin")


def settings(cfg: dict) -> list[tuple[str, str, str]]:
    return [("eski (MA8 + reset)", "moving_average", "reset"),
            ("EWMA + reset", "ewma", "reset"),
            ("MA8 + leaky", "moving_average", "leaky"),
            ("yeni (EWMA + leaky)", "ewma", "leaky")]


def flag_latency(cfg: dict, smoothing: str, counter: str, es: list[float]) -> float:
    """Seconds from the first post-drop second to the window that sets the flag (inclusive)."""
    p, pol = cfg["perception"], cfg["policy"]
    sc = EngagementScorer(None, smoothing_sec=p.get("smoothing_sec", 8), smoothing=smoothing,
                          ewma_tau_s=p.get("ewma_tau_s", 4.0))
    policy = AdaptationPolicy(pol["threshold"], pol["low_duration_s"], pol["cooldown_s"],
                              pol["default_strategy"], pol["alt_strategies"], counter=counter)
    policy.start_block("B", 8)
    for k, e in enumerate(es):
        if policy.update(sc._smooth(e), float(k + 1)) and k >= PRE_S:
            return float(k - PRE_S + 1)
        if policy.disengaged_flag and k < PRE_S:      # false alarm before the drop: restart
            policy.start_block("B", 8)
    return math.nan


def segment_durations(content: Path, strategy: str) -> dict[str, list[float]]:
    data = json.loads(content.read_text(encoding="utf-8"))
    out = {}
    for t in data["topics"]:
        out[t["id"]] = [mp3_duration_s(AUDIO_DIR / audio_filename(t, s, strategy)) for s in t["segments"]]
    return out


def wait_for_boundary(durs: list[float], latency: float, rng: random.Random, n: int = 4000):
    """(times from drop to the next segment start, share of drops with no boundary left)."""
    bounds, t = [], 0.0
    for d in durs:
        t += d
        bounds.append(t)
    total, starts = bounds[-1], bounds[:-1]      # the last boundary is the block end
    waits, none = [], 0
    for _ in range(n):
        drop = rng.uniform(0, total)
        flag = drop + latency
        nxt = next((b for b in starts if b >= flag), None)
        if nxt is None:
            none += 1
        else:
            waits.append(nxt - drop)
    return waits, none / n


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return math.nan
    s = sorted(vals)
    return s[min(len(s) - 1, int(q * len(s)))]


def main() -> int:
    ap = argparse.ArgumentParser(description="Reaction time of smoothing + policy, old vs new settings.")
    ap.add_argument("--seeds", type=int, default=300, help="runs for the noisy scenario")
    ap.add_argument("--content", default=str(ROOT / "content" / "topics.json"))
    ap.add_argument("--csv", default=None, help="also write the tables to this CSV")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    pol = cfg["policy"]
    print(f"Esik {pol['threshold']}, low_duration_s {pol['low_duration_s']}, "
          f"MA penceresi {cfg['perception'].get('smoothing_sec', 8)} sn, "
          f"EWMA tau {cfg['perception'].get('ewma_tau_s', 4)} sn\n")

    rows = []
    lat: dict[tuple[str, str], float] = {}
    print("1) Dususten bayraga kadar gecen sure (sn)")
    header = f"{'ayar':22s}" + "".join(f"{s:>12s}" for s in SCENARIOS)
    print(header)
    for name, sm, ctr in settings(cfg):
        line = f"{name:22s}"
        for sc_name in SCENARIOS:
            runs = args.seeds if sc_name in NOISY else 1
            vals = [flag_latency(cfg, sm, ctr, scenario(sc_name, random.Random(seed))) for seed in range(runs)]
            ok = [v for v in vals if not math.isnan(v)]
            v = statistics.mean(ok) if ok else math.nan
            lat[(name, sc_name)] = v
            miss = "" if len(ok) == len(vals) else f"*{len(vals) - len(ok)}"
            line += f"{(f'{v:.1f}' if not math.isnan(v) else 'yok') + miss:>12s}"
            rows.append({"part": "flag", "setting": name, "scenario": sc_name, "mean_s": v, "n": len(ok)})
        print(line)
    print("   (yok = 120 sn icinde bayrak kalkmadi; *k = k kosuda kalkmadi)\n")

    durs = segment_durations(Path(args.content), pol["default_strategy"])
    print("2) Bolum sureleri (standart varyant, mp3'ten, sn)")
    for topic, d in durs.items():
        print(f"   {topic:10s} " + " ".join(f"{x:5.1f}" for x in d) + f"   toplam {sum(d):6.1f}, ort {statistics.mean(d):.1f}")
    print()
    print("3) Dususten uyarlamali bolumun baslamasina kadar beklenen sure (sn)")
    print(f"   {'ayar':22s} {'senaryo':10s} {'konu':10s} {'ort':>6s} {'medyan':>7s} {'p90':>6s} {'blok bitti':>11s}")
    rng = random.Random(0)
    for name, _, _ in settings(cfg):
        for sc_name in ("ani", "kademeli", "esige_yakin"):
            L = lat[(name, sc_name)]
            for topic, d in durs.items():
                waits, none = wait_for_boundary(d, L, rng) if not math.isnan(L) else ([], 1.0)
                m = statistics.mean(waits) if waits else math.nan
                med = statistics.median(waits) if waits else math.nan
                print(f"   {name:22s} {sc_name:10s} {topic:10s} {m:6.1f} {med:7.1f} {pct(waits, 0.9):6.1f} {100 * none:10.0f}%")
                rows.append({"part": "segment", "setting": name, "scenario": sc_name, "topic": topic,
                             "mean_s": m, "median_s": med, "p90_s": pct(waits, 0.9), "no_boundary_share": none})
    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        keys = ["part", "setting", "scenario", "topic", "mean_s", "median_s", "p90_s", "no_boundary_share", "n"]
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nCSV: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
