r"""Check one session's logs and print a pass/fail report.

    python scripts/check_session_log.py data/P01

(also accepts P01, data/P01_ticks.csv or data/P01_events.csv). Limits come from
config/default.yaml (policy and check sections).

Checks:
  1. tick intervals: mean within check.tick_mean_min_s..tick_mean_max_s, max <= check.tick_max_s
  2. segment_end -> next segment_start delay < check.segment_gap_max_s
  3. before every adaptation in B: a run of >= policy.low_duration_s below the threshold since
     the previous adaptation (or the block start); the counter is not reset at plain segment
     boundaries. Recomputed from the logged scores of fresh ticks; NaN skipped, paused excluded
  4. adaptations in B at least policy.cooldown_s apart
  5. never the same alternative strategy twice in a row
  6. no adaptation (and only the default strategy) in A blocks
  7. per block: mean face_ratio, invalid seconds, time below threshold (report; warning
     below 0.8 face tracking, proposal Sec. 5.3) and at least one adaptation in B (warning)
  8. perception freshness in blocks: share of ticks with a new window (fresh = 1) >=
     check.fresh_min_ratio, at most check.max_stale_run stale ticks in a row, no window
     skipped (window_id step > 1); also reports frames per window and processing time
Exit code 0 if nothing failed, 1 otherwise.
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

from src.datalog.session_logger import parse_detail  # noqa: E402

NAN = float("nan")
EPS = 1e-6
FACE_MIN = 0.8   # proposal Sec. 5.3: exclude if the face is tracked in < 80% of frames


def fnum(s: str | None) -> float:
    try:
        return float(s) if s not in (None, "") else NAN
    except ValueError:
        return NAN


def resolve(arg: str) -> tuple[Path, Path]:
    p = str(arg)
    for suffix in ("_ticks.csv", "_events.csv"):
        if p.endswith(suffix):
            p = p[: -len(suffix)]
    base = Path(p)
    if not base.parent.parts and not Path(p + "_ticks.csv").exists():
        base = ROOT / "data" / p
    return Path(str(base) + "_ticks.csv"), Path(str(base) + "_events.csv")


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Report:
    def __init__(self):
        self.rows: list[tuple[str, str, str]] = []

    def add(self, status: str, name: str, msg: str) -> None:
        self.rows.append((status, name, msg))

    def check(self, ok: bool, name: str, msg: str) -> None:
        self.add("GECTI" if ok else "KALDI", name, msg)

    @property
    def failed(self) -> bool:
        return any(s == "KALDI" for s, _, _ in self.rows)


def low_run_max(ticks: list[dict], threshold: float, tick_s: float) -> float:
    """Longest run below the threshold, as the policy counts it (NaN neither adds nor resets)."""
    run = best = 0.0
    for r in ticks:
        s = r["score"]
        if math.isnan(s):
            continue
        run = run + tick_s if s < threshold else 0.0
        best = max(best, run)
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description="Check a session log.")
    ap.add_argument("log", help="data/<ID> (or <ID>)")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    pol, chk = cfg["policy"], cfg["check"]
    thr, low_s, cool_s, tick_s = pol["threshold"], pol["low_duration_s"], pol["cooldown_s"], pol["tick_s"]
    default = pol["default_strategy"]

    ticks_path, events_path = resolve(args.log)
    for p in (ticks_path, events_path):
        if not p.exists():
            print(f"HATA: dosya yok: {p}")
            return 2

    ticks = read_csv(ticks_path)
    for r in ticks:
        for k in ("t_session", "score", "face_ratio", "paused", "block", "fresh", "window_id",
                  "window_lag_s", "n_frames", "proc_ms"):
            r[k] = fnum(r.get(k))
    events = []
    for r in read_csv(events_path):
        events.append({"t": fnum(r["t_session"]), "event": r["event"], "d": parse_detail(r["detail"])})

    rep = Report()
    print(f"Log: {ticks_path.name}, {events_path.name}  ({len(ticks)} tick, {len(events)} olay)")

    # --- session status ---------------------------------------------------------------
    start = next((e for e in events if e["event"] == "session_start"), None)
    end = next((e for e in events if e["event"] == "session_end"), None)
    if start:
        rep.add("BILGI", "oturum", ", ".join(f"{k}={v}" for k, v in start["d"].items()))
    status = end["d"].get("status", "?") if end else "session_end yok"
    rep.add("BILGI" if status == "completed" else "UYARI", "durum", status)
    for e in events:
        if e["event"] == "calibration_done":
            rep.add("BILGI" if e["d"].get("ok") == "1" else "UYARI", "kalibrasyon",
                    f"ok={e['d'].get('ok')} gecerli {e['d'].get('valid_s')}/{e['d'].get('total_s')} sn")

    # --- 1. tick intervals ----------------------------------------------------------------
    ts = [r["t_session"] for r in ticks]
    diffs = [b - a for a, b in zip(ts, ts[1:])]
    if diffs:
        mean, mx = sum(diffs) / len(diffs), max(diffs)
        rep.check(chk["tick_mean_min_s"] <= mean <= chk["tick_mean_max_s"] and mx <= chk["tick_max_s"] + EPS,
                  "tick araligi", f"ort {mean:.3f} sn, max {mx:.3f} sn "
                  f"(sinir: ort {chk['tick_mean_min_s']}-{chk['tick_mean_max_s']}, max {chk['tick_max_s']})")
    else:
        rep.check(False, "tick araligi", "2'den az tick")

    # --- 2. segment_end -> segment_start ------------------------------------------------
    gaps = []
    for i, e in enumerate(events):
        if e["event"] != "segment_end":
            continue
        for nxt in events[i + 1:]:
            if nxt["event"] == "segment_start":
                gaps.append(nxt["t"] - e["t"])
                break
            if nxt["event"] in ("block_end", "segment_end", "aborted", "session_end"):
                break
    if gaps:
        rep.check(max(gaps) < chk["segment_gap_max_s"], "bolum gecisi",
                  f"{len(gaps)} gecis, max {max(gaps) * 1000:.0f} ms (sinir {chk['segment_gap_max_s'] * 1000:.0f} ms)")
    else:
        rep.add("BILGI", "bolum gecisi", "bolum gecisi yok")

    # --- per block ----------------------------------------------------------------------------
    blocks = []
    cur = None
    for e in events:
        if e["event"] == "block_start":
            cur = {"no": int(e["d"].get("block", len(blocks) + 1)), "cond": e["d"].get("condition", "?"),
                   "topic": e["d"].get("topic", "?"), "t0": e["t"], "t1": math.inf, "ev": []}
            blocks.append(cur)
        elif cur is not None:
            cur["ev"].append(e)
            if e["event"] in ("block_end", "aborted"):
                cur["t1"] = e["t"]
                cur = None

    for b in blocks:
        tag = f"blok {b['no']} ({b['cond']}, {b['topic']})"
        ev = b["ev"]
        adapts = [e for e in ev if e["event"] == "adaptation_triggered"]
        seg_starts = [e for e in ev if e["event"] == "segment_start"]
        bticks = [r for r in ticks if r.get("phase") == "block" and r["block"] == b["no"]]
        active = [r for r in bticks if r["paused"] != 1]

        if b["cond"] == "A":
            bad = [e["d"].get("strategy") for e in seg_starts if e["d"].get("strategy") != default]
            rep.check(not adapts and not bad, f"{tag}: uyarlama yok",
                      f"{len(adapts)} uyarlama, standart disi bolum: {bad or '-'}")

        if b["cond"] == "B":
            # 3. enough low time before each adaptation
            prev = b["t0"]
            for a in adapts:
                if a["d"].get("reason") != "disengaged":
                    continue
                window = [r for r in active if prev < r["t_session"] <= a["t"]
                          and (math.isnan(r["fresh"]) or r["fresh"] == 1)]
                prev = a["t"]
                run = low_run_max(window, thr, tick_s)
                rep.check(run >= low_s - EPS, f"{tag}: uyarlama oncesi dusuk skor",
                          f"t={a['t']:.1f} sn: {run:.0f} sn esik ({thr}) alti (gerekli {low_s})")
            # 4. cooldown
            at = [a["t"] for a in adapts]
            dmin = min((y - x for x, y in zip(at, at[1:])), default=None)
            if dmin is not None:
                rep.check(dmin >= cool_s - EPS, f"{tag}: bekleme suresi",
                          f"uyarlamalar arasi en kisa {dmin:.1f} sn (gerekli {cool_s})")
            if not adapts:
                rep.add("UYARI", f"{tag}: uyarlama sayisi", "B blogunda hic uyarlama yok (manipulasyon)")

        # 5. never the same alternative twice in a row
        strat = [a["d"].get("strategy") for a in adapts]
        repeats = [s for s, n in zip(strat, strat[1:]) if s == n]
        seg_strat = [e["d"].get("strategy") for e in seg_starts]
        repeats += [s for s, n in zip(seg_strat, seg_strat[1:]) if s == n and s != default]
        if b["cond"] != "A" or strat:
            rep.check(not repeats, f"{tag}: ust uste ayni strateji yok",
                      f"uyarlamalar: {' -> '.join(strat) or '-'}")

        # 8. perception freshness
        if bticks and not all(math.isnan(r["fresh"]) for r in bticks):
            fresh = [r["fresh"] == 1 for r in bticks]
            ratio = sum(fresh) / len(fresh)
            run = longest = 0
            for f in fresh:
                run = 0 if f else run + 1
                longest = max(longest, run)
            ids = [r["window_id"] for r in bticks if r["fresh"] == 1]
            skipped = sum(int(y - x - 1) for x, y in zip(ids, ids[1:]) if y - x > 1)
            lags = [r["window_lag_s"] for r in bticks if not math.isnan(r["window_lag_s"])]
            nf = [r["n_frames"] for r in bticks if not math.isnan(r["n_frames"])]
            pm = [r["proc_ms"] for r in bticks if not math.isnan(r["proc_ms"])]
            rep.check(ratio >= chk["fresh_min_ratio"] and longest <= chk["max_stale_run"] and skipped == 0,
                      f"{tag}: algi tazeligi",
                      f"fresh %{100 * ratio:.0f} (sinir %{100 * chk['fresh_min_ratio']:.0f}), art arda bayat en fazla "
                      f"{longest} (sinir {chk['max_stale_run']}), atlanan pencere {skipped}")
            rep.add("BILGI", f"{tag}: algi hizi",
                    (f"pencere basina kare ort {sum(nf) / len(nf):.1f} (min {min(nf):.0f})" if nf else "kare sayisi yok")
                    + (f", kare isleme ort {sum(pm) / len(pm):.0f} ms" if pm else "")
                    + (f", pencere->log gecikmesi max {max(lags) * 1000:.0f} ms" if lags else ""))
        elif bticks:
            rep.add("UYARI", f"{tag}: algi tazeligi", "fresh sutunu yok (eski log), kontrol edilemedi")

        # 7. face tracking and low-engagement time
        fr = [r["face_ratio"] for r in bticks if not math.isnan(r["face_ratio"])]
        valid_scores = [r["score"] for r in active if not math.isnan(r["score"])]
        fr_mean = sum(fr) / len(fr) if fr else NAN
        low_pct = 100 * sum(s < thr for s in valid_scores) / len(valid_scores) if valid_scores else NAN
        nan_n = sum(math.isnan(r["score"]) for r in bticks)
        msg = (f"face_ratio ort {fr_mean:.2f}, {len(bticks)} tick ({nan_n} skorsuz), "
               f"esik alti %{low_pct:.0f}, {len(adapts)} uyarlama")
        rep.add("BILGI" if fr_mean >= FACE_MIN else "UYARI", f"{tag}: ozet", msg)

    if not blocks:
        rep.add("UYARI", "bloklar", "hic blok yok")

    width = max(len(n) for _, n, _ in rep.rows)
    for s, n, m in rep.rows:
        print(f"[{s:5s}] {n:<{width}}  {m}")
    print("SONUC:", "KALDI" if rep.failed else "GECTI")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
