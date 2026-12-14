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
  9. baseline drift within a block: median of the first vs the last check.drift_window_s
     seconds of the raw signals (DRIFT_FEATURES), in units of the calibration's robust SD
     (1.4826 * MAD, with a floor); warning above check.drift_warn_sd (camera logs only)
 10. away ratio per block (seconds with the face lost long enough, perception.face_lost_*);
     warning above check.away_warn_ratio
 11. robot expressions (expression_start): counts per condition and the rate per segment
     of curious / listening / surprised; warning if A and B differ by more than
     check.expression_rate_diff_max per segment (the rules are the same in both, but
     the strategies' texts differ, e.g. "question" adds a curious + listening)
 12. validation mode: every finished segment has a boredom rating (warning otherwise);
     the segment_end -> segment_start check (2) is skipped there (the rating screen is
     in between)
 13. C blocks: random or yoked (run_session --yoked-from); a yoked block must replay the
     logged plan (block_start yoked=...) exactly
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
# slow signals for the drift check, with the smallest SD that counts (feature units)
DRIFT_FEATURES = {"mean_yaw": 1.0, "mean_pitch": 1.0, "head_dev": 1.0, "mean_ear": 0.01,
                  "mean_gaze_ratio": 0.02, "fidget": 0.005}
EXPR_TYPES = ("curious", "listening", "surprised")


def median(v: list[float]) -> float:
    v = sorted(x for x in v if not math.isnan(x))
    if not v:
        return NAN
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


def robust_sd(v: list[float], floor: float) -> float:
    m = median(v)
    if math.isnan(m):
        return NAN
    return max(floor, 1.4826 * median([abs(x - m) for x in v if not math.isnan(x)]))


def drift_sd(first: list[dict], last: list[dict], cal: list[dict]) -> dict[str, float]:
    """(median(last) - median(first)) / calibration robust SD per drift feature."""
    out = {}
    for k, floor in DRIFT_FEATURES.items():
        sd = robust_sd([r.get(k, NAN) for r in cal], floor)
        a, b = median([r.get(k, NAN) for r in first]), median([r.get(k, NAN) for r in last])
        if not any(math.isnan(x) for x in (sd, a, b)):
            out[k] = (b - a) / sd
    return out


def parse_plan(text: str | None) -> dict[int, str]:
    """'2:short_summary-4:question' -> {2: 'short_summary', 4: 'question'}."""
    out = {}
    for part in (text or "").split("-"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[int(k)] = v
    return out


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


def low_run_max(ticks: list[dict], threshold: float, tick_s: float, counter: str = "reset",
                low_s_cap: float | None = None) -> float:
    """Highest value of the policy's low-run counter (NaN neither adds nor resets).
    counter reset: longest unbroken run below the threshold; leaky: a score at or above
    the threshold takes tick_s off instead of resetting."""
    run = best = 0.0
    for r in ticks:
        s = r["score"]
        if math.isnan(s):
            continue
        if s < threshold:
            run += tick_s
            if counter == "leaky":
                run = min(run, low_s_cap) if low_s_cap else run
        else:
            run = max(0.0, run - tick_s) if counter == "leaky" else 0.0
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
                  "window_lag_s", "n_frames", "proc_ms", "away", *DRIFT_FEATURES):
            r[k] = fnum(r.get(k))
    events = []
    for r in read_csv(events_path):
        events.append({"t": fnum(r["t_session"]), "event": r["event"], "d": parse_detail(r["detail"])})

    rep = Report()
    print(f"Log: {ticks_path.name}, {events_path.name}  ({len(ticks)} tick, {len(events)} olay)")
    settings = next((e["d"] for e in events if e["event"] == "settings"), {})
    counter = settings.get("counter", "reset" if not settings else pol.get("counter", "reset"))
    if settings:
        rep.add("BILGI", "ayarlar", ", ".join(f"{k}={v}" for k, v in settings.items()))
    # the threshold actually used (personal threshold_mode logs it in calibration_done)
    for e in events:
        if e["event"] == "calibration_done" and not math.isnan(fnum(e["d"].get("threshold"))):
            thr = fnum(e["d"]["threshold"])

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
    validation = (start or {"d": {}})["d"].get("validation") == "1" or any(
        e["event"] == "boredom_rating" for e in events)
    if validation:
        rep.add("BILGI", "bolum gecisi", "dogrulama modu: puanlama ekrani arada, kontrol edilmedi")
    elif gaps:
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
                   "topic": e["d"].get("topic", "?"), "t0": e["t"], "t1": math.inf, "ev": [],
                   "yoked": e["d"].get("yoked"), "yoked_from": e["d"].get("yoked_from")}
            blocks.append(cur)
        elif cur is not None:
            cur["ev"].append(e)
            if e["event"] in ("block_end", "aborted"):
                cur["t1"] = e["t"]
                cur = None

    cal_ticks = [r for r in ticks if r.get("phase") == "calibration" and r.get("fresh") == 1]
    has_raw = any(not math.isnan(r.get("mean_yaw", NAN)) for r in ticks)
    expr_by_cond: dict[str, dict] = {}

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
                run = low_run_max(window, thr, tick_s, counter, low_s)
                rep.check(run >= low_s - EPS, f"{tag}: uyarlama oncesi dusuk skor",
                          f"t={a['t']:.1f} sn: sayac en fazla {run:.0f} sn, esik {thr} (gerekli {low_s}, sayac {counter})")
            # 4. cooldown
            at = [a["t"] for a in adapts]
            dmin = min((y - x for x, y in zip(at, at[1:])), default=None)
            if dmin is not None:
                rep.check(dmin >= cool_s - EPS, f"{tag}: bekleme suresi",
                          f"uyarlamalar arasi en kisa {dmin:.1f} sn (gerekli {cool_s})")
            if not adapts:
                rep.add("UYARI", f"{tag}: uyarlama sayisi", "B blogunda hic uyarlama yok (manipulasyon)")

        # 13. C: random or yoked
        if b["cond"] == "C":
            got = {int(fnum(a["d"].get("segment"))): a["d"].get("strategy") for a in adapts}
            if b["yoked"] is not None:
                plan = parse_plan(b["yoked"])
                done = {k: v for k, v in plan.items() if any(int(fnum(e["d"].get("segment"))) == k for e in seg_starts)}
                rep.check(got == done and all(a["d"].get("reason") == "yoked" for a in adapts),
                          f"{tag}: yoked plan", f"kaynak {b['yoked_from']}: plan {plan or '-'}, oynanan {got or '-'}")
            else:
                rep.add("BILGI", f"{tag}: rastgele", f"uyarlanan bolumler {got or '-'}")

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
            # rating ticks (validation mode) belong to the block too: their windows are not "skipped"
            ids = [r["window_id"] for r in ticks if r.get("phase") in ("block", "rating")
                   and r["block"] == b["no"] and r["fresh"] == 1]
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

        # 9. baseline drift within the block (camera logs)
        win_s = chk.get("drift_window_s", 30)
        live = [r for r in bticks if r.get("fresh") == 1]
        if has_raw and cal_ticks and live and live[-1]["t_session"] - live[0]["t_session"] >= 2 * win_s:
            t_first, t_last = live[0]["t_session"] + win_s, live[-1]["t_session"] - win_s
            d = drift_sd([r for r in live if r["t_session"] <= t_first],
                         [r for r in live if r["t_session"] >= t_last], cal_ticks)
            if d:
                worst = max(d, key=lambda k: abs(d[k]))
                lim = chk.get("drift_warn_sd", 2.0)
                rep.add("BILGI" if abs(d[worst]) <= lim else "UYARI", f"{tag}: taban kaymasi",
                        f"ilk/son {win_s} sn medyan farki (kalibrasyon SD): "
                        + ", ".join(f"{k} {v:+.1f}" for k, v in d.items()) + f" (uyari |x|>{lim})")

        # 10. away ratio
        aw = [r["away"] for r in bticks if not math.isnan(r.get("away", NAN))]
        if aw:
            ratio = sum(a == 1 for a in aw) / len(aw)
            lim = chk.get("away_warn_ratio", 0.2)
            rep.add("BILGI" if ratio <= lim else "UYARI", f"{tag}: uzakta (away)",
                    f"%{100 * ratio:.0f} saniye yuz kayip sayildi (uyari > %{100 * lim:.0f})")

        # 11. expressions
        ex = [e for e in ev if e["event"] == "expression_start"]
        if ex:
            c = expr_by_cond.setdefault(b["cond"], {"n_seg": 0, **{t: 0 for t in EXPR_TYPES}, "all": 0})
            c["n_seg"] += len(seg_starts)
            c["all"] += len(ex)
            for e in ex:
                if e["d"].get("type") in EXPR_TYPES:
                    c[e["d"]["type"]] += 1

        # 12. ratings (validation)
        if validation:
            ends = [e for e in ev if e["event"] == "segment_end"]
            rated = {e["d"].get("segment") for e in ev if e["event"] == "boredom_rating"}
            missing = [e["d"].get("segment") for e in ends if e["d"].get("segment") not in rated]
            rep.add("BILGI" if not missing else "UYARI", f"{tag}: sikilma puani",
                    f"{len(rated)}/{len(ends)} biten bolum puanlandi" + (f", eksik: {missing}" if missing else ""))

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

    # 11. expressions A vs B
    for cond, c in sorted(expr_by_cond.items()):
        n = max(1, c["n_seg"])
        rep.add("BILGI", f"ifadeler ({cond})", f"{c['n_seg']} bolum, {c['all']} olay; bolum basina "
                + ", ".join(f"{t} {c[t] / n:.2f}" for t in EXPR_TYPES))
    if "A" in expr_by_cond and "B" in expr_by_cond:
        a, b = expr_by_cond["A"], expr_by_cond["B"]
        diff = abs(sum(b[t] for t in EXPR_TYPES) / max(1, b["n_seg"]) - sum(a[t] for t in EXPR_TYPES) / max(1, a["n_seg"]))
        lim = chk.get("expression_rate_diff_max", 0.5)
        rep.add("BILGI" if diff <= lim else "UYARI", "ifadeler A-B farki",
                f"bolum basina ifade (curious+listening+surprised) farki {diff:.2f} (uyari > {lim})")

    width = max(len(n) for _, n, _ in rep.rows)
    for s, n, m in rep.rows:
        print(f"[{s:5s}] {n:<{width}}  {m}")
    print("SONUC:", "KALDI" if rep.failed else "GECTI")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
