"""Synthetic acted (--scripted) sessions: tick + event logs with simulated raw signals.

Only for testing the detector tooling (replay, evaluate_detectors, fit_evidence, fit_hmm)
before real acted sessions exist. The numbers are invented, rough look-alikes of what the
camera pipeline logs; results on them say NOTHING about the real detector.

    from src.analysis.synthetic import write_synthetic_session
    write_synthetic_session("analysis_out/synthetic", "S01", seed=1)

Each simulated person has their own baseline (scaled noise, head offset, blink rate). Per
label the signals move towards a target (phone: eyes down / off-screen, look_away: head
turned, drowsy: long closures + yawns, thinking: eyes up for a while, answering: jaw
moves + nods during a question window, lean_back: smaller face + fidget + wandering
gaze), with a ~2 s exponential transition between steps.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

from src.datalog.session_logger import detail, tick_columns

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_STEPS = [  # (dur, label, positive) - the same order as protocols/acted_v1.yaml
    (60, "engaged", 0), (20, "phone", 1), (20, "engaged", 0), (20, "look_away", 1), (20, "drowsy", 1),
    (20, "thinking", 0), (20, "answering", 0), (30, "lean_back", 1), (40, "engaged", 0),
]

# target means per label (only what differs from "engaged")
_ENGAGED = dict(gaze_on_screen=0.95, perclos=0.06, perclos_long=0.0, perclos_30s=0.04, yawn=0.0,
                head_dev=3.0, fidget=0.02, gaze_h=0.0, gaze_v=0.0, iod=0.120, smile=0.06, nod_p=0.06,
                nod_energy=0.6, blink_rate=15.0, blink_dur_mean=0.15, gaze_disp=3.0, jaw=0.05,
                brow_down=0.05, brow_up=0.08)
_TARGET = {
    "engaged": {},
    "phone": dict(gaze_on_screen=0.05, head_dev=22.0, gaze_v=-28.0, gaze_disp=2.5, nod_p=0.0, blink_rate=8.0),
    "look_away": dict(gaze_on_screen=0.10, head_dev=30.0, gaze_h=35.0, gaze_disp=4.0, nod_p=0.0),
    "drowsy": dict(gaze_on_screen=0.70, perclos=0.35, perclos_long=0.30, perclos_30s=0.20, head_dev=9.0,
                   blink_dur_mean=0.35, blink_rate=9.0, yawn_p=0.15, nod_p=0.0, jaw=0.15),
    "thinking": dict(gaze_on_screen=0.35, head_dev=10.0, gaze_v=18.0, gaze_disp=6.0, brow_up=0.3, nod_p=0.0),
    "answering": dict(gaze_on_screen=0.85, jaw=0.45, nod_p=0.35, nod_energy=1.5, gaze_disp=5.0, head_dev=5.0),
    "lean_back": dict(gaze_on_screen=0.60, iod=0.104, fidget=0.07, gaze_disp=9.0, head_dev=8.0, nod_p=0.0,
                      blink_rate=20.0),
}
_NOISE = dict(gaze_on_screen=0.06, perclos=0.04, perclos_long=0.03, perclos_30s=0.02, head_dev=1.5,
              fidget=0.01, gaze_h=3.0, gaze_v=3.0, iod=0.0015, smile=0.02, nod_energy=0.2, blink_rate=2.5,
              blink_dur_mean=0.03, gaze_disp=1.0, jaw=0.03, brow_down=0.02, brow_up=0.03)


def _clip01(x: float) -> float:
    return min(max(x, 0.0), 1.0)


class _Person:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.base = dict(_ENGAGED)
        self.base["iod"] = rng.uniform(0.10, 0.14)
        self.base["blink_rate"] = rng.uniform(8, 22)
        self.base["head_dev"] = rng.uniform(2, 5)
        self.noise_k = rng.uniform(0.7, 1.4)
        self.act_k = rng.uniform(0.6, 1.1)          # how strongly this person acts the instructions
        self.state = dict(self.base)

    def target(self, label: str) -> dict:
        t = dict(self.base)
        for k, v in _TARGET.get(label, {}).items():
            if k == "iod":
                t[k] = self.base["iod"] * (v / _ENGAGED["iod"])
            elif k in self.base:
                t[k] = self.base[k] + self.act_k * (v - self.base[k])
            else:
                t[k] = v
        return t

    def second(self, label: str, ctx: str) -> dict:
        tgt = self.target(label)
        a = 0.45                                     # ~2 s transition
        for k in self.base:
            self.state[k] += a * (tgt[k] - self.state[k])
        r = self.rng
        s = {k: v + r.gauss(0, _NOISE.get(k, 0) * self.noise_k) for k, v in self.state.items()}
        yawn = int(r.random() < tgt.get("yawn_p", 0.0))
        nod = int(r.random() < max(0.0, self.state["nod_p"]))
        jaw = _clip01(s["jaw"] + (0.5 if yawn else 0.0))
        row = {
            "gaze_on_screen": _clip01(s["gaze_on_screen"]), "perclos": _clip01(s["perclos"]),
            "perclos_long": _clip01(s["perclos_long"]), "perclos_30s": _clip01(s["perclos_30s"]),
            "yawn": yawn, "yawn_sec": float(yawn), "head_dev": abs(s["head_dev"]), "fidget": max(0.0, s["fidget"]),
            "mean_yaw": s["gaze_h"] * 0.6, "mean_pitch": s["gaze_v"] * 0.6, "mean_gaze_ratio": 0.5 + s["gaze_h"] / 140,
            "mean_ear": 0.3 * (1 - _clip01(s["perclos"])), "au_eyeBlinkLeft": _clip01(s["perclos"] + 0.1),
            "au_eyeBlinkRight": _clip01(s["perclos"] + 0.1), "au_jawOpen": jaw,
            "au_browDownLeft": _clip01(s["brow_down"]), "au_browDownRight": _clip01(s["brow_down"]),
            "au_browInnerUp": _clip01(s["brow_up"]), "gaze_h": s["gaze_h"], "gaze_v": s["gaze_v"],
            "mean_gaze_vratio": 0.5 + s["gaze_v"] / 120, "iod": max(0.05, s["iod"]), "smile": _clip01(s["smile"]),
            "nod": nod, "nod_energy": max(0.0, s["nod_energy"]), "blink_rate": max(0.0, s["blink_rate"]),
            "blink_dur_mean": max(0.05, s["blink_dur_mean"]), "gaze_disp": max(0.0, s["gaze_disp"]),
        }
        return row


def write_synthetic_session(out_dir: str | Path, pid: str, seed: int = 0, steps=None,
                            calibration_s: int = 30, segment_s: int = 40) -> tuple[Path, Path]:
    """Write <pid>_ticks.csv / <pid>_events.csv of a simulated acted session to out_dir."""
    rng = random.Random(seed)
    steps = steps or DEFAULT_STEPS
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = tick_columns()
    tp, ep = out / f"{pid}_ticks.csv", out / f"{pid}_events.csv"
    person = _Person(rng)
    events: list[tuple[float, str, str]] = []
    ticks: list[dict] = []
    t0_unix = 1.8e9

    def tick(t: float, phase: str, label: str = "", trans=None, **kw) -> None:
        row = {c: "" for c in cols}
        row.update(t_unix=f"{t0_unix + t:.3f}", t_session=f"{t:.3f}", participant_id=pid, sequence=1,
                   phase=phase, fresh=1, window_id=len(ticks) + 1, window_t=f"{t:.3f}", window_lag_s=0.01,
                   n_frames=15, valid=1, face_ratio=1.0, away=0, paused=0)
        row.update(kw)
        if label:
            row.update(label=label, label_transition=int(trans))
        ticks.append(row)

    events.append((0.0, "session_start", detail(sequence=1, blocks="K1-A", topics="bees", content="main",
                                                 validation=0, mode="animated", perception="synthetic")))
    events.append((0.0, "settings", detail(fidget_mode="rigid_velocity", detector="synthetic")))
    events.append((0.0, "calibration_start", detail(intro=1)))
    t = 0.0
    for _ in range(calibration_s):
        t += 1.0
        tick(t, "calibration", context="speaking", **{k: f"{v:.5g}" for k, v in person.second("engaged", "idle").items()})
    events.append((t, "calibration_done", detail(ok=1, threshold=0.4, threshold_mode="fixed")))
    total = sum(d for d, _, _ in steps)
    n_seg = math.ceil(total / segment_s)
    bstart = t
    events.append((t, "block_start", detail(block=1, condition="A", topic="bees", topic_key="K1", n_segments=n_seg)))
    seg = 0
    el = 0.0
    trans_s = 3.0
    for i, (dur, label, pos) in enumerate(steps):
        events.append((bstart + el, "script_step_start", detail(step=i + 1, label=label, positive=pos, dur_s=dur)))
        for k in range(int(dur)):
            if int(el) % segment_s == 0:
                if seg:
                    events.append((bstart + el, "segment_end", detail(segment=seg, strategy="standard")))
                seg += 1
                events.append((bstart + el, "segment_start", detail(segment=seg, strategy="standard", reason="fixed")))
            el += 1.0
            ctx = "question_window" if label == "answering" else "speaking"
            raw = person.second(label, ctx)
            tick(bstart + el, "block", label=label, trans=k < trans_s, block=1, condition="A", topic="bees",
                 segment_idx=seg, strategy="standard", speaking=1, context=ctx,
                 **{k2: f"{v:.5g}" for k2, v in raw.items()})
    events.append((bstart + el, "segment_end", detail(segment=seg, strategy="standard")))
    events.append((bstart + el, "script_end", detail(steps=len(steps))))
    events.append((bstart + el, "block_end", detail(block=1)))
    events.append((bstart + el, "session_end", detail(status="completed")))

    with open(tp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(ticks)
    with open(ep, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_unix", "t_session", "participant_id", "event", "detail"])
        for te, ev, d in events:
            w.writerow([f"{t0_unix + te:.3f}", f"{te:.3f}", pid, ev, d])
    return tp, ep


def write_synthetic_set(out_dir: str | Path, n: int = 6, seed: int = 0) -> list[Path]:
    """n simulated persons S01..Sn; returns the tick paths."""
    return [write_synthetic_session(out_dir, f"S{i + 1:02d}", seed=seed * 1000 + i)[0] for i in range(n)]
