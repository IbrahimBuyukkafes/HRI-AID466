"""Reading one session's logs (data/<ID>_ticks.csv + data/<ID>_events.csv) for the
offline tools: replay, fit_weights, analyze_adaptations.

Everything here works on the logged numbers only (no camera, no pygame)."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

from src.datalog.session_logger import parse_detail

NAN = float("nan")
TEXT_COLS = {"participant_id", "phase", "condition", "topic", "strategy", "context", "label"}


def fnum(s) -> float:
    try:
        return float(s) if s not in (None, "") else NAN
    except (TypeError, ValueError):
        return NAN


def resolve(arg: str | Path, root: Path | None = None) -> tuple[Path, Path]:
    """data/P01, P01, data/P01_ticks.csv or data/P01_events.csv -> (ticks, events)."""
    p = str(arg)
    for suffix in ("_ticks.csv", "_events.csv"):
        if p.endswith(suffix):
            p = p[: -len(suffix)]
    base = Path(p)
    if root is not None and not base.parent.parts and not Path(p + "_ticks.csv").exists():
        base = root / "data" / p
    return Path(str(base) + "_ticks.csv"), Path(str(base) + "_events.csv")


@dataclass
class Event:
    t: float
    event: str
    d: dict[str, str]


@dataclass
class Segment:
    block: int
    index: int                 # 1-based segment number in the topic
    strategy: str
    t0: float                  # segment_start (session clock)
    t1: float = math.inf       # segment_end
    rating: float = NAN        # boredom_rating value (validation mode)
    rating_rt: float = NAN
    observer: float = NAN      # observer label 0/1 (validation mode)


@dataclass
class Block:
    no: int
    condition: str
    topic: str
    n_segments: int
    t0: float
    t1: float = math.inf
    segments: list[Segment] = field(default_factory=list)
    adaptations: list[Event] = field(default_factory=list)


@dataclass
class Session:
    pid: str
    ticks: list[dict]
    events: list[Event]
    blocks: list[Block]
    settings: dict[str, str]
    start: dict[str, str]

    @property
    def has_raw(self) -> bool:
        """True if the ticks carry camera signals (False for --mock logs)."""
        return any(not math.isnan(r.get("gaze_on_screen", NAN)) for r in self.ticks)

    @property
    def validation(self) -> bool:
        return self.start.get("validation") == "1" or any(e.event == "boredom_rating" for e in self.events)

    def calibration_ticks(self) -> list[dict]:
        """Fresh calibration ticks of the LAST calibration before the first block."""
        first_block = min((b.t0 for b in self.blocks), default=math.inf)
        starts = [e.t for e in self.events if e.event == "calibration_start" and e.t < first_block]
        t_from = starts[-1] if starts else -math.inf
        return [r for r in self.ticks if r.get("phase") == "calibration" and r.get("fresh") == 1
                and r.get("window_t", r["t_session"]) > t_from]

    def threshold(self, default: float) -> float:
        """Policy threshold that was used (calibration_done threshold=..., else default)."""
        for e in reversed(self.events):
            if e.event == "calibration_done" and "threshold" in e.d:
                v = fnum(e.d["threshold"])
                if not math.isnan(v):
                    return v
        return default


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_session(arg: str | Path, root: Path | None = None) -> Session:
    tp, ep = resolve(arg, root)
    if not tp.exists() or not ep.exists():
        raise FileNotFoundError(f"log not found: {tp} / {ep}")
    ticks = []
    for r in read_csv(tp):
        ticks.append({k: (v if k in TEXT_COLS else fnum(v)) for k, v in r.items()})
    events = [Event(fnum(r["t_session"]), r["event"], parse_detail(r["detail"])) for r in read_csv(ep)]
    pid = ticks[0]["participant_id"] if ticks else tp.name.replace("_ticks.csv", "")
    start = next((e.d for e in events if e.event == "session_start"), {})
    settings = next((e.d for e in events if e.event == "settings"), {})

    blocks: list[Block] = []
    cur: Block | None = None
    seg: Segment | None = None
    for e in events:
        if e.event == "block_start":
            cur = Block(int(fnum(e.d.get("block", len(blocks) + 1))), e.d.get("condition", "?"),
                        e.d.get("topic", "?"), int(fnum(e.d.get("n_segments", 0)) or 0), e.t)
            blocks.append(cur)
            seg = None
        elif cur is None:
            continue
        elif e.event == "segment_start":
            seg = Segment(cur.no, int(fnum(e.d.get("segment", len(cur.segments) + 1))),
                          e.d.get("strategy", "?"), e.t)
            cur.segments.append(seg)
        elif e.event == "segment_end" and seg is not None:
            seg.t1 = e.t
        elif e.event == "adaptation_triggered":
            cur.adaptations.append(e)
        elif e.event == "boredom_rating":
            s = _find_segment(cur, e.d.get("segment"))
            if s is not None:
                s.rating, s.rating_rt = fnum(e.d.get("value")), fnum(e.d.get("rt_s"))
        elif e.event == "observer_label":
            s = _find_segment(cur, e.d.get("segment"))
            if s is not None:
                s.observer = fnum(e.d.get("value"))
        elif e.event in ("block_end", "aborted"):
            cur.t1 = e.t
            if seg is not None and math.isinf(seg.t1):
                seg.t1 = e.t
            cur = None
    return Session(pid, ticks, events, blocks, settings, start)


def _find_segment(block: Block, seg_no) -> Segment | None:
    n = int(fnum(seg_no)) if seg_no is not None and not math.isnan(fnum(seg_no)) else None
    for s in reversed(block.segments):
        if n is None or s.index == n:
            return s
    return None


def find_logs(args: list[str], root: Path) -> list[Path]:
    """Arguments may be IDs, data/<ID> bases or glob patterns like data/*_ticks.csv."""
    out: list[Path] = []
    for a in args:
        if any(ch in a for ch in "*?["):
            base = Path(a)
            parent = base.parent if base.parent.parts else root / "data"
            for p in sorted(parent.glob(base.name)):
                if p.name.endswith("_ticks.csv"):
                    out.append(p)
        else:
            out.append(resolve(a, root)[0])
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq
