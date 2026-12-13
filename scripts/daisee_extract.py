r"""DAiSEE videos -> per-second signals with OUR perception pipeline (for daisee_train.py).

    python scripts/daisee_extract.py D:\datasets\DAiSEE --limit 200          # quick try
    python scripts/daisee_extract.py D:\datasets\DAiSEE --workers 4          # everything (hours)

DAiSEE (Gupta et al. 2016; 9068 ten-second clips of 112 students watching e-learning
videos, labels Boredom / Engagement / Confusion / Frustration 0-3 per clip). It has to be
requested from the authors (https://people.iith.ac.in/vineethnb/resources/daisee/); the
videos are not in this repository and must not be committed.

Expected layout (as distributed):
    <root>/DataSet/{Train,Validation,Test}/<subject>/<clip>/<clip>.avi   (or .mp4)
    <root>/Labels/AllLabels.csv          ClipID,Boredom,Engagement,Confusion,Frustration
Every clip goes through exactly the code the study uses: MediaPipe Face Landmarker ->
FeatureExtractor -> SecondWindow (processed at perception.process_fps, default 15), and
one row per second is written with the raw signals the session logs carry
(src/datalog/session_logger.py RAW_SIGNALS) plus split, subject, clip, second, valid,
face_ratio. No calibration happens here (there is no "look at the screen" phase in
DAiSEE): daisee_train.py normalises every subject against their own clips instead.

Resumable: clips already in --out are skipped. Only numbers are stored, no images.
Needs models/face_landmarker.task (README).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.datalog.session_logger import RAW_SIGNALS  # noqa: E402

COLS = ["split", "subject", "clip", "second", "valid", "face_ratio", "n_frames"] + RAW_SIGNALS
VIDEO_EXT = (".avi", ".mp4", ".mov", ".mkv")

_W = {}   # per-worker landmarker / config


def find_clips(root: Path, splits: list[str]) -> list[tuple[str, str, str, Path]]:
    out = []
    for split in splits:
        d = root / "DataSet" / split
        if not d.is_dir():
            print(f"UYARI: {d} yok")
            continue
        for subj in sorted(p for p in d.iterdir() if p.is_dir()):
            for clip_dir in sorted(p for p in subj.iterdir() if p.is_dir()):
                vids = [f for f in clip_dir.iterdir() if f.suffix.lower() in VIDEO_EXT]
                if vids:
                    out.append((split, subj.name, vids[0].stem, vids[0]))
    return out


def _init(cfg: dict) -> None:
    from src.perception.landmarks import FaceLandmarks
    _W["cfg"] = cfg
    _W["fl"] = FaceLandmarks()
    _W["ts"] = 0


def process(item) -> list[dict]:
    """One clip -> per-second rows (uses the worker's landmarker)."""
    import cv2
    from src.perception.features import FeatureExtractor
    from src.perception.window import SecondWindow
    split, subj, clip, path = item
    cfg = _W["cfg"]
    fx = FeatureExtractor.from_config(cfg)
    win = SecondWindow.from_config(cfg)
    fps_target = float(cfg["perception"].get("process_fps", 15))
    cap = cv2.VideoCapture(str(path))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (0 < vfps < 240):
        vfps = 30.0
    step = max(1, int(round(vfps / fps_target)))
    rows, i = [], 0
    base = _W["ts"]
    seconds = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            t_ms = int(1000.0 * i / vfps)
            res = _W["fl"].detect(frame, base + t_ms)
            f = fx.compute(res)
            f.timestamp_ms = t_ms                      # clip-relative time for the window
            seconds.extend(win.add(f))
        i += 1
    cap.release()
    last = win.flush()
    if last is not None and last.n_frames >= 0.5 * fps_target:
        seconds.append(last)
    _W["ts"] = base + int(1000.0 * i / vfps) + 1000
    for k, s in enumerate(seconds):
        r = s.to_row()
        row = {"split": split, "subject": subj, "clip": clip, "second": k,
               "valid": int(bool(r.get("valid"))), "face_ratio": r.get("face_ratio", math.nan),
               "n_frames": r.get("n_frames", math.nan)}
        row.update({c: r.get(c, math.nan) for c in RAW_SIGNALS})
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="DAiSEE folder (contains DataSet/ and Labels/)")
    ap.add_argument("--splits", nargs="*", default=["Train", "Validation", "Test"])
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--out", default=str(ROOT / "analysis_out" / "daisee" / "daisee_seconds.csv"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (per run)")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (each loads the model)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = Path(args.root)
    clips = find_clips(root, args.splits)
    if not clips:
        print(f"Klip bulunamadi: {root / 'DataSet'}/<split>/<kisi>/<klip>/<klip>.avi bekleniyor")
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out, newline="", encoding="utf-8") as f:
            done = {r["clip"] for r in csv.DictReader(f)}
    todo = [c for c in clips if c[2] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(clips)} klip, {len(done)} zaten var, simdi {len(todo)} islenecek -> {out}")
    if not todo:
        return 0
    new_file = not out.exists()
    t0 = time.time()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new_file:
            w.writeheader()
        if args.workers > 1:
            from multiprocessing import Pool
            with Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
                it = pool.imap_unordered(process, todo, chunksize=4)
                for n, rows in enumerate(it, 1):
                    w.writerows(rows)
                    _progress(n, len(todo), t0, f)
        else:
            _init(cfg)
            for n, item in enumerate(todo, 1):
                w.writerows(process(item))
                _progress(n, len(todo), t0, f)
    print(f"\nBitti: {out}")
    return 0


def _progress(n: int, total: int, t0: float, f) -> None:
    if n % 10 == 0 or n == total:
        f.flush()
        el = time.time() - t0
        eta = el / n * (total - n)
        print(f"\r  {n}/{total} klip, {el / 60:.1f} dk, kalan ~{eta / 60:.0f} dk", end="", flush=True)


if __name__ == "__main__":
    sys.exit(main())
