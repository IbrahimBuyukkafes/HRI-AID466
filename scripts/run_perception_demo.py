"""Perception demo (step 10): camera -> 30 s calibration -> live engagement score.

Shows on the camera image: the smoothed score, a score bar with the disengagement
threshold (policy.disengaged_threshold, 0.4), the last 60 s of the score as a graph
with the threshold line, sub-scores, and timing (seconds since the last score
update, processing time per frame). Nothing is recorded: no video, image or data
is written anywhere. On exit the script checks that no new files appeared in data/.

Keys:  q = quit   c = recalibrate

Run from the project root:
    .venv\\Scripts\\python scripts\\run_perception_demo.py
"""

import math
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Import camera first: it sets an OpenCV env var that must be in place before cv2 loads.
from src.perception.camera import Camera  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.perception.calibration import Calibrator  # noqa: E402
from src.perception.engagement import EngagementScorer  # noqa: E402
from src.perception.features import FeatureExtractor  # noqa: E402
from src.perception.landmarks import FaceLandmarks  # noqa: E402
from src.perception.window import FrameThrottle, SecondWindow  # noqa: E402

GREEN, RED, WHITE, BLACK, GRAY, YELLOW = (0, 200, 0), (0, 0, 255), (255, 255, 255), (0, 0, 0), (90, 90, 90), (0, 220, 255)
GRAPH_SEC = 60
WINDOW = "Perception demo  (q = cikis, c = yeniden kalibrasyon)"


def f2(v: float) -> str:
    return "nan" if v is None or math.isnan(v) else f"{v:.2f}"


def put(img, text, x, y, color=WHITE, scale=0.65, thick=2):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick + 3)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def list_files(folder: Path) -> set[Path]:
    return {p for p in folder.rglob("*") if p.is_file()} if folder.exists() else set()


def draw_graph(img, history, threshold, x, y, w, h):
    """Score history (one value per second, NaN = gap) with the threshold line."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), BLACK, -1)
    cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)
    cv2.rectangle(img, (x, y), (x + w, y + h), GRAY, 1)
    ty = y + int(h * (1 - threshold))
    cv2.line(img, (x, ty), (x + w, ty), YELLOW, 1)
    put(img, f"{threshold:.1f}", x + w + 5, ty + 5, YELLOW, 0.45, 1)
    put(img, "1.0", x + w + 5, y + 10, GRAY, 0.45, 1)
    put(img, "0.0", x + w + 5, y + h, GRAY, 0.45, 1)
    put(img, f"son {GRAPH_SEC} sn", x + 5, y + 18, GRAY, 0.45, 1)

    pts = []
    for i, v in enumerate(history):
        px = x + int(w * i / max(GRAPH_SEC - 1, 1))
        if v is None or math.isnan(v):
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts, np.int32)], False, GREEN, 2)
            pts = []
            continue
        pts.append((px, y + int(h * (1 - max(0.0, min(1.0, v))))))
    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts, np.int32)], False, GREEN, 2)
    elif len(pts) == 1:
        cv2.circle(img, pts[0], 2, GREEN, -1)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    threshold = cfg["policy"]["disengaged_threshold"]
    data_dir = ROOT / "data"
    files_before = list_files(data_dir)

    fx = FeatureExtractor.from_config(cfg)
    win = SecondWindow.from_config(cfg)
    throttle = FrameThrottle(cfg["perception"]["process_fps"])
    cal = Calibrator.from_config(cfg, extractor=fx)
    scorer: EngagementScorer | None = None
    history: deque = deque(maxlen=GRAPH_SEC)
    last_update = None
    proc_ms = 0.0

    print("Kalibrasyon basladi: 30 sn normal otur ve ekrana bak.")
    with Camera.from_config(cfg) as cam, FaceLandmarks() as fl:
        last_id = 0
        while True:
            frame, frame_id, frame_time = cam.get_latest_frame()
            if frame is not None and frame_id != last_id:
                last_id = frame_id
                if throttle.ready(frame_time):
                    t = time.perf_counter()
                    f = fx.compute(fl.detect(frame, int(frame_time * 1000)))
                    proc_ms = (time.perf_counter() - t) * 1000
                    for s in win.add(f):
                        if scorer is None:
                            if cal.add(s) is not None:
                                b = cal.baseline
                                print(f"Kalibrasyon bitti: {b.n_valid}/{b.n_seconds} gecerli saniye -> "
                                      f"{'OK' if cal.ok else 'YETERSIZ (c ile tekrarla)'}")
                                print(b.reference_text())
                                scorer = EngagementScorer.from_config(cfg, b)
                        else:
                            st = scorer.update(s)
                            history.append(st["score"])
                            last_update = time.monotonic()

                view = frame.copy()
                h, w = view.shape[:2]

                if scorer is None:
                    cv2.rectangle(view, (20, h - 40), (20 + int((w - 40) * cal.progress()), h - 20), GREEN, -1)
                    cv2.rectangle(view, (20, h - 40), (w - 20, h - 20), WHITE, 2)
                    remaining = max(0, round((1 - cal.progress()) * cfg["perception"]["calibration_sec"]))
                    put(view, f"Kalibrasyon: normal otur ve ekrana bak ({remaining} sn)", 20, 40, GREEN, 0.9)
                else:
                    st = scorer.get_state()
                    score = st["score"] if st else math.nan
                    low = not math.isnan(score) and score < threshold
                    color = RED if low else GREEN

                    # big score + bar with threshold marker
                    put(view, f"SKOR {f2(score)}", 20, 50, color, 1.4, 3)
                    if low:
                        put(view, "ESIGIN ALTINDA", 20, 85, RED, 0.8)
                    if not cal.ok:
                        put(view, "kalibrasyon yetersiz - c ile tekrarla", 20, 115, RED, 0.6)
                    bx, by, bw = 20, h - 45, w - 40
                    cv2.rectangle(view, (bx, by), (bx + bw, by + 25), WHITE, 2)
                    if not math.isnan(score):
                        cv2.rectangle(view, (bx, by), (bx + int(bw * score), by + 25), color, -1)
                    tx = bx + int(bw * threshold)
                    cv2.line(view, (tx, by - 10), (tx, by + 35), YELLOW, 3)
                    put(view, f"esik {threshold:.1f}", tx - 30, by - 14, YELLOW, 0.5, 1)

                    # graph of the last 60 s
                    draw_graph(view, list(history), threshold, w - 380, 20, 320, 140)

                    # sub-scores
                    if st:
                        y = 150
                        for k, v in st["sub"].items():
                            put(view, f"{k:7s} {f2(v)}", 20, y, WHITE, 0.55, 1)
                            y += 22

                    # timing
                    age = time.monotonic() - last_update if last_update else math.nan
                    put(view, f"son guncelleme {age:.1f} sn once  |  {proc_ms:.0f} ms/kare",
                        w - 380, 185, WHITE if age < 1.5 else RED, 0.5, 1)

                cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                print("Yeniden kalibrasyon: 30 sn normal otur ve ekrana bak.")
                cal.reset()
                scorer = None
                history.clear()
                last_update = None

    cv2.destroyAllWindows()

    new_files = list_files(data_dir) - files_before
    if new_files:
        print("UYARI: data/ altinda yeni dosya olustu:", *sorted(map(str, new_files)), sep="\n  ")
    else:
        print("Kontrol: data/ altinda yeni dosya yok (hicbir sey kaydedilmedi).")


if __name__ == "__main__":
    main()
