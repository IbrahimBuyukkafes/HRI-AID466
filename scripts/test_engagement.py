"""Step 9 test: 30 s calibration, then the live engagement score once per second.

Phase 1: sit normally and look at the screen until the bar is full.
Phase 2: the score (smoothed over 8 s) and the sub-scores are shown and printed.
Press q to quit. Run from the project root:
    conda activate hri  ->  python scripts/test_engagement.py
What to check is listed in x.txt.
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Import camera first: it sets an OpenCV env var that must be in place before cv2 loads.
from src.perception.camera import Camera  # noqa: E402

import cv2  # noqa: E402
import yaml  # noqa: E402

from src.perception.calibration import Calibrator  # noqa: E402
from src.perception.engagement import EngagementScorer  # noqa: E402
from src.perception.features import FeatureExtractor  # noqa: E402
from src.perception.landmarks import FaceLandmarks  # noqa: E402
from src.perception.window import FrameThrottle, SecondWindow  # noqa: E402

GREEN, RED, WHITE, BLACK = (0, 200, 0), (0, 0, 255), (255, 255, 255), (0, 0, 0)


def f2(v: float) -> str:
    return " nan" if math.isnan(v) else f"{v:.2f}"


def put(img, text, x, y, color=WHITE, scale=0.65):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, 4)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    threshold = cfg["policy"]["threshold"]
    fx = FeatureExtractor.from_config(cfg)
    win = SecondWindow.from_config(cfg)
    throttle = FrameThrottle(cfg["perception"]["process_fps"])
    cal = Calibrator.from_config(cfg, extractor=fx, window=win)
    scorer: EngagementScorer | None = None

    with Camera.from_config(cfg) as cam, FaceLandmarks() as fl:
        last_id = 0
        while True:
            frame, frame_id, frame_time = cam.get_latest_frame()
            if frame is not None and frame_id != last_id:
                last_id = frame_id
                if throttle.ready(frame_time):
                    f = fx.compute(fl.detect(frame, int(frame_time * 1000)))
                    for s in win.add(f):
                        if scorer is None:
                            if cal.add(s) is not None:
                                print(f"Kalibrasyon bitti: {cal.baseline.n_valid}/{cal.baseline.n_seconds} "
                                      f"gecerli saniye -> {'OK' if cal.ok else 'YETERSIZ'}")
                                print(cal.baseline.reference_text())
                                scorer = EngagementScorer.from_config(cfg, cal.baseline)
                                print(" score instant  gaze  eyes  head  yawn fidget   au  face")
                        else:
                            st = scorer.update(s)
                            sub = st["sub"]
                            print(f"  {f2(st['score'])}    {f2(st['instant'])}  " + "  ".join(
                                f2(sub[k]) for k in ("gaze", "eyes", "head", "yawn", "fidget", "au"))
                                + f"  {f2(st['face_ratio'])}")

                view = frame.copy()
                h, w = view.shape[:2]
                if scorer is None:
                    cv2.rectangle(view, (20, h - 40), (20 + int((w - 40) * cal.progress()), h - 20), GREEN, -1)
                    cv2.rectangle(view, (20, h - 40), (w - 20, h - 20), WHITE, 2)
                    put(view, "Kalibrasyon: normal otur ve ekrana bak", 20, 40, GREEN, 0.9)
                else:
                    st = scorer.get_state()
                    if st is not None:
                        score = st["score"]
                        low = not math.isnan(score) and score < threshold
                        # score bar with the disengagement threshold marked
                        bx, by, bw = 20, h - 45, w - 40
                        cv2.rectangle(view, (bx, by), (bx + bw, by + 25), WHITE, 2)
                        if not math.isnan(score):
                            cv2.rectangle(view, (bx, by), (bx + int(bw * score), by + 25), RED if low else GREEN, -1)
                        tx = bx + int(bw * threshold)
                        cv2.line(view, (tx, by - 8), (tx, by + 33), WHITE, 2)
                        put(view, f"SKOR {f2(score)}" + ("  (ESIGIN ALTINDA)" if low else ""), 20, 40,
                            RED if low else GREEN, 0.9)
                        y = 75
                        for k, v in st["sub"].items():
                            put(view, f"{k:7s} {f2(v)}", 20, y)
                            y += 26
                put(view, "q = cikis", w - 140, 30)
                cv2.imshow("engagement test", view)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
