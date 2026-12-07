"""Step 7 test: print one summary row per second (frames processed at perception.process_fps).

The camera image is shown with the last row on it. Press q to quit.
Run from the project root (conda activate hri):  python scripts/test_window.py
What to check is listed in x.txt.
"""

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Import camera first: it sets an OpenCV env var that must be in place before cv2 loads.
from src.perception.camera import Camera  # noqa: E402

import cv2  # noqa: E402
import yaml  # noqa: E402

from src.perception.features import FeatureExtractor  # noqa: E402
from src.perception.landmarks import FaceLandmarks  # noqa: E402
from src.perception.window import FrameThrottle, SecondWindow  # noqa: E402


def fmt(v: float, nd: int = 2) -> str:
    return "  nan" if isinstance(v, float) and math.isnan(v) else f"{v:.{nd}f}"


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    fx = FeatureExtractor.from_config(cfg)
    win = SecondWindow.from_config(cfg)
    throttle = FrameThrottle(cfg["perception"]["process_fps"])

    print(" sec frames face  valid gaze perclos yawn yawn_s head_dev fidget  blinkL blinkR jaw")
    lines: list[str] = []
    t0 = None

    with Camera.from_config(cfg) as cam, FaceLandmarks() as fl:
        last_id = 0
        while True:
            frame, frame_id, frame_time = cam.get_latest_frame()
            if frame is not None and frame_id != last_id:
                last_id = frame_id
                if throttle.ready(frame_time):
                    f = fx.compute(fl.detect(frame, int(frame_time * 1000)))
                    for s in win.add(f):
                        t0 = s.t_start_ms if t0 is None else t0
                        line = (f"{(s.t_start_ms - t0) / 1000:4.0f} {s.n_frames:6d} {fmt(s.face_ratio)}  "
                                f"{'yes' if s.valid else ' NO'}  {fmt(s.gaze_on_screen)} {fmt(s.perclos):>7s} "
                                f"{fmt(s.yawn, 0):>4s} {fmt(s.yawn_sec, 1):>6s} {fmt(s.head_dev, 1):>8s} "
                                f"{fmt(s.fidget, 4):>6s}  {fmt(s.au['eyeBlinkLeft']):>6s} "
                                f"{fmt(s.au['eyeBlinkRight']):>6s} {fmt(s.au['jawOpen'])}")
                        print(line)
                        lines = (lines + [line])[-5:]

                view = frame.copy()
                for i, line in enumerate(lines):
                    y = 30 + 26 * i
                    cv2.putText(view, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
                    cv2.putText(view, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
                cv2.imshow("window test (q = quit)", view)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
