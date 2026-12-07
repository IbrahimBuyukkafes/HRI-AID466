"""Step 8 test: calibrate for perception.calibration_sec (30 s), then print mu and sigma.

Sit normally and look at the screen until the progress bar is full. Press q to quit early.
Run from the project root (conda activate hri):  python scripts/test_calibration.py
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

from src.perception.calibration import FEATURES, Calibrator  # noqa: E402
from src.perception.features import FeatureExtractor  # noqa: E402
from src.perception.landmarks import FaceLandmarks  # noqa: E402
from src.perception.window import FrameThrottle, SecondWindow  # noqa: E402


def print_baseline(cal: Calibrator) -> None:
    b = cal.baseline
    print(f"\nKalibrasyon bitti: {b.n_valid}/{b.n_seconds} saniye gecerli  ->  "
          f"{'OK' if cal.ok else 'YETERSIZ, tekrar kalibre et'}")
    print(b.reference_text())
    print(f"{'feature':22s} {'mu':>10s} {'sigma':>10s}")
    for k in FEATURES:
        mu, sd = b.mu[k], b.sigma[k]
        print(f"{k:22s} {'nan' if math.isnan(mu) else f'{mu:10.4f}':>10s} "
              f"{'nan' if math.isnan(sd) else f'{sd:10.4f}':>10s}")


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    fx = FeatureExtractor.from_config(cfg)
    win = SecondWindow.from_config(cfg)
    throttle = FrameThrottle(cfg["perception"]["process_fps"])
    cal = Calibrator.from_config(cfg, extractor=fx, window=win)

    with Camera.from_config(cfg) as cam, FaceLandmarks() as fl:
        last_id = 0
        while True:
            frame, frame_id, frame_time = cam.get_latest_frame()
            if frame is not None and frame_id != last_id:
                last_id = frame_id
                if throttle.ready(frame_time):
                    f = fx.compute(fl.detect(frame, int(frame_time * 1000)))
                    for s in win.add(f):
                        if cal.add(s) is not None:
                            print_baseline(cal)

                view = frame.copy()
                h, w = view.shape[:2]
                if not cal.done:
                    cv2.rectangle(view, (20, h - 40), (20 + int((w - 40) * cal.progress()), h - 20), (0, 255, 0), -1)
                    cv2.rectangle(view, (20, h - 40), (w - 20, h - 20), (255, 255, 255), 2)
                    msg = "Kalibrasyon: normal otur ve ekrana bak " + (
                        "(1/2 duz bakis)" if cal.phase == "reference" else "(2/2)")
                else:
                    msg = "Kalibrasyon bitti - degerler konsolda (q = cikis)"
                cv2.putText(view, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
                cv2.putText(view, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.imshow("calibration test", view)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
