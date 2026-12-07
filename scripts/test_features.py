"""Step 6 test: show the per-frame signals live on the camera image. Press q to quit.

Run from the project root (conda activate hri):  python scripts/test_features.py
What to check is listed in x.txt.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Import camera first: it sets an OpenCV env var that must be in place before cv2 loads.
from src.perception.camera import Camera  # noqa: E402

import cv2  # noqa: E402
import yaml  # noqa: E402

from src.perception.features import (  # noqa: E402
    LEFT_EYE_CORNERS, LEFT_IRIS_CENTER, RIGHT_EYE_CORNERS, RIGHT_IRIS_CENTER, FeatureExtractor,
)
from src.perception.landmarks import FaceLandmarks  # noqa: E402

GREEN, RED, YELLOW, WHITE = (0, 255, 0), (0, 0, 255), (0, 255, 255), (255, 255, 255)


def put(img, text, y, color=WHITE):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    th = cfg["thresholds"]
    fx = FeatureExtractor.from_config(cfg)

    with Camera.from_config(cfg) as cam, FaceLandmarks() as fl:
        last_id = 0
        while True:
            frame, frame_id, frame_time = cam.get_latest_frame()
            if frame is not None and frame_id != last_id:
                last_id = frame_id
                res = fl.detect(frame, int(frame_time * 1000))
                f = fx.compute(res)
                view = frame.copy()

                if not f.face_found:
                    put(view, "YUZ YOK", 30, RED)
                else:
                    # mark iris centres and the eye corners used for the gaze ratio
                    px = res.landmarks_px().astype(int)
                    for i in (RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER):
                        cv2.circle(view, tuple(px[i]), 3, RED, -1)
                    for i in (*RIGHT_EYE_CORNERS, *LEFT_EYE_CORNERS):
                        cv2.circle(view, tuple(px[i]), 3, YELLOW, -1)

                    closed = f.ear < th["ear_closed"]
                    yawn = f.mar > th["mar_yawn"]
                    put(view, f"EAR  {f.ear:.3f}  {'KAPALI' if closed else 'acik'}", 30, RED if closed else GREEN)
                    put(view, f"MAR  {f.mar:.3f}  {'ESNEME?' if yawn else ''}", 58, RED if yawn else GREEN)
                    put(view, f"pitch {f.pitch:+6.1f}  yaw {f.yaw:+6.1f}  roll {f.roll:+6.1f}", 86)
                    put(view, f"gaze  sag {f.gaze_right:.2f}  sol {f.gaze_left:.2f}", 114)
                    put(view, f"ekrana bakiyor: {f.looking}", 142, GREEN if f.looking else RED)
                    put(view, f"fidget {f.fidget:.4f}" if f.fidget is not None else "fidget -", 170)
                    y = 205
                    for name, v in f.au.items():
                        put(view, f"{name:14s} {v:.2f}", y, YELLOW)
                        y += 24

                put(view, "q = cikis", view.shape[0] - 15)
                cv2.imshow("features test", view)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
