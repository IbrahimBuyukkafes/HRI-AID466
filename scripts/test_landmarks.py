"""Step 5 test: draw the 478 face landmarks on the live camera image. Press q to quit.

Face points are green, iris points red. They should sit on the face, eyes and irises.
Run from the project root (conda activate hri):  python scripts/test_landmarks.py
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

from src.perception.landmarks import LEFT_IRIS, RIGHT_IRIS, FaceLandmarks  # noqa: E402

IRIS = set(LEFT_IRIS + RIGHT_IRIS)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))

    with Camera.from_config(cfg) as cam, FaceLandmarks() as fl:
        last_id = 0
        n, t0, fps, proc_ms = 0, time.monotonic(), 0.0, 0.0
        while True:
            frame, frame_id, frame_time = cam.get_latest_frame()
            if frame is not None and frame_id != last_id:
                last_id = frame_id
                t = time.perf_counter()
                res = fl.detect(frame, int(frame_time * 1000))
                proc_ms = (time.perf_counter() - t) * 1000
                n += 1

                view = frame.copy()
                if res.face_found:
                    for i, (x, y) in enumerate(res.landmarks_px().astype(int)):
                        if i in IRIS:
                            cv2.circle(view, (x, y), 2, (0, 0, 255), -1)
                        else:
                            cv2.circle(view, (x, y), 1, (0, 255, 0), -1)
                    top = sorted(res.blendshapes.items(), key=lambda kv: -kv[1])[:3]
                    info = "  ".join(f"{k}={v:.2f}" for k, v in top)
                    cv2.putText(view, info, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                else:
                    cv2.putText(view, "YUZ YOK", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

                cv2.putText(view, f"{fps:.1f} fps  {proc_ms:.0f} ms/frame  (q = quit)",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("landmarks test", view)

            now = time.monotonic()
            if now - t0 >= 1.0:
                fps, n, t0 = n / (now - t0), 0, now

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
