"""Step 4 test: show the latest camera frame. Press q to quit.

Run from the project root:  python scripts/test_camera.py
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


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))

    with Camera.from_config(cfg) as cam:
        print("Requested:", cfg["camera"])
        print("Actual:   ", cam.actual_settings())

        last_id = 0
        n_new, t0, shown_fps = 0, time.monotonic(), 0.0
        while True:
            frame, frame_id, _ = cam.get_latest_frame()
            if frame is not None and frame_id != last_id:
                last_id = frame_id
                n_new += 1
                view = frame.copy()
                cv2.putText(view, f"{view.shape[1]}x{view.shape[0]}  {shown_fps:.1f} fps  (q = quit)",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("camera test", view)

            now = time.monotonic()
            if now - t0 >= 1.0:
                shown_fps = n_new / (now - t0)
                n_new, t0 = 0, now

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
