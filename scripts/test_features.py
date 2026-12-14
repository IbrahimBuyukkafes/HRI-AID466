"""Step 6 test: show the per-frame signals live on the camera image. Keys: q quit,
r = take the current pose as the straight-at-the-screen reference (look at the screen
centre and press r; the session app does this in the first 5 s of the calibration).

Run from the project root (conda activate hri):  python scripts/test_features.py

Shows: EAR (open/closed and how long the current closure lasts), MAR, head pose, the
horizontal iris ratio (projection) and the vertical one, the combined gaze angles
gaze_h / gaze_v (head + eyes, relative to the reference) and "looking at the screen"
by the combined rule (perception.gaze_model: combined) next to the old rule (legacy),
fidget (rigid points, interocular distances per second) and the AU blendshapes.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Import camera first: it sets an OpenCV env var that must be in place before cv2 loads.
from src.perception.camera import Camera  # noqa: E402

import cv2  # noqa: E402
import yaml  # noqa: E402

from src.perception.features import (  # noqa: E402
    LEFT_EYE_CORNERS, LEFT_EYE_LIDS, LEFT_IRIS_CENTER, RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS, RIGHT_IRIS_CENTER,
    RIGID_POINTS, FeatureExtractor, PoseReference, looking_at_screen,
)
from src.perception.landmarks import FaceLandmarks  # noqa: E402

GREEN, RED, YELLOW, WHITE, CYAN = (0, 255, 0), (0, 0, 255), (0, 255, 255), (255, 255, 255), (255, 255, 0)


def put(img, text, y, color=WHITE):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    th = cfg["thresholds"]
    fx = FeatureExtractor.from_config(cfg)
    closed_since = None

    with Camera.from_config(cfg) as cam, FaceLandmarks() as fl:
        last_id = 0
        while True:
            frame, frame_id, frame_time = cam.get_latest_frame()
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if frame is None or frame_id == last_id:
                continue
            last_id = frame_id
            res = fl.detect(frame, int(frame_time * 1000))
            f = fx.compute(res)
            view = frame.copy()

            if not f.face_found:
                put(view, "YUZ YOK", 30, RED)
                closed_since = None
            else:
                if key == ord("r") and f.yaw is not None:
                    fx.set_reference(PoseReference(f.yaw, f.pitch, f.gaze_ratio, f.gaze_vratio))
                px = res.landmarks_px().astype(int)
                for i in (RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER):
                    cv2.circle(view, tuple(px[i]), 3, RED, -1)
                for i in (*RIGHT_EYE_CORNERS, *LEFT_EYE_CORNERS):
                    cv2.circle(view, tuple(px[i]), 3, YELLOW, -1)
                for i in (*RIGHT_EYE_LIDS, *LEFT_EYE_LIDS):
                    cv2.circle(view, tuple(px[i]), 2, CYAN, -1)
                for i in RIGID_POINTS:                          # points used for fidget
                    cv2.circle(view, tuple(px[i]), 2, GREEN, -1)

                closed = f.ear < th["ear_closed"]
                if closed and closed_since is None:
                    closed_since = frame_time
                elif not closed:
                    closed_since = None
                dur = frame_time - closed_since if closed_since is not None else 0.0
                yawn = f.mar > th["mar_yawn"]
                ref = fx.reference
                put(view, f"EAR  {f.ear:.3f}  {'KAPALI %.1f sn' % dur if closed else 'acik'}"
                    + ("  UZUN" if dur >= cfg["perception"].get("perclos_min_closure_s", 0.5) else ""),
                    28, RED if closed else GREEN)
                put(view, f"MAR  {f.mar:.3f}  {'ESNEME?' if yawn else ''}", 54, RED if yawn else GREEN)
                put(view, f"pitch {f.pitch:+6.1f}  yaw {f.yaw:+6.1f}  roll {f.roll:+6.1f}", 80)
                put(view, f"iris yatay {f.gaze_ratio:.2f} (ref {ref.gaze_ratio:.2f})  "
                    f"dikey {f.gaze_vratio:.2f} (ref {ref.gaze_vratio:.2f})", 106)
                put(view, f"gaze_h {f.gaze_h:+6.1f} (sinir {fx.h_max})  gaze_v {f.gaze_v:+6.1f} (sinir {fx.v_max})  "
                    f"k_h {fx.k_h_used:.0f}", 132, YELLOW)
                old = looking_at_screen(f.yaw, f.pitch, f.gaze_ratio, fx.yaw_max, fx.pitch_max, fx.ratio_tol,
                                        ref.yaw, ref.pitch, ref.gaze_ratio)
                both = abs(f.gaze_h) < fx.h_max and abs(f.gaze_v) < fx.v_max
                put(view, f"ekrana bakiyor  birlesik: {both}   eski: {old}   (kullanilan: {fx.gaze_model})",
                    158, GREEN if f.looking else RED)
                put(view, f"fidget {f.fidget:.3f} ({fx.fidget_mode})" if f.fidget is not None else "fidget -", 184)
                y = 214
                for name, v in f.au.items():
                    put(view, f"{name:14s} {v:.2f}", y, YELLOW)
                    y += 22

            put(view, "r = su anki durusu referans al (ekrana bak)   q = cikis", view.shape[0] - 15)
            cv2.imshow("features test", view)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
