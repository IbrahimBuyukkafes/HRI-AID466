"""Face landmarks with MediaPipe Face Landmarker (VIDEO mode).

For each processed frame this returns:
- 478 landmarks (468 face mesh + 10 iris), normalized x/y in 0-1 and relative z,
- 52 blendshape scores (name -> 0-1),
- the 4x4 facial transformation matrix (for head pose).

If no face is detected, `FaceResult.face_found` is False and the other fields are None.
Nothing is stored here; callers derive signals and discard the raw landmarks
(proposal Sec. 6).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"

# Iris landmarks (only present in the 478-point model). Right/left = the person's own
# side; the right iris sits between eye corners 33 and 133, the left between 362 and 263.
RIGHT_IRIS = list(range(468, 473))  # 468 = centre
LEFT_IRIS = list(range(473, 478))   # 473 = centre


@dataclass
class FaceResult:
    face_found: bool
    timestamp_ms: int
    width: int
    height: int
    landmarks: np.ndarray | None = None        # (478, 3) normalized x, y in 0-1; z relative
    blendshapes: dict[str, float] | None = None
    matrix: np.ndarray | None = None           # (4, 4) facial transformation matrix

    def landmarks_px(self) -> np.ndarray | None:
        """(478, 2) pixel coordinates (x * width, y * height)."""
        if self.landmarks is None:
            return None
        return self.landmarks[:, :2] * np.array([self.width, self.height], dtype=np.float32)


class FaceLandmarks:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} not found. Download it as described in README.md (MediaPipe model)."
            )
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(opts)
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceResult:
        """Run the landmarker on one BGR frame.

        VIDEO mode requires strictly increasing timestamps, so a timestamp that is
        not larger than the previous one is bumped by 1 ms.
        """
        ts = int(timestamp_ms)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts
        )

        if not res.face_landmarks:
            return FaceResult(face_found=False, timestamp_ms=ts, width=w, height=h)

        lm = np.array([(p.x, p.y, p.z) for p in res.face_landmarks[0]], dtype=np.float32)
        bs = (
            {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
            if res.face_blendshapes else None
        )
        mat = (
            np.asarray(res.facial_transformation_matrixes[0], dtype=np.float32).reshape(4, 4)
            if res.facial_transformation_matrixes else None
        )
        return FaceResult(True, ts, w, h, landmarks=lm, blendshapes=bs, matrix=mat)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceLandmarks":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
