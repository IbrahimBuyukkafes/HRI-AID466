"""Per-frame signals computed from face landmarks (proposal Sec. 5.2).

Each signal is a separate function that takes landmarks and returns numbers.
All geometric functions take PIXEL coordinates, shape (478, 2): normalized
x and y are scaled differently on a 16:9 frame, which would distort ratios.

"Right"/"left" eye means the person's own right/left (MediaPipe convention):
on a non-mirrored webcam image the person's right eye is on the image left.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .landmarks import FaceResult

# --- landmark indices -------------------------------------------------------
# EAR order: p1, p2, p3, p4, p5, p6 (p1/p4 = corners, p2-p6 and p3-p5 = vertical pairs)
RIGHT_EYE_EAR = [33, 160, 158, 133, 153, 144]
LEFT_EYE_EAR = [362, 385, 387, 263, 373, 380]

MOUTH_TOP, MOUTH_BOTTOM = 13, 14
MOUTH_LEFT, MOUTH_RIGHT = 78, 308

RIGHT_IRIS_CENTER, RIGHT_EYE_CORNERS = 468, (33, 133)
LEFT_IRIS_CENTER, LEFT_EYE_CORNERS = 473, (362, 263)

INTEROCULAR = (33, 263)  # outer eye corners, used to normalize fidgeting

AU_BLENDSHAPES = [
    "eyeBlinkLeft", "eyeBlinkRight",
    "jawOpen",
    "browDownLeft", "browDownRight",
    "browInnerUp",
]


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


# --- individual signals ------------------------------------------------------
def eye_aspect_ratio(px: np.ndarray, idx: list[int]) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|) for one eye."""
    p1, p2, p3, p4, p5, p6 = (px[i] for i in idx)
    width = _dist(p1, p4)
    if width < 1e-6:
        return 0.0
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * width)


def ear(px: np.ndarray) -> float:
    """Mean EAR of both eyes. ~0.3 open, drops below ~0.15 when closed."""
    return (eye_aspect_ratio(px, RIGHT_EYE_EAR) + eye_aspect_ratio(px, LEFT_EYE_EAR)) / 2.0


def mar(px: np.ndarray) -> float:
    """Mouth aspect ratio: vertical opening / mouth width. Rises when yawning."""
    width = _dist(px[MOUTH_LEFT], px[MOUTH_RIGHT])
    if width < 1e-6:
        return 0.0
    return _dist(px[MOUTH_TOP], px[MOUTH_BOTTOM]) / width


def head_pose(matrix: np.ndarray) -> tuple[float, float, float]:
    """(pitch, yaw, roll) in degrees from the 4x4 facial transformation matrix.

    Signs depend on the setup; check them by turning the head (see x.txt).
    """
    R = np.asarray(matrix, dtype=np.float64)[:3, :3]
    angles = cv2.RQDecomp3x3(R)[0]
    return float(angles[0]), float(angles[1]), float(angles[2])


def gaze_ratio(px: np.ndarray, iris: int, corners: tuple[int, int]) -> float:
    """(iris_x - corner1_x) / (corner2_x - corner1_x); ~0.5 = eye looking straight."""
    c1, c2 = px[corners[0]], px[corners[1]]
    span = c2[0] - c1[0]
    if abs(span) < 1e-6:
        return 0.5
    return float((px[iris][0] - c1[0]) / span)


def gaze_ratios(px: np.ndarray) -> tuple[float, float]:
    """(right_eye_ratio, left_eye_ratio)."""
    return (
        gaze_ratio(px, RIGHT_IRIS_CENTER, RIGHT_EYE_CORNERS),
        gaze_ratio(px, LEFT_IRIS_CENTER, LEFT_EYE_CORNERS),
    )


def fidget(prev_px: np.ndarray, px: np.ndarray) -> float:
    """Mean landmark displacement since the previous frame / interocular distance.

    Dividing by the eye distance makes it independent of how close the person sits.
    """
    iod = _dist(px[INTEROCULAR[0]], px[INTEROCULAR[1]])
    if iod < 1e-6:
        return 0.0
    return float(np.linalg.norm(px - prev_px, axis=1).mean() / iod)


def action_units(blendshapes: dict[str, float] | None) -> dict[str, float]:
    """A few blendshape scores (0-1) used as facial action units."""
    if not blendshapes:
        return {}
    return {name: blendshapes.get(name, 0.0) for name in AU_BLENDSHAPES}


def looking_at_screen(
    yaw: float, pitch: float, gaze_ratio: float,
    yaw_max: float = 20.0, pitch_max: float = 15.0, ratio_tol: float = 0.15,
    yaw0: float = 0.0, pitch0: float = 0.0, ratio0: float = 0.5,
) -> bool:
    """Looking at the screen, relative to the person's own straight-ahead reference:
    |yaw - yaw0| < yaw_max, |pitch - pitch0| < pitch_max, |ratio - ratio0| <= ratio_tol.

    The reference (yaw0, pitch0, ratio0) comes from calibration; the camera is not
    centred on the screen, so looking straight at it is not yaw = pitch = 0 / ratio = 0.5.
    """
    return (abs(yaw - yaw0) < yaw_max and abs(pitch - pitch0) < pitch_max
            and abs(gaze_ratio - ratio0) <= ratio_tol)


# --- all signals for one frame -----------------------------------------------
@dataclass
class FrameFeatures:
    timestamp_ms: int
    face_found: bool
    ear: float | None = None
    mar: float | None = None
    pitch: float | None = None        # raw degrees
    yaw: float | None = None          # raw degrees
    roll: float | None = None
    head_dev: float | None = None     # sqrt((yaw-yaw0)^2 + (pitch-pitch0)^2), degrees
    gaze_right: float | None = None
    gaze_left: float | None = None
    gaze_ratio: float | None = None   # mean of both eyes
    looking: bool | None = None
    fidget: float | None = None       # None on the first frame after the face (re)appears
    au: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PoseReference:
    """The person's own straight-at-the-screen head pose and iris ratio."""
    yaw: float = 0.0
    pitch: float = 0.0
    gaze_ratio: float = 0.5


class FeatureExtractor:
    """Computes FrameFeatures from FaceResult; remembers the previous frame for fidgeting.

    Until set_reference() is called (by calibration), the reference is yaw = pitch = 0
    and iris ratio = 0.5.
    """

    def __init__(self, thresholds: dict | None = None):
        t = thresholds or {}
        self.yaw_max = t.get("yaw_max_deg", 20.0)
        self.pitch_max = t.get("pitch_max_deg", 15.0)
        self.ratio_tol = t.get("gaze_ratio_tol", 0.15)
        self.reference = PoseReference()
        self._prev_px: np.ndarray | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> "FeatureExtractor":
        return cls(cfg.get("thresholds"))

    def set_reference(self, ref: PoseReference) -> None:
        self.reference = ref

    def clear_reference(self) -> None:
        self.reference = PoseReference()

    def reset(self) -> None:
        self._prev_px = None

    def compute(self, res: FaceResult) -> FrameFeatures:
        if not res.face_found:
            self._prev_px = None
            return FrameFeatures(timestamp_ms=res.timestamp_ms, face_found=False)

        px = res.landmarks_px()
        ref = self.reference
        pitch, yaw, roll = head_pose(res.matrix) if res.matrix is not None else (None, None, None)
        g_r, g_l = gaze_ratios(px)
        g = (g_r + g_l) / 2.0
        if yaw is not None:
            head_dev = math.hypot(yaw - ref.yaw, pitch - ref.pitch)
            looking = looking_at_screen(yaw, pitch, g, self.yaw_max, self.pitch_max, self.ratio_tol,
                                        ref.yaw, ref.pitch, ref.gaze_ratio)
        else:
            head_dev = looking = None
        fid = fidget(self._prev_px, px) if self._prev_px is not None else None
        self._prev_px = px

        return FrameFeatures(
            timestamp_ms=res.timestamp_ms,
            face_found=True,
            ear=ear(px),
            mar=mar(px),
            pitch=pitch, yaw=yaw, roll=roll,
            head_dev=head_dev,
            gaze_right=g_r, gaze_left=g_l, gaze_ratio=g,
            looking=looking,
            fidget=fid,
            au=action_units(res.blendshapes),
        )
