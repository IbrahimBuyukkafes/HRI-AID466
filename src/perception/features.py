"""Per-frame signals computed from face landmarks (proposal Sec. 5.2).

Each signal is a separate function that takes landmarks and returns numbers.
All geometric functions take PIXEL coordinates, shape (478, 2): normalized
x and y are scaled differently on a 16:9 frame, which would distort ratios.

"Right"/"left" eye means the person's own right/left (MediaPipe convention):
on a non-mirrored webcam image the person's right eye is on the image left.

Gaze ("looking at the screen"), perception.gaze_model:
  combined (default): one horizontal and one vertical gaze angle, head + eyes:
      gaze_h = (yaw - yaw0)     + k_h * (ratio  - ratio0)     [deg]
      gaze_v = (pitch - pitch0) + k_v * (vratio - vratio0)    [deg]
    ratio = horizontal iris position between the eye corners, vratio = vertical iris
    position between the upper and lower eyelid (both by projection), *0 = the person's
    straight-at-the-screen reference from calibration. Looking at the screen:
    |gaze_h| < thresholds.gaze_h_max_deg and |gaze_v| < thresholds.gaze_v_max_deg.
    A head turned 15 deg with the eyes turned back to the screen (normal head-eye
    compensation) now counts as looking (the two terms cancel), and a head at 18 deg
    with the eyes further the same way no longer does. Sign convention: yaw and the
    iris ratio both grow toward the image right, so k_h > 0 (checked on the T01/T10
    logs: turning away gives a positive yaw-ratio correlation, fixating while the
    head moves a negative one); same for pitch and vratio (both grow downward).
  legacy (old): separate limits |yaw - yaw0| < yaw_max, |pitch - pitch0| < pitch_max,
    |ratio - ratio0| <= gaze_ratio_tol; no vertical eye term.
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
RIGHT_EYE_LIDS, LEFT_EYE_LIDS = (159, 145), (386, 374)   # (upper, lower) eyelid middle
GAZE_MODELS = ("combined", "legacy")

INTEROCULAR = (33, 263)  # outer eye corners, used to normalize fidgeting

# Points that move with the head but (almost) not with facial expressions: upper
# forehead, nose bridge, cheekbones, the jaw line near the ears and the temples.
# Mouth, lips, chin, eyelids and brows are left out, so talking (e.g. answering in the
# "question" strategy), blinking or frowning does not count as fidgeting.
RIGID_POINTS = [
    10, 151, 109, 338, 67, 297,        # upper forehead
    168, 6, 197, 195,                  # nose bridge
    116, 345, 123, 352,                # cheekbones
    234, 454, 93, 323, 127, 356, 132, 361,   # jaw line near the ears (not the chin)
    162, 389,                          # temples
]
FIDGET_MAX_DT_S = 0.5    # frames further apart than this: no fidget value (gap)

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


def project_ratio(p: np.ndarray, a: np.ndarray, b: np.ndarray, default: float = 0.5) -> float:
    """Position of p along the segment a -> b: dot(p - a, b - a) / |b - a|^2 (0 at a, 1 at b)."""
    ab = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    n2 = float(ab @ ab)
    if n2 < 1e-12:
        return default
    return float((np.asarray(p, dtype=np.float64) - a) @ ab / n2)


def gaze_ratio(px: np.ndarray, iris: int, corners: tuple[int, int], mode: str = "projection") -> float:
    """Horizontal iris position between the eye corners; ~0.5 = eye looking straight.

    projection (default): projection onto the corner-to-corner vector,
        t = dot(iris - c1, c2 - c1) / |c2 - c1|^2, so a tilted head (roll) does not change it.
    x_only (old): (iris_x - c1_x) / (c2_x - c1_x), image x axis only.
    """
    c1, c2 = px[corners[0]], px[corners[1]]
    if mode == "x_only":
        span = c2[0] - c1[0]
        if abs(span) < 1e-6:
            return 0.5
        return float((px[iris][0] - c1[0]) / span)
    return project_ratio(px[iris], c1, c2)


def gaze_ratios(px: np.ndarray, mode: str = "projection") -> tuple[float, float]:
    """(right_eye_ratio, left_eye_ratio)."""
    return (
        gaze_ratio(px, RIGHT_IRIS_CENTER, RIGHT_EYE_CORNERS, mode),
        gaze_ratio(px, LEFT_IRIS_CENTER, LEFT_EYE_CORNERS, mode),
    )


def vertical_ratio(px: np.ndarray) -> float:
    """Mean vertical iris position of both eyes: projection of the iris centre onto the
    upper -> lower eyelid vector (0 = at the upper lid, 1 = at the lower lid; grows when
    looking down). Roll-invariant like the horizontal ratio."""
    r = project_ratio(px[RIGHT_IRIS_CENTER], px[RIGHT_EYE_LIDS[0]], px[RIGHT_EYE_LIDS[1]])
    l = project_ratio(px[LEFT_IRIS_CENTER], px[LEFT_EYE_LIDS[0]], px[LEFT_EYE_LIDS[1]])
    return (r + l) / 2.0


def combined_gaze(yaw: float, pitch: float, ratio: float, vratio: float, ref: "PoseReference",
                  k_h: float, k_v: float) -> tuple[float, float]:
    """(gaze_h, gaze_v) in degrees relative to the straight-at-the-screen reference."""
    return ((yaw - ref.yaw) + k_h * (ratio - ref.gaze_ratio),
            (pitch - ref.pitch) + k_v * (vratio - ref.gaze_vratio))


def fidget(prev_px: np.ndarray, px: np.ndarray) -> float:
    """Old (legacy) fidget: mean displacement of ALL 478 landmarks since the previous
    frame / interocular distance. Per frame, so it depends on the frame interval, and
    it includes the mouth and eyelids (talking and blinking count as movement)."""
    iod = _dist(px[INTEROCULAR[0]], px[INTEROCULAR[1]])
    if iod < 1e-6:
        return 0.0
    return float(np.linalg.norm(px - prev_px, axis=1).mean() / iod)


def fidget_velocity(prev_px: np.ndarray, px: np.ndarray, dt_s: float) -> float | None:
    """Head movement speed: mean displacement of the RIGID_POINTS / interocular distance
    / dt, i.e. interocular distances per second. Independent of the frame interval (a
    skipped frame does not double it) and of the distance to the camera; facial
    expressions (mouth, eyelids, brows) are not included. None if dt is not usable."""
    if dt_s <= 0 or dt_s > FIDGET_MAX_DT_S:
        return None
    iod = _dist(px[INTEROCULAR[0]], px[INTEROCULAR[1]])
    if iod < 1e-6:
        return None
    d = np.linalg.norm(px[RIGID_POINTS] - prev_px[RIGID_POINTS], axis=1).mean()
    return float(d / iod / dt_s)


def action_units(blendshapes: dict[str, float] | None) -> dict[str, float]:
    """A few blendshape scores (0-1) used as facial action units."""
    if not blendshapes:
        return {}
    return {name: blendshapes.get(name, 0.0) for name in AU_BLENDSHAPES}


SMILE_BLENDSHAPES = ("mouthSmileLeft", "mouthSmileRight")


def smile_score(blendshapes: dict[str, float] | None) -> float | None:
    """Mean of the two smile blendshapes (0-1); None without blendshapes.
    Kept out of AU_BLENDSHAPES on purpose: adding it there would change the rule-based
    au sub-score of configs that score all AUs (scored_aus: null)."""
    if not blendshapes:
        return None
    return sum(blendshapes.get(n, 0.0) for n in SMILE_BLENDSHAPES) / len(SMILE_BLENDSHAPES)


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
    gaze_vratio: float | None = None  # vertical iris position, mean of both eyes
    gaze_h: float | None = None       # combined horizontal gaze angle (deg), see module doc
    gaze_v: float | None = None       # combined vertical gaze angle (deg)
    looking: bool | None = None
    fidget: float | None = None       # None on the first frame after the face (re)appears
    au: dict[str, float] = field(default_factory=dict)
    iod: float | None = None          # interocular distance / image width (lean in = larger)
    smile: float | None = None        # mean of mouthSmileLeft/Right blendshapes (0-1)


@dataclass(frozen=True)
class PoseReference:
    """The person's own straight-at-the-screen head pose and iris ratios; k_h: personal
    horizontal eye gain (deg per ratio unit) if calibration could estimate it."""
    yaw: float = 0.0
    pitch: float = 0.0
    gaze_ratio: float = 0.5
    gaze_vratio: float = 0.5
    k_h: float | None = None


class FeatureExtractor:
    """Computes FrameFeatures from FaceResult; remembers the previous frame for fidgeting.

    Until set_reference() is called (by calibration), the reference is yaw = pitch = 0
    and iris ratio = 0.5.
    """

    def __init__(self, thresholds: dict | None = None, perception: dict | None = None):
        t = thresholds or {}
        p = perception or {}
        self.yaw_max = t.get("yaw_max_deg", 20.0)
        self.pitch_max = t.get("pitch_max_deg", 15.0)
        self.ratio_tol = t.get("gaze_ratio_tol", 0.15)
        self.iris_ratio_mode = p.get("iris_ratio", "x_only")        # projection | x_only
        self.fidget_mode = p.get("fidget_mode", "legacy")           # rigid_velocity | legacy
        self.gaze_model = p.get("gaze_model", "legacy")             # combined | legacy
        self.k_h = float(p.get("gaze_k_h", 70.0))
        self.k_v = float(p.get("gaze_k_v", 60.0))
        self.h_max = t.get("gaze_h_max_deg", 20.0)
        self.v_max = t.get("gaze_v_max_deg", 15.0)
        if self.gaze_model not in GAZE_MODELS:
            raise ValueError(f"perception.gaze_model must be one of {GAZE_MODELS}, got {self.gaze_model!r}")
        if self.iris_ratio_mode not in ("projection", "x_only"):
            raise ValueError(f"perception.iris_ratio must be projection or x_only, got {self.iris_ratio_mode!r}")
        if self.fidget_mode not in ("rigid_velocity", "legacy"):
            raise ValueError(f"perception.fidget_mode must be rigid_velocity or legacy, got {self.fidget_mode!r}")
        self.reference = PoseReference()
        self._prev_px: np.ndarray | None = None
        self._prev_ts: int | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> "FeatureExtractor":
        return cls(cfg.get("thresholds"), cfg.get("perception"))

    def set_reference(self, ref: PoseReference) -> None:
        self.reference = ref

    @property
    def k_h_used(self) -> float:
        """Horizontal eye gain in use: personal (calibration) if available, else config."""
        return self.reference.k_h if self.reference.k_h is not None else self.k_h

    def clear_reference(self) -> None:
        self.reference = PoseReference()

    def reset(self) -> None:
        self._prev_px = None
        self._prev_ts = None

    def _fidget(self, px: np.ndarray, ts: int) -> float | None:
        if self._prev_px is None:
            return None
        if self.fidget_mode == "legacy":
            return fidget(self._prev_px, px)
        return fidget_velocity(self._prev_px, px, (ts - self._prev_ts) / 1000.0)

    def compute(self, res: FaceResult) -> FrameFeatures:
        if not res.face_found:
            self._prev_px = None
            self._prev_ts = None
            return FrameFeatures(timestamp_ms=res.timestamp_ms, face_found=False)

        px = res.landmarks_px()
        ref = self.reference
        pitch, yaw, roll = head_pose(res.matrix) if res.matrix is not None else (None, None, None)
        g_r, g_l = gaze_ratios(px, self.iris_ratio_mode)
        g = (g_r + g_l) / 2.0
        vr = vertical_ratio(px)
        gh = gv = None
        if yaw is not None:
            head_dev = math.hypot(yaw - ref.yaw, pitch - ref.pitch)
            gh, gv = combined_gaze(yaw, pitch, g, vr, ref, self.k_h_used, self.k_v)
            if self.gaze_model == "combined":
                looking = abs(gh) < self.h_max and abs(gv) < self.v_max
            else:
                looking = looking_at_screen(yaw, pitch, g, self.yaw_max, self.pitch_max, self.ratio_tol,
                                            ref.yaw, ref.pitch, ref.gaze_ratio)
        else:
            head_dev = looking = None
        fid = self._fidget(px, res.timestamp_ms)
        self._prev_px = px
        self._prev_ts = res.timestamp_ms

        return FrameFeatures(
            timestamp_ms=res.timestamp_ms,
            face_found=True,
            ear=ear(px),
            mar=mar(px),
            pitch=pitch, yaw=yaw, roll=roll,
            head_dev=head_dev,
            gaze_right=g_r, gaze_left=g_l, gaze_ratio=g,
            gaze_vratio=vr, gaze_h=gh, gaze_v=gv,
            looking=looking,
            fidget=fid,
            au=action_units(res.blendshapes),
            iod=_dist(px[INTEROCULAR[0]], px[INTEROCULAR[1]]) / max(res.width, 1),
            smile=smile_score(res.blendshapes),
        )
