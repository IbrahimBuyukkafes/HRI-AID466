"""Per-person calibration (proposal Sec. 5.2).

Collects the 1-second rows (SecondSummary) of the first `calibration_sec` seconds.

Phase 1 (first `reference_sec` seconds, default 5): measure the person's own
straight-at-the-screen head pose and iris ratio (median of the per-second means)
and give it to the FeatureExtractor. The camera is not centred on the screen, so
looking straight at it is not yaw = pitch = 0 / ratio = 0.5; from here on
"looking at the screen" and head_dev are measured relative to this reference.

Also in phase 1, if thresholds.ear_mode is "personal": the person's own open-eye
EAR (median of the per-second mean EAR) times thresholds.ear_ratio (0.70) becomes
the eye-closed threshold of the SecondWindow (perclos). People looking down at a
screen below the camera have a smaller EAR, so a fixed 0.20 counted open eyes as
closed. If no EAR was measured, or ear_mode is "fixed", thresholds.ear_closed stays.

Phase 2 (the remaining seconds): compute the mean (mu) and standard deviation
(sigma) of every feature, now relative to the reference.
sigma has a per-feature lower bound (config perception.sigma_floor): a single tiny
floor is not enough, because a person who always looks at the screen and rarely
blinks during calibration gets sigma ~ 0 for gaze/perclos/yawn, and then any small
change gives a huge z (e.g. 300). The floors are in each feature's own units.
z is also clipped to +-z_clip.
The baseline is kept in memory for the participant's session only; it is not saved.

Invalid seconds (face_ratio below the threshold, all NaN) are skipped; NaN values
inside valid seconds (e.g. fidget on the first frame) are ignored per feature.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .features import AU_BLENDSHAPES, FeatureExtractor, PoseReference
from .window import SecondSummary, SecondWindow

FEATURES = (
    ["gaze_on_screen", "perclos", "yawn", "head_dev", "fidget"]
    + [f"au_{n}" for n in AU_BLENDSHAPES]
)

SIGMA_FLOOR = 1e-3   # fallback for features without their own floor
Z_CLIP = 6.0


def sigma_floors(spec: float | dict | None) -> dict[str, float]:
    """Per-feature sigma floors from config: a number (same for all) or a dict with
    `default`, feature names, and `au` (applies to every au_* feature)."""
    if spec is None or isinstance(spec, (int, float)):
        base = SIGMA_FLOOR if spec is None else float(spec)
        return {k: base for k in FEATURES}
    default = float(spec.get("default", SIGMA_FLOOR))
    out = {}
    for k in FEATURES:
        if k in spec:
            out[k] = float(spec[k])
        elif k.startswith("au_") and "au" in spec:
            out[k] = float(spec["au"])
        else:
            out[k] = default
    return out


@dataclass(frozen=True)
class Baseline:
    mu: dict[str, float]
    sigma: dict[str, float]
    n_seconds: int          # seconds observed during calibration
    n_valid: int            # of which valid
    z_clip: float = Z_CLIP
    reference: PoseReference | None = None   # None if phase 1 had no valid second
    ear_ref: float = math.nan                # open-eye EAR measured in phase 1
    ear_closed: float = math.nan             # eye-closed threshold used for perclos

    def reference_text(self) -> str:
        r = self.reference
        ear = f", EAR {self.ear_ref:.3f} -> kapali esigi {self.ear_closed:.3f}" if not math.isnan(self.ear_ref) \
            else (f", EAR esigi {self.ear_closed:.3f} (sabit)" if not math.isnan(self.ear_closed) else "")
        if r is None:
            return "Duz bakis referansi OLCULEMEDI (ilk saniyelerde yuz yok)" + ear
        return (f"Duz bakis referansi: yaw {r.yaw:+.1f}, pitch {r.pitch:+.1f}, iris orani {r.gaze_ratio:.2f}"
                + ear)

    def z(self, row: dict[str, float]) -> dict[str, float]:
        """(x - mu) / sigma for each feature in `row`, clipped to +-z_clip (NaN stays NaN)."""
        out = {}
        for k in FEATURES:
            if k not in row or k not in self.mu:
                continue
            z = (row[k] - self.mu[k]) / self.sigma[k]
            out[k] = z if math.isnan(z) else max(-self.z_clip, min(self.z_clip, z))
        return out


class Calibrator:
    """Feed SecondSummary rows with add(); `done` turns True after `duration_sec` seconds.

    If an `extractor` is given, the reference measured in phase 1 is applied to it
    with set_reference() (and cleared again on reset()). If a `window` is given and
    ear_mode is "personal", the personal eye-closed threshold is applied to it
    (and set back to the fixed one on reset()).
    """

    def __init__(self, duration_sec: float = 30.0, sigma_floor: float | dict | None = None,
                 min_valid_ratio: float = 0.5, z_clip: float = Z_CLIP,
                 reference_sec: int = 5, extractor: FeatureExtractor | None = None,
                 window: SecondWindow | None = None, ear_mode: str = "fixed", ear_ratio: float = 0.70):
        if ear_mode not in ("fixed", "personal"):
            raise ValueError(f"ear_mode must be 'fixed' or 'personal', got {ear_mode!r}")
        self.duration_ms = int(duration_sec * 1000)
        self.reference_sec = int(reference_sec)
        self.extractor = extractor
        self.window = window
        self.ear_mode = ear_mode
        self.ear_ratio = float(ear_ratio)
        self.ear_ref = math.nan
        self.reference: PoseReference | None = None
        self._ref_rows: list[dict[str, float]] = []
        self._ref_done = self.reference_sec <= 0
        self._sigma_floor_spec = sigma_floor
        self.sigma_floor = sigma_floors(sigma_floor)
        self.z_clip = z_clip
        self.min_valid_ratio = min_valid_ratio
        self._start: int | None = None
        self._rows: list[dict[str, float]] = []
        self._n_seen = 0
        self.baseline: Baseline | None = None

    @classmethod
    def from_config(cls, cfg: dict, extractor: FeatureExtractor | None = None,
                    window: SecondWindow | None = None) -> "Calibrator":
        p = cfg["perception"]
        t = cfg.get("thresholds", {})
        return cls(p["calibration_sec"], p.get("sigma_floor"), p.get("min_valid_ratio", 0.5),
                   z_clip=p.get("z_clip", Z_CLIP),
                   reference_sec=p.get("reference_sec", 5), extractor=extractor, window=window,
                   ear_mode=t.get("ear_mode", "fixed"), ear_ratio=t.get("ear_ratio", 0.70))

    @property
    def phase(self) -> str:
        """'reference' (phase 1), 'baseline' (phase 2) or 'done'."""
        return "done" if self.done else ("baseline" if self._ref_done else "reference")

    @property
    def done(self) -> bool:
        return self.baseline is not None

    def progress(self) -> float:
        """0-1, based on the number of seconds seen."""
        return min(1.0, self._n_seen * 1000 / self.duration_ms)

    def add(self, s: SecondSummary) -> Baseline | None:
        """Add one second. Returns the Baseline once, when calibration completes."""
        if self.done:
            return None
        if self._start is None:
            self._start = s.t_start_ms
        if s.t_start_ms >= self._start + self.duration_ms:
            return self.finish()

        self._n_seen += 1
        if not self._ref_done:
            if s.valid:
                self._ref_rows.append(s.to_row())
            if self._n_seen >= self.reference_sec:
                self._finish_reference()
        elif s.valid:
            self._rows.append(s.to_row())
        if self._n_seen * 1000 >= self.duration_ms:
            return self.finish()
        return None

    def _finish_reference(self) -> None:
        self._ref_done = True
        ear = np.array([r.get("mean_ear", math.nan) for r in self._ref_rows], dtype=float)
        ear = ear[~np.isnan(ear)]
        self.ear_ref = float(np.median(ear)) if ear.size else math.nan
        if self.ear_mode == "personal" and not math.isnan(self.ear_ref) and self.window is not None:
            self.window.set_ear_threshold(self.ear_ratio * self.ear_ref)
        vals = {}
        for k in ("mean_yaw", "mean_pitch", "mean_gaze_ratio"):
            v = np.array([r[k] for r in self._ref_rows], dtype=float)
            v = v[~np.isnan(v)]
            vals[k] = float(np.median(v)) if v.size else math.nan
        if any(math.isnan(v) for v in vals.values()):
            return  # no valid second: keep the default reference (yaw=pitch=0, ratio=0.5)
        self.reference = PoseReference(vals["mean_yaw"], vals["mean_pitch"], vals["mean_gaze_ratio"])
        if self.extractor is not None:
            self.extractor.set_reference(self.reference)

    def finish(self) -> Baseline:
        """Compute mu/sigma from the phase-2 rows collected so far."""
        if not self._ref_done:
            self._finish_reference()
        mu, sigma = {}, {}
        for k in FEATURES:
            vals = np.array([r[k] for r in self._rows], dtype=float)
            vals = vals[~np.isnan(vals)]
            if vals.size == 0:
                mu[k], sigma[k] = math.nan, math.nan
                continue
            mu[k] = float(vals.mean())
            sd = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            sigma[k] = max(sd, self.sigma_floor[k])
        n_phase2 = max(self._n_seen - self.reference_sec, 0)
        ear_closed = self.window.ear_closed if self.window is not None else math.nan
        self.baseline = Baseline(mu, sigma, n_phase2, len(self._rows), self.z_clip, self.reference,
                                 self.ear_ref, ear_closed)
        return self.baseline

    @property
    def ok(self) -> bool:
        """False if no reference was measured or too few valid seconds: recalibrate."""
        b = self.baseline
        return (b is not None and b.reference is not None and b.n_seconds > 0
                and b.n_valid / b.n_seconds >= self.min_valid_ratio)

    def reset(self) -> None:
        if self.extractor is not None:
            self.extractor.clear_reference()
        if self.window is not None:
            self.window.set_ear_threshold(None)
        self.__init__(self.duration_ms / 1000, self._sigma_floor_spec, self.min_valid_ratio,
                      self.z_clip, self.reference_sec, self.extractor,
                      self.window, self.ear_mode, self.ear_ratio)
