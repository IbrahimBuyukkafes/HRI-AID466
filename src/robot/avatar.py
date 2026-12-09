import pygame
import math
import random
from .settings import *  # noqa: F403
from .visemes import SHAPES, MouthShape

# Original avatar by Emre Elmas (body, head, blinking eyes, idle movement, mouth).
# Added for the study (src/robot/README.md, "Expressions"):
#  * eyebrows (height and angle per brow), eye size and a "smiling eyes" squint,
#    pupils that look toward a gaze target (participant following);
#  * a parametric mouth: draw_mouth_shape(width, height, roundness, teeth) driven by
#    visemes (src/robot/visemes.py);
#  * a small head tilt and nod;
#  * every parameter moves to its target with an eased transition (TRANSITION_S).

TRANSITION_S = 0.22          # 150-300 ms eased transitions between expressions
PUPIL_COLOR = (12, 74, 92)
MOUTH_CAVITY = (6, 12, 20)

# expression -> target parameters
EXPRESSIONS = {
    "neutral_speaking": dict(brow_l=0.0, brow_r=0.0, ang_l=0.0, ang_r=0.0, eye_scale=1.0, squint=0.0,
                             tilt=0.0, nod=0.0, smile=0.0),
    "curious": dict(brow_l=16.0, brow_r=-1.0, ang_l=-10.0, ang_r=3.0, eye_scale=1.04, squint=0.0,
                    tilt=6.0, nod=0.0, smile=0.0),
    "listening": dict(brow_l=4.0, brow_r=4.0, ang_l=0.0, ang_r=0.0, eye_scale=1.03, squint=0.0,
                      tilt=3.0, nod=1.0, smile=0.25),
    "surprised": dict(brow_l=10.0, brow_r=10.0, ang_l=-4.0, ang_r=-4.0, eye_scale=1.25, squint=0.0,
                      tilt=0.0, nod=0.0, smile=0.0),
    "pleased": dict(brow_l=4.0, brow_r=4.0, ang_l=0.0, ang_r=0.0, eye_scale=1.0, squint=0.45,
                    tilt=0.0, nod=0.0, smile=1.0),
}


def ease(x):
    """Smoothstep 0-1."""
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


class Tween:
    """A value that moves to its target with an eased transition."""

    def __init__(self, value=0.0, duration=TRANSITION_S):
        self.value = self._from = self.target = float(value)
        self.duration = duration
        self._t = duration

    def set(self, target, duration=None):
        target = float(target)
        if abs(target - self.target) < 1e-9:
            return
        self._from, self.target, self._t = self.value, target, 0.0
        if duration is not None:
            self.duration = duration

    def update(self, dt):
        if self._t < self.duration:
            self._t += dt
            self.value = self._from + (self.target - self._from) * ease(self._t / self.duration)
        else:
            self.value = self.target
        return self.value


class RobotAvatar:

    def __init__(self, screen):
        self.screen = screen

        self.center_x = WINDOW_WIDTH // 2
        self.center_y = WINDOW_HEIGHT // 2

        self.mouth_openness = 0.0
        self.eye_openness = 1.0
        self.is_speaking = False

        # Animation settings
        self.base_center_y = self.center_y
        self.animation_time = 0.0

        # Blink settings
        self.blink_timer = 0.0
        self.next_blink = random.uniform(3.0, 6.0)
        self.blink_duration = 0.18
        self.is_blinking = False
        self.blink_progress = 0.0

        # Expression parameters (eased) and state
        self.params = {k: Tween(v) for k, v in EXPRESSIONS["neutral_speaking"].items()}
        self.params["smile"] = Tween(1.0)          # idle: the original smile arc
        self.expression = "neutral_speaking"
        self.gaze_x = Tween(0.0, 0.25)             # -1..1, + = robot looks to the viewer's right
        self.gaze_y = Tween(0.0, 0.25)             # -1..1, + = down
        self.mouth = SHAPES["REST"]
        self.o_mouth = Tween(0.0, 0.12)            # 1 = short "O" (surprised)
        self._head_surf = None
        # legacy_face: the original face (no brows, no pupils); legacy_mouth: the original
        # RMS ellipse while speaking (config robot.expressions / robot.mouth)
        self.legacy_face = False
        self.legacy_mouth = False

    # --- expression control ---------------------------------------------------------
    def set_expression(self, name):
        if name not in EXPRESSIONS:
            raise ValueError(f"unknown expression {name!r}")
        self.expression = name
        for k, v in EXPRESSIONS[name].items():
            self.params[k].set(v)

    def set_gaze(self, x, y):
        """Gaze target in -1..1 (None or (0, 0) = straight ahead)."""
        self.gaze_x.set(max(-1.0, min(1.0, x)))
        self.gaze_y.set(max(-1.0, min(1.0, y)))

    def set_mouth_shape(self, shape):
        self.mouth = shape

    def pulse_o_mouth(self, on):
        self.o_mouth.set(1.0 if on else 0.0)

    # --- drawing ---------------------------------------------------------------------
    def draw_body(self):

        cx = self.center_x
        cy = self.center_y

        # Ground shadow
        pygame.draw.ellipse(
            self.screen,
            (5, 8, 14),
            (cx - 150, cy + 205, 300, 25)
        )

        # Neck
        pygame.draw.rect(
            self.screen,
            ROBOT_SHADOW_COLOR,
            (cx - 30, cy + 110, 60, 75),
            border_radius=15
        )

        # Base
        pygame.draw.rect(
            self.screen,
            ROBOT_BODY_COLOR,
            (cx - 110, cy + 165, 220, 45),
            border_radius=22
        )

    def draw_head(self, surf=None, cx=None, cy=None):

        surf = surf or self.screen
        cx = self.center_x if cx is None else cx
        cy = self.center_y if cy is None else cy

        # Left ear
        pygame.draw.rect(
            surf,
            ROBOT_SHADOW_COLOR,
            (cx - 190, cy - 55, 50, 120),
            border_radius=24
        )

        # Right ear
        pygame.draw.rect(
            surf,
            ROBOT_SHADOW_COLOR,
            (cx + 140, cy - 55, 50, 120),
            border_radius=24
        )

        # Head shell
        pygame.draw.rect(
            surf,
            ROBOT_BODY_COLOR,
            (
                cx - ROBOT_WIDTH // 2,
                cy - ROBOT_HEIGHT // 2,
                ROBOT_WIDTH,
                ROBOT_HEIGHT
            ),
            border_radius=85
        )

        # Face panel
        pygame.draw.rect(
            surf,
            FACE_COLOR,
            (cx - 150, cy - 110, 300, 215),
            border_radius=65
        )

        # Status light
        pygame.draw.rect(
            surf,
            EYE_COLOR,
            (cx - 18, cy - 155, 36, 7),
            border_radius=4
        )

    def draw_eyes(self, surf=None, cx=None, cy=None):

        surf = surf or self.screen
        cx = self.center_x if cx is None else cx
        cy = self.center_y if cy is None else cy
        p = {k: t.value for k, t in self.params.items()}
        gx, gy = self.gaze_x.value, self.gaze_y.value

        scale = p["eye_scale"]
        eye_width = int(45 * scale)
        eye_height = max(
            3, int(65 * scale * self.eye_openness)
        )

        for side, offset in (("l", -70), ("r", 70)):
            ex = cx + offset + int(gx * 5)
            ey = cy - 30 + int(gy * 3)
            rect = pygame.Rect(ex - eye_width // 2, ey - eye_height // 2, eye_width, eye_height)

            pygame.draw.rect(
                surf,
                EYE_COLOR,
                rect,
                border_radius=min(22, eye_height // 2)
            )

            if self.legacy_face:
                continue

            # pupil, looking toward the gaze target
            if eye_height > 24:
                r = int(9 * scale)
                px = ex + int(gx * (eye_width / 2 - r - 3))
                py = ey + int(gy * (eye_height / 2 - r - 4))
                pygame.draw.circle(surf, PUPIL_COLOR, (px, py), r)

            # "smiling eyes": the lower part is covered by a curve
            if p["squint"] > 0.02:
                cover_h = eye_height
                top = ey + eye_height // 2 - int(eye_height * p["squint"] * 0.75)
                pygame.draw.ellipse(surf, FACE_COLOR, (rect.x - 8, top, eye_width + 16, cover_h))

            self._draw_brow(surf, ex, cy - 30 - int(65 * scale) // 2 - 18,
                            p["brow_" + side], p["ang_" + side], mirror=(side == "r"))

    def _draw_brow(self, surf, x, y, raise_px, angle_deg, mirror):
        """A brow centred at (x, y - raise_px); angle > 0 lifts the outer end."""
        half = 25
        a = math.radians(angle_deg) * (1 if mirror else -1)
        dx, dy = math.cos(a) * half, math.sin(a) * half
        c = (x, y - raise_px)
        p1 = (c[0] - dx, c[1] + dy)
        p2 = (c[0] + dx, c[1] - dy)
        pygame.draw.line(surf, EYE_COLOR, p1, p2, 7)
        for q in (p1, p2):
            pygame.draw.circle(surf, EYE_COLOR, (int(q[0]), int(q[1])), 3)

    def draw_mouth_shape(self, width, height, roundness=0.0, teeth=0.0, surf=None, cx=None, cy=None):
        """Mouth with a given width and height (px), roundness 0 (spread) - 1 (round 'O')
        and teeth 0/1 (f/v: lower lip against the teeth)."""
        surf = surf or self.screen
        cx = self.center_x if cx is None else cx
        my = (self.center_y if cy is None else cy) + 58
        w = max(10, int(width * (1.0 - 0.2 * roundness)))
        h = int(height)
        if h < 3:
            pygame.draw.rect(surf, MOUTH_COLOR, (cx - w // 2, my - 3, w, 6), border_radius=3)
            return
        rect = pygame.Rect(cx - w // 2, my - h // 2, w, h)
        round_mouth = roundness >= 0.5

        def shape(r, color):
            if round_mouth:
                pygame.draw.ellipse(surf, color, r)
            else:
                pygame.draw.rect(surf, color, r, border_radius=max(2, r.height // 2))

        shape(rect, MOUTH_COLOR)
        if h > 13:
            # dark mouth cavity inside a thin lip
            lip = 6 if round_mouth else 5
            shape(rect.inflate(-2 * lip, -2 * lip), MOUTH_CAVITY)
        if teeth > 0.5:
            pygame.draw.rect(surf, ROBOT_BODY_COLOR, (cx - w // 3, my - h // 2 + 1, 2 * w // 3, 4),
                             border_radius=2)

    def draw_mouth(self, surf=None, cx=None, cy=None):

        surf = surf or self.screen
        cx = self.center_x if cx is None else cx
        cy = self.center_y if cy is None else cy

        if self.is_speaking and self.legacy_mouth:
            # original mouth (Emre Elmas): ellipse from the loudness only
            h = max(3, int(45 * self.mouth_openness))
            w = int(40 + 30 * self.mouth_openness)
            pygame.draw.ellipse(surf, MOUTH_COLOR, (cx - w // 2, cy + 58 - h // 2, w, h))

        elif self.is_speaking:
            shape = self.mouth
            o = self.o_mouth.value
            if o > 0.01:
                shape = shape.lerp(MouthShape(48, max(shape.height, 38), 1.0, 0), o)
            self.draw_mouth_shape(shape.width, shape.height, shape.roundness, shape.teeth, surf, cx, cy)

        else:
            if self.o_mouth.value > 0.3:
                self.draw_mouth_shape(48, 38, 1.0, 0, surf, cx, cy)
                return
            # smile 1 = the original arc (cx - 35, cy + 35, 70, 42); smaller = flatter
            smile = self.params["smile"].value
            depth = int(round(8 + 13 * smile))
            pygame.draw.arc(
                surf,
                MOUTH_COLOR,
                (cx - 35, cy + 56 - depth, 70, 2 * depth),
                3.14,
                6.28,
                5
            )

    def draw(self):

        self.draw_body()
        tilt = self.params["tilt"].value
        nod = self.params["nod"].value * 4.0 * math.sin(self.animation_time * 2 * math.pi * 1.3)
        if abs(tilt) < 0.3 and abs(nod) < 0.3:
            self.draw_head()
            self.draw_eyes()
            self.draw_mouth()
            return
        # tilted / nodding head: draw it on its own surface and rotate
        size = (460, 400)
        if self._head_surf is None:
            self._head_surf = pygame.Surface(size, pygame.SRCALPHA)
        hs = self._head_surf
        hs.fill((0, 0, 0, 0))
        hx, hy = size[0] // 2, size[1] // 2 + 20
        self.draw_head(hs, hx, hy)
        self.draw_eyes(hs, hx, hy)
        self.draw_mouth(hs, hx, hy)
        rot = pygame.transform.rotozoom(hs, -tilt, 1.0)
        r = rot.get_rect(center=(self.center_x, self.center_y - 20 + int(nod)))
        self.screen.blit(rot, r)

    def update(self, dt):

        self.animation_time += dt

        # Subtle idle movement
        self.center_y = int(
            self.base_center_y
            + math.sin(self.animation_time * 1.5) * 3
        )

        for t in self.params.values():
            t.update(dt)
        self.gaze_x.update(dt)
        self.gaze_y.update(dt)
        self.o_mouth.update(dt)

        # Blink animation
        if not self.is_blinking:

            self.blink_timer += dt

            if self.blink_timer >= self.next_blink:
                self.is_blinking = True
                self.blink_progress = 0.0

        else:

            self.blink_progress += dt

            progress = min(
                self.blink_progress / self.blink_duration,
                1.0
            )

            self.eye_openness = (
                1.0 - math.sin(progress * math.pi)
            )

            if progress >= 1.0:

                self.is_blinking = False
                self.eye_openness = 1.0
                self.blink_timer = 0.0
                self.next_blink = random.uniform(3.0, 6.0)

    def set_speaking(self, speaking):

        self.is_speaking = speaking

        if not speaking:
            self.mouth_openness = 0.0
            self.mouth = SHAPES["REST"]

    def set_mouth_openness(self, value):
        """Old interface (RMS only): a mouth that opens and widens with the loudness."""

        self.mouth_openness = max(
            0.0, min(1.0, value)
        )
        self.mouth = MouthShape(40 + 30 * self.mouth_openness, max(0.0, 45 * self.mouth_openness), 0.0, 0.0)
