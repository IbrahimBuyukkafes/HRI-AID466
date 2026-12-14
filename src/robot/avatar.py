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
    "neutral_speaking": dict(brow_l=-5.0, brow_r=-5.0, ang_l=3.0, ang_r=3.0, eye_scale=0.98, squint=0.72,
                             tilt=0.0, nod=0.0, smile=0.65),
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
        self.o_mouth.set(0.45 if on else 0.0)

    # --- V2 rendering (cached static layers, 2x supersampled head) --------------------
    @staticmethod
    def _gradient(surf, rect, radius, top, bottom, scale=2):
        """Rounded, vertically shaded surface, built only when caching the shell."""
        x, y, w, h = (int(v * scale) for v in rect)
        tile = pygame.Surface((w, h), pygame.SRCALPHA)
        for j in range(h):
            t = j / max(1, h - 1)
            rgb = tuple(round(a + (b-a)*t) for a, b in zip(top, bottom))
            pygame.draw.line(tile, (*rgb, 255), (0, j), (w-1, j))
        mask = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(mask, (255,255,255,255), mask.get_rect(), border_radius=radius*scale)
        tile.blit(mask, (0,0), special_flags=pygame.BLEND_RGBA_MULT)
        surf.blit(tile, (x,y))

    def _make_head(self):
        s = pygame.Surface((920, 800), pygame.SRCALPHA)
        g = lambda r, rad, a, b: self._gradient(s, r, rad, a, b)
        # Logical centre: (230, 220). All face coordinates stay compatible.
        for x in (48, 366):
            g((x,168,46,108), 23, (172,190,208), (83,103,126))
            g((x+7,179,32,86), 16, (220,232,242), (138,159,181))
            g((x+18,202,10,39), 5, (74,143,167), (35,83,111))
        g((63,96,340,260), 85, (165,185,205), (77,98,124))
        g((60,90,340,260), 85, (250,253,255), (161,182,204))
        g((69,99,322,242), 77, (220,232,243), (200,214,229))
        g((77,107,306,226), 70, (64,84,108), (19,32,49))
        g((82,112,296,216), 65, (26,45,65), (9,19,34))
        # A narrow, restrained reflection integrated into the glass, not across the eyes.
        g((158,120,144,3), 2, (54,75,95), (37,56,75))
        g((207,65,46,9), 5, (37,89,109), (19,49,69))
        g((212,67,36,5), 3, (184,249,255), (61,194,219))
        return s

    def _make_body(self):
        s = pygame.Surface((760, 280), pygame.SRCALPHA)
        g = lambda r, rad, a, b: self._gradient(s, r, rad, a, b)
        # Logical origin: centre_x - 190, centre_y + 90.
        g((158,6,64,72), 18, (79,101,126), (37,54,76))
        g((170,8,40,65), 14, (223,235,245), (115,140,165))
        g((90,57,200,63), 30, (238,246,252), (127,151,178))
        g((98,58,184,45), 22, (249,252,255), (190,207,224))
        g((146,91,88,17), 8, (32,56,77), (16,34,53))
        g((176,96,28,6), 3, (158,247,255), (55,181,212))
        return pygame.transform.smoothscale(s, (380,140))

    def _ensure_art(self):
        if getattr(self, "_shell_hi", None) is None:
            self._shell_hi = self._make_head()
            self._body_art = self._make_body()
            self._head_surf = pygame.Surface((920,800), pygame.SRCALPHA)
            self._shadow_art = pygame.Surface((340,40), pygame.SRCALPHA)
            for i in range(18):
                pygame.draw.ellipse(self._shadow_art, (0,0,0,4+i*2),
                                    (i*5,i,340-i*10,40-i*2))

    def draw_body(self):
        self._ensure_art()
        cx, cy = self.center_x, self.center_y
        self.screen.blit(self._shadow_art, (cx-170,cy+203))
        self.screen.blit(self._body_art, (cx-190,cy+90))

    def draw_head(self, surf=None, cx=None, cy=None):
        self._ensure_art()
        surf = self.screen if surf is None else surf
        cx = self.center_x if cx is None else cx
        cy = self.center_y if cy is None else cy
        surf.blit(pygame.transform.smoothscale(self._shell_hi,(460,400)), (cx-230,cy-220))

    def draw_eyes(self, surf=None, cx=None, cy=None, scale=1):
        surf = self.screen if surf is None else surf
        cx = self.center_x if cx is None else cx
        cy = self.center_y if cy is None else cy
        p = {k: t.value for k,t in self.params.items()}
        gx, gy = self.gaze_x.value, self.gaze_y.value
        size = p["eye_scale"]
        w = 45 * size
        h = max(3, 65 * size * self.eye_openness)
        # Squint by shortening the eye instead of covering the glass with an opaque patch.
        h *= 1 - (0 if self.legacy_face else p["squint"] * 0.60)
        def rr(r, color, radius):
            pygame.draw.rect(surf,color,tuple(round(v*scale) for v in r),border_radius=max(1,round(radius*scale)))
        for side, offset in (("l",-70),("r",70)):
            ex = cx+offset+gx*5
            ey = cy-30+gy*3
            if h > 8:
                # Low contrast halo, with multiple shaded steps rather than a hard ring.
                for pad, color in ((9,(13,35,51)),(6,(17,46,62)),(3,(26,70,86))):
                    rr((ex-w/2-pad,ey-h/2-pad,w+2*pad,h+2*pad),color,min(w,h)/2+pad)
            rr((ex-w/2,ey-h/2,w,h),EYE_COLOR,min(w,h)/2)
            if self.legacy_face:
                continue
            if h > 20:
                r = min(9*size, h*0.23)
                px = ex + gx * max(0,w/2-r-3)
                py = ey + gy * max(0,h/2-r-4)
                pygame.draw.circle(surf,PUPIL_COLOR,(round(px*scale),round(py*scale)),round(r*scale))
                pygame.draw.circle(surf,(183,250,255),(round((px-3)*scale),round((py-3)*scale)),max(1,round(2*scale)))
            self._draw_brow(surf,ex,cy-30-32-12,p["brow_"+side],p["ang_"+side],side=="r",scale)

    def _draw_brow(self, surf, x, y, raise_px, angle_deg, mirror, scale=1):
        a = math.radians(angle_deg)*(1 if mirror else -1)
        points = []
        for i in range(33):
            t = -1 + 2*i/32
            xx = 23*t
            yy = -7*(1-t*t)
            px = x + xx*math.cos(a) + yy*math.sin(a)
            py = y - raise_px - xx*math.sin(a) + yy*math.cos(a)
            points.append((round(px*scale), round(py*scale)))
        pygame.draw.lines(surf, EYE_COLOR, False, points, 4*scale)
        for point in (points[0], points[-1]):
            pygame.draw.circle(surf, EYE_COLOR, point, 2*scale)

    def draw_mouth_shape(self,width,height,roundness=0.0,teeth=0.0,surf=None,cx=None,cy=None,scale=1):
        surf = self.screen if surf is None else surf
        cx = self.center_x if cx is None else cx
        cy = self.center_y if cy is None else cy
        my = cy+58
        w = max(10,width*(1-0.2*roundness))
        h = max(4,height)
        if not self.legacy_mouth and self.expression == "neutral_speaking" and roundness < 0.65:
            # A gentle upturn at both corners; no forced opening during pauses.
            bend = 7.0 * self.params["smile"].value
            def curved_points(thickness):
                upper, lower = [], []
                for i in range(41):
                    t = -1 + 2*i/40
                    x = cx + w*t/2
                    y = my - bend*t*t
                    half = thickness/2 * math.sqrt(max(0, 1-t*t))
                    upper.append((round(x*scale), round((y-half)*scale)))
                    lower.append((round(x*scale), round((y+half)*scale)))
                return upper, lower
            if height < 3:
                points = [(round((cx+w*t/2)*scale), round((my-bend*t*t)*scale))
                          for t in (-1+i/20 for i in range(41))]
                pygame.draw.lines(surf,MOUTH_COLOR,False,points,4*scale)
                for point in (points[0],points[-1]):
                    pygame.draw.circle(surf,MOUTH_COLOR,point,2*scale)
                return
            upper, lower = curved_points(h)
            pygame.draw.polygon(surf,MOUTH_COLOR,upper+lower[::-1])
            if h > 10:
                upper, lower = curved_points(h-7)
                # Inset the cavity horizontally as well as vertically.
                inner = [(round(cx*scale+(x-cx*scale)*.88),y) for x,y in upper+lower[::-1]]
                pygame.draw.polygon(surf,MOUTH_CAVITY,inner)
            if teeth > .5:
                pygame.draw.rect(surf,ROBOT_BODY_COLOR,(round((cx-w/4)*scale),round((my-h/2+3)*scale),round(w/2*scale),2*scale),border_radius=scale)
            return
        r = pygame.Rect(round((cx-w/2)*scale),round((my-h/2)*scale),round(w*scale),round(h*scale))
        def shape(rect,color):
            if roundness >= .5:
                pygame.draw.ellipse(surf,color,rect)
            else:
                pygame.draw.rect(surf,color,rect,border_radius=max(1,rect.height//2))
        shape(r,MOUTH_COLOR)
        if height > 13:
            shape(r.inflate(-8*scale,-8*scale),MOUTH_CAVITY)
        if teeth > .5:
            pygame.draw.rect(surf,ROBOT_BODY_COLOR,(round((cx-w/3)*scale),round((my-h/2+1)*scale),round(2*w/3*scale),3*scale),border_radius=scale)

    def draw_mouth(self,surf=None,cx=None,cy=None,scale=1):
        surf = self.screen if surf is None else surf
        cx = self.center_x if cx is None else cx
        cy = self.center_y if cy is None else cy
        if self.is_speaking and self.legacy_mouth:
            h = max(3,45*self.mouth_openness)
            w = 40+30*self.mouth_openness
            pygame.draw.ellipse(surf,MOUTH_COLOR,tuple(round(v*scale) for v in (cx-w/2,cy+58-h/2,w,h)))
        elif self.is_speaking:
            shape = self.mouth
            # Keep closed visemes (M/B/P and pauses) closed.
            if shape.height > 0:
                softened = MouthShape(
                    max(44, shape.width),
                    shape.height * 0.78,
                    shape.roundness,
                    shape.teeth,
                )
                shape = shape.lerp(softened, 0.45)
            o = self.o_mouth.value
            if o > 0.01:
                shape = shape.lerp(
                    MouthShape(44, max(shape.height, 26), 0.65, 0), o
                )
            self.draw_mouth_shape(
                shape.width, shape.height, shape.roundness, shape.teeth,
                surf, cx, cy, scale
            )
        elif self.o_mouth.value > .3:
            self.draw_mouth_shape(48,38,1.0,0,surf,cx,cy,scale)
        else:
            depth = 8+13*self.params["smile"].value
            points = []
            for i in range(41):
                a = math.pi*i/40
                points.append((round((cx+35*math.cos(a))*scale),round((cy+56-depth+depth*math.sin(a))*scale)))
            pygame.draw.lines(surf,MOUTH_COLOR,False,points,5*scale)
            for point in (points[0],points[-1]):
                pygame.draw.circle(surf,MOUTH_COLOR,point,max(1,round(2.5*scale)))

    def draw(self):
        self.draw_body()
        hs = self._head_surf
        hs.fill((0,0,0,0))
        hs.blit(self._shell_hi,(0,0))
        self.draw_eyes(hs,230,220,scale=2)
        self.draw_mouth(hs,230,220,scale=2)
        tilt = self.params["tilt"].value
        nod = self.params["nod"].value*4.0*math.sin(self.animation_time*2*math.pi*1.3)
        # Rotate about the same logical centre as before, downsample for clean edges.
        if abs(tilt) >= .3:
            image = pygame.transform.rotozoom(hs,-tilt,0.5)
        else:
            image = pygame.transform.smoothscale(hs,(460,400))
        self.screen.blit(image,image.get_rect(center=(self.center_x,self.center_y-20+round(nod))))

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
