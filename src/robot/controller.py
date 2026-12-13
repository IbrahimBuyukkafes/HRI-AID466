import pygame

from .avatar import RobotAvatar
from .lip_sync import LipSync
from .markup import LISTEN_MIN_MS, schedule
from .narration import NarrationManager, audio_filename
from .tts_engine import TTSEngine
from .visemes import SHAPES

# Expressions (added for the study, see src/robot/README.md "Expressions"):
# the schedule of a segment comes from its TEXT only (markup.schedule): "?" sentences ->
# curious, the pause after them -> listening, {surprise} marks -> surprised. Strategy and
# condition play no part, so the robot follows the same rules in A and B. When an
# expression starts, an event is queued (pop_expression_events) for the session log.
# With expressions=False (run_session --static) nothing changes on the face and no event
# is queued.

PRIORITY = {"surprised": 3, "listening": 2, "curious": 1}
O_MOUTH_MS = 300           # the short "O" at the start of "surprised"
MOUTH_SMOOTH = 0.55        # per frame, toward the viseme target


def gaze_from_face(pos, mirrored=False, gain=1.0):
    """Robot gaze (-1..1, + = viewer's right / down) toward a face at pos = (x, y), an image
    fraction. On a raw (non-mirrored) webcam image a participant who moves to their right
    appears on the image LEFT; facing them, the robot then looks to its left, which is the
    viewer's right on the screen. None (no face) -> straight ahead."""
    if pos is None:
        return 0.0, 0.0
    x, y = pos
    gx = (x - 0.5) * 2.0 if mirrored else (0.5 - x) * 2.0
    gy = (y - 0.5) * 2.0
    clip = lambda v: max(-1.0, min(1.0, v * gain))  # noqa: E731
    return clip(gx), clip(gy)


class RobotController:

    def __init__(self, screen, content_path=None, expressions=True, mouth="visemes"):

        if mouth not in ("visemes", "legacy"):
            raise ValueError(f"unknown mouth mode {mouth!r}")
        self.avatar = RobotAvatar(screen)
        self.avatar.legacy_face = not expressions
        self.avatar.legacy_mouth = mouth == "legacy"
        self.tts = TTSEngine()
        self.lip_sync = LipSync()
        self.narration = NarrationManager(content_path)

        self.current_strategy = "standard"
        self.current_mouth = 0.0

        self.finished = False
        self.segment_completed = False
        self._was_speaking = False

        self.audio_cache = {}

        self.expressions_enabled = bool(expressions)
        self.schedule = []
        self._fired = set()
        self._active = None
        self._is_segment = False
        self._events = []
        self._mouth = SHAPES["REST"]

    def select_topic(self, topic_id):

        self.stop()

        self.narration.select_topic(topic_id)

        self.current_strategy = "standard"
        self.finished = False
        self.segment_completed = False

    def _load_lip(self, filename):
        if filename not in self.audio_cache:
            audio_path = self.tts.audio_dir / filename
            if not audio_path.exists():
                raise FileNotFoundError(audio_path)
            lip_data = LipSync()
            lip_data.load_audio(audio_path)
            self.audio_cache[filename] = lip_data
        return self.audio_cache[filename]

    def preload_audio(self, extra=()):
        """Decode every segment audio (and the extra files, e.g. the intro) for lip sync
        before the session, so nothing is decoded while audio plays."""

        for topic in self.narration.data["topics"]:

            for segment in topic["segments"]:

                for strategy in segment["variants"]:

                    self._load_lip(audio_filename(topic, segment, strategy))

        for filename in extra:
            self._load_lip(filename)

        print("All lip sync data preloaded.")

    def play_segment(self, strategy="standard"):

        if self.narration.current_topic is None:
            raise RuntimeError(
                "Select a topic before playing."
            )

        if strategy not in self.narration.STRATEGIES:
            raise ValueError(
                f"Invalid strategy: {strategy}"
            )

        if self.is_speaking() or self.finished:
            return False

        filename = self.narration.get_audio_filename(
            strategy
        )

        self.lip_sync = self._load_lip(filename)

        self.tts.play(filename)

        self.current_strategy = strategy
        self.current_mouth = 0.0
        self.segment_completed = False
        self._was_speaking = True

        lip = self.lip_sync
        self.schedule = schedule(self.narration.get_raw_text(strategy), lip.duration_ms, lip.timing,
                                 lip.silences(LISTEN_MIN_MS))
        self._start_expressions(is_segment=True)

        print(
            f"Playing segment "
            f"{self.narration.current_segment + 1} "
            f"| Strategy: {strategy}"
        )

        return True

    def play_audio_file(self, filename):
        """Play an audio file that is not a topic segment (e.g. introduction.mp3
        during calibration), with lip sync. Returns False if already speaking."""

        if self.is_speaking():
            return False

        self.lip_sync = self._load_lip(filename)

        self.tts.play(filename)

        self.current_mouth = 0.0
        self.segment_completed = False
        self._was_speaking = True
        self.schedule = []
        self._start_expressions(is_segment=False)

        return True

    # --- expressions --------------------------------------------------------------------
    def _start_expressions(self, is_segment):
        self._fired = set()
        self._active = None
        self._is_segment = is_segment
        if self.expressions_enabled:
            self.avatar.set_expression("neutral_speaking")
            self.avatar.pulse_o_mouth(False)
            if is_segment:
                self._emit("neutral_speaking", 0)

    def _emit(self, kind, word):
        self._events.append({
            "type": kind,
            "segment": self.narration.current_segment + 1,
            "strategy": self.current_strategy,
            "word": word,
        })

    def active_expression(self):
        """Kind of the text-bound cue active right now (curious / listening / surprised)
        or None. Computed from the schedule and the audio position, so it works with
        expressions off (--static) too. Used by the session app to derive the robot
        context of the evidence model (question_window, post_event); it depends only on
        the text and timing, so it is the same in every condition."""
        if not getattr(self, "schedule", None) or not self.is_speaking():
            return None
        pos = self.tts.get_position()
        best = None
        for ev in self.schedule:
            if ev.start_ms <= pos < ev.end_ms and (best is None or PRIORITY[ev.kind] > PRIORITY[best.kind]):
                best = ev
        return best.kind if best is not None else None

    def pop_expression_events(self):
        """Expressions that started since the last call: [{type, segment, strategy, word}]."""
        out, self._events = self._events, []
        return out

    def _update_expression(self, pos):
        active = None
        for i, ev in enumerate(self.schedule):
            if ev.start_ms <= pos < ev.end_ms and (
                    active is None or PRIORITY[ev.kind] > PRIORITY[self.schedule[active].kind]):
                active = i
        if active != self._active:
            self._active = active
            if active is None:
                self.avatar.set_expression("neutral_speaking")
            else:
                ev = self.schedule[active]
                self.avatar.set_expression(ev.kind)
                if active not in self._fired:
                    self._fired.add(active)
                    self._emit(ev.kind, ev.word)
        surprised = active is not None and self.schedule[active].kind == "surprised" \
            and pos - self.schedule[active].start_ms < O_MOUTH_MS
        self.avatar.pulse_o_mouth(surprised)

    def _finish_expressions(self):
        if self.expressions_enabled:
            self.avatar.pulse_o_mouth(False)
            self.avatar.set_expression("pleased")
            if self._is_segment:
                self._emit("pleased", -1)
        self._active = None

    def set_gaze_target(self, x, y):
        """Where the eyes look (-1..1, see gaze_from_face); (0, 0) = straight ahead."""
        self.avatar.set_gaze(x, y)

    # --- playback control ----------------------------------------------------------------
    def pause(self):
        """Pause the audio (resume with unpause). Do not call update() while paused:
        the mixer reports 'not busy' when paused, which would end the segment."""

        pygame.mixer.music.pause()

    def unpause(self):

        pygame.mixer.music.unpause()

    def next_segment(self, interrupt=False):
        """Go to the next segment; after the last one, mark the topic finished.

        While the robot is speaking this does nothing and returns False, unless
        interrupt=True, which stops the speech first (used by the keyboard demo;
        the adaptation logic calls it only after the segment has completed).
        """

        if self.is_speaking():
            if not interrupt:
                return False
            self.stop()

        if self.narration.next_segment():

            self.current_strategy = "standard"
            self.segment_completed = False

            return True

        self.finished = True
        return False

    def is_speaking(self):

        return self.tts.is_playing()

    def is_segment_completed(self):

        return self.segment_completed

    def is_finished(self):

        return self.finished

    def stop(self):

        self.tts.stop()

        self.avatar.set_speaking(False)

        self.current_mouth = 0.0
        self._mouth = SHAPES["REST"]
        self._was_speaking = False
        self.segment_completed = False
        self.schedule = []
        self._active = None

    def reset(self):

        self.stop()

        self.narration.reset()

        self.current_strategy = "standard"
        self.finished = False

    def get_status(self):

        topic = self.narration.current_topic

        return {
            "topic": topic["id"] if topic else None,
            "segment": self.narration.current_segment + 1,
            "total_segments": len(topic["segments"]) if topic else 0,
            "strategy": self.current_strategy,
            "speaking": self.is_speaking(),
            "segment_completed": self.segment_completed,
            "finished": self.finished
        }

    def update(self, dt):

        speaking = self.is_speaking()

        if self._was_speaking and not speaking:
            self.segment_completed = True
            self._finish_expressions()

        self._was_speaking = speaking

        self.avatar.set_speaking(speaking)

        if speaking:

            position = self.tts.get_position()

            target = self.lip_sync.get_mouth_openness(
                position
            )

            self.current_mouth += (
                target - self.current_mouth
            ) * 0.65

            self._mouth = self._mouth.lerp(self.lip_sync.get_mouth_shape(position), MOUTH_SMOOTH)
            self.avatar.set_mouth_openness(self.current_mouth)    # legacy mouth
            self.avatar.set_mouth_shape(self._mouth)

            if self.expressions_enabled:
                self._update_expression(position)

        else:

            self.current_mouth = 0.0
            self._mouth = SHAPES["REST"]

        self.avatar.update(dt)

    def draw(self):

        self.avatar.draw()
