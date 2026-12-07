import pygame

from .avatar import RobotAvatar
from .lip_sync import LipSync
from .narration import NarrationManager, audio_filename
from .tts_engine import TTSEngine


class RobotController:

    def __init__(self, screen, content_path=None):

        self.avatar = RobotAvatar(screen)
        self.tts = TTSEngine()
        self.lip_sync = LipSync()
        self.narration = NarrationManager(content_path)

        self.current_strategy = "standard"
        self.current_mouth = 0.0

        self.finished = False
        self.segment_completed = False
        self._was_speaking = False

        self.audio_cache = {}

    def select_topic(self, topic_id):

        self.stop()

        self.narration.select_topic(topic_id)

        self.current_strategy = "standard"
        self.finished = False
        self.segment_completed = False

    def preload_audio(self):

        for topic in self.narration.data["topics"]:

            for segment in topic["segments"]:

                for strategy in segment["variants"]:

                    filename = audio_filename(
                        topic, segment, strategy
                    )

                    if filename in self.audio_cache:
                        continue

                    audio_path = (
                        self.tts.audio_dir / filename
                    )

                    if not audio_path.exists():
                        raise FileNotFoundError(audio_path)

                    lip_data = LipSync()
                    lip_data.load_audio(audio_path)

                    self.audio_cache[filename] = lip_data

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

        if filename in self.audio_cache:

            self.lip_sync = self.audio_cache[filename]

        else:

            audio_path = self.tts.audio_dir / filename
            self.lip_sync.load_audio(audio_path)

        self.tts.play(filename)

        self.current_strategy = strategy
        self.current_mouth = 0.0
        self.segment_completed = False
        self._was_speaking = True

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

        lip = LipSync()
        lip.load_audio(self.tts.audio_dir / filename)
        self.lip_sync = lip

        self.tts.play(filename)

        self.current_mouth = 0.0
        self.segment_completed = False
        self._was_speaking = True

        return True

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
        self._was_speaking = False
        self.segment_completed = False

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

        self._was_speaking = speaking

        self.avatar.set_speaking(speaking)
        self.avatar.update(dt)

        if speaking:

            position = self.tts.get_position()

            target = self.lip_sync.get_mouth_openness(
                position
            )

            self.current_mouth += (
                target - self.current_mouth
            ) * 0.65

        else:

            self.current_mouth = 0.0

        self.avatar.set_mouth_openness(
            self.current_mouth
        )

    def draw(self):

        self.avatar.draw()
