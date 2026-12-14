import json
from pathlib import Path

from .markup import strip_marks
from .settings import CONTENT_PATH, QUESTION_PAUSE_MS


def audio_filename(topic, segment, strategy):
    """<topic>_<segment>_<strategy>.mp3, or <audio>_<strategy>.mp3 if the segment has
    an "audio" field (lets test content reuse existing files, e.g. "audio": "bees_1")."""

    base = segment.get("audio", f"{topic['id']}_{segment['id']}")
    return f"{base}_{strategy}.mp3"


class NarrationManager:

    STRATEGIES = [
        "standard",
        "short_summary",
        "question",
        "surprising_fact"
    ]

    def __init__(self, content_path=None):

        self.content_path = Path(content_path) if content_path else CONTENT_PATH

        with open(
            self.content_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.data = json.load(file)

        self.topics = {
            topic["id"]: topic
            for topic in self.data["topics"]
        }

        self.current_topic = None
        self.current_segment = 0

    def select_topic(self, topic_id):

        if topic_id not in self.topics:
            raise ValueError(
                f"Unknown topic: {topic_id}"
            )

        self.current_topic = self.topics[topic_id]
        self.current_segment = 0

    def get_segment_count(self):

        return len(
            self.current_topic["segments"]
        )

    def get_text(self, strategy="standard"):
        """The spoken text (expression marks such as {surprise} removed)."""

        return strip_marks(self.get_raw_text(strategy))

    def get_raw_text(self, strategy="standard"):
        """The text as written in the content file, with its expression marks."""

        if strategy not in self.STRATEGIES:
            raise ValueError(
                f"Unknown strategy: {strategy}"
            )

        segment = self.current_topic[
            "segments"
        ][self.current_segment]

        return segment["variants"][strategy]

    def get_audio_filename(
        self, strategy="standard"
    ):

        segment = self.current_topic[
            "segments"
        ][self.current_segment]

        return audio_filename(
            self.current_topic, segment, strategy
        )

    def next_segment(self):

        if (
            self.current_segment + 1
            < self.get_segment_count()
        ):

            self.current_segment += 1
            return True

        return False

    def reset(self):

        self.current_segment = 0

    def iter_texts(self):
        """(filename, strategy, spoken text) of every segment variant."""

        for topic in self.data["topics"]:
            for segment in topic["segments"]:
                for strategy, text in segment["variants"].items():
                    yield audio_filename(topic, segment, strategy), strategy, strip_marks(text)

    def generate_all_audio(self, tts, timing_only=False, only=None):
        """Generate every audio file (and its .timing.json). The marks are stripped
        first, they are never spoken. timing_only=True keeps the existing mp3 files and
        writes only the word timing (see TTSEngine.generate_timing). Returns the
        list of (filename, status)."""

        results = []

        for filename, strategy, text in self.iter_texts():

            if only and only not in filename:
                continue

            print(f"{'Timing' if timing_only else 'Generating'}: {filename}")

            if timing_only:
                status = tts.generate_timing(text, filename, question=(strategy == "question"),
                                             pause_ms=QUESTION_PAUSE_MS)

            elif strategy == "question":

                tts.generate_question(
                    text,
                    filename,
                    pause_ms=QUESTION_PAUSE_MS
                )
                status = "ok"

            else:

                tts.generate(text, filename)
                status = "ok"

            results.append((filename, status))

        return results
