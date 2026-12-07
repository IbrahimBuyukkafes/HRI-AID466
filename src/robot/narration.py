import json
from pathlib import Path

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

    def generate_all_audio(self, tts):

        for topic in self.data["topics"]:

            for segment in topic["segments"]:

                for strategy, text in (
                    segment["variants"].items()
                ):

                    filename = audio_filename(
                        topic, segment, strategy
                    )

                    print(f"Generating: {filename}")

                    if strategy == "question":

                        tts.generate_question(
                            text,
                            filename,
                            pause_ms=QUESTION_PAUSE_MS
                        )

                    else:

                        tts.generate(text, filename)
