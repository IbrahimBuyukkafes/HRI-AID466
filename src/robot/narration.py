import json

from .settings import CONTENT_PATH, QUESTION_PAUSE_MS


class NarrationManager:

    STRATEGIES = [
        "standard",
        "short_summary",
        "question",
        "surprising_fact"
    ]

    def __init__(self):

        self.content_path = CONTENT_PATH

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

        topic_id = self.current_topic["id"]

        segment_id = self.current_topic[
            "segments"
        ][self.current_segment]["id"]

        return (
            f"{topic_id}_"
            f"{segment_id}_"
            f"{strategy}.mp3"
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

                    filename = (
                        f"{topic['id']}_"
                        f"{segment['id']}_"
                        f"{strategy}.mp3"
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
