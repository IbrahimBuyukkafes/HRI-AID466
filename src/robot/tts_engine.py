import asyncio
import json
from pathlib import Path
import tempfile

import pygame

from .audio_info import mp3_bytes_duration_s, mp3_duration_s
from .markup import timing_path
from .settings import (
    AUDIO_DIR,
    QUESTION_PAUSE_MS,
    TTS_VOICE,
    TTS_RATE,
    TTS_VOLUME,
    TTS_PITCH
)

# edge_tts and pydub are only needed to GENERATE audio (scripts/generate_audio.py),
# not to play it, so they are imported there lazily.
#
# Word timing (added for the viseme mouth and the expressions): edge-tts reports a
# WordBoundary (offset, duration in 100 ns units, word) for every spoken word. Each
# generated <name>.mp3 gets a <name>.timing.json next to it:
#   {"audio": <name>.mp3, "duration_ms": ..., "words": [{"word", "start_ms", "dur_ms"}]}
# For the "question" variant the answer's times are shifted by the question audio and
# the pause.

TIMING_TOLERANCE_MS = 150    # generate_timing: synthesized vs existing audio length


def write_timing(audio_path, words, duration_ms):
    path = timing_path(audio_path)
    data = {"audio": Path(audio_path).name, "duration_ms": round(duration_ms, 1), "words": words}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


class TTSEngine:

    def __init__(self):

        self.audio_dir = AUDIO_DIR

        self.audio_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.voice = TTS_VOICE
        self.rate = TTS_RATE
        self.volume = TTS_VOLUME
        self.pitch = TTS_PITCH

    def _communicate(self, text):
        import edge_tts
        kw = dict(text=text, voice=self.voice, rate=self.rate, volume=self.volume, pitch=self.pitch)
        try:
            return edge_tts.Communicate(boundary="WordBoundary", **kw)
        except TypeError:      # older edge-tts: word boundaries are the default
            return edge_tts.Communicate(**kw)

    async def synthesize(self, text):
        """(mp3 bytes, [{word, start_ms, dur_ms}]) for a text, in memory."""
        audio = bytearray()
        words = []
        async for chunk in self._communicate(text).stream():
            if chunk["type"] == "audio":
                audio += chunk["data"]
            elif chunk["type"] == "WordBoundary":
                words.append({"word": chunk["text"],
                              "start_ms": round(chunk["offset"] / 1e4, 1),
                              "dur_ms": round(chunk["duration"] / 1e4, 1)})
        return bytes(audio), words

    async def generate_audio(
        self, text, filename
    ):

        output_path = self.audio_dir / filename

        audio, words = await self.synthesize(text)
        output_path.write_bytes(audio)
        write_timing(output_path, words, mp3_bytes_duration_s(audio) * 1000)

        print(f"Audio generated: {output_path}")

        return output_path

    def generate(self, text, filename):

        return asyncio.run(
            self.generate_audio(text, filename)
        )

    async def generate_timing_async(self, text, filename, question=False, pause_ms=QUESTION_PAUSE_MS):
        """Word timing for an EXISTING audio file, which is kept: the text is synthesized
        again in memory, and the timing is written only if the new audio has the same
        length (TIMING_TOLERANCE_MS); otherwise the voice output changed and the timing
        would not fit. Returns "ok", "missing" or "mismatch <ms>"."""
        path = self.audio_dir / filename
        if not path.exists():
            return "missing"
        existing_ms = mp3_duration_s(path) * 1000
        if question:
            q, a = split_question(text)
            qa, qw = await self.synthesize(q)
            aa, aw = await self.synthesize(a)
            q_ms = mp3_bytes_duration_s(qa) * 1000
            a_ms = mp3_bytes_duration_s(aa) * 1000
            new_ms = q_ms + pause_ms + a_ms
            words = qw + [dict(w, start_ms=round(w["start_ms"] + q_ms + pause_ms, 1)) for w in aw]
        else:
            audio, words = await self.synthesize(text)
            new_ms = mp3_bytes_duration_s(audio) * 1000
        if abs(new_ms - existing_ms) > TIMING_TOLERANCE_MS:
            return f"mismatch {new_ms - existing_ms:+.0f}ms"
        write_timing(path, words, existing_ms)
        return "ok"

    def generate_timing(self, text, filename, question=False, pause_ms=QUESTION_PAUSE_MS):

        return asyncio.run(self.generate_timing_async(text, filename, question, pause_ms))

    def play(self, filename):

        audio_path = self.audio_dir / filename

        if not audio_path.exists():
            raise FileNotFoundError(audio_path)

        pygame.mixer.music.load(str(audio_path))
        pygame.mixer.music.play()

    def is_playing(self):

        return pygame.mixer.music.get_busy()

    def get_position(self):

        return pygame.mixer.music.get_pos()

    def stop(self):

        pygame.mixer.music.stop()

    async def generate_question_audio(
        self, text, filename, pause_ms=QUESTION_PAUSE_MS
    ):

        from pydub import AudioSegment  # needs ffmpeg to read/write mp3

        question, answer = split_question(text)

        output_path = self.audio_dir / filename

        with tempfile.TemporaryDirectory() as temp:

            question_path = Path(temp) / "question.mp3"
            answer_path = Path(temp) / "answer.mp3"

            q_audio, q_words = await self.synthesize(question)
            a_audio, a_words = await self.synthesize(answer)
            question_path.write_bytes(q_audio)
            answer_path.write_bytes(a_audio)

            question_audio = AudioSegment.from_mp3(
                question_path
            )

            answer_audio = AudioSegment.from_mp3(
                answer_path
            )

            silence = AudioSegment.silent(
                duration=pause_ms,
                frame_rate=question_audio.frame_rate
            )

            combined = (
                question_audio
                + silence
                + answer_audio
            )

            combined.export(
                output_path,
                format="mp3"
            )

        shift = len(question_audio) + pause_ms
        words = q_words + [dict(w, start_ms=round(w["start_ms"] + shift, 1)) for w in a_words]
        write_timing(output_path, words, len(combined))

        print(f"Question audio generated: {output_path}")

        return output_path

    def generate_question(
        self, text, filename, pause_ms=QUESTION_PAUSE_MS
    ):

        return asyncio.run(
            self.generate_question_audio(
                text, filename, pause_ms
            )
        )


def split_question(text):
    """(question incl. '?', answer) of a "question" variant."""

    question, separator, answer = text.partition("?")

    if not separator or not answer.strip():
        raise ValueError(
            "Question variant must contain "
            "a question followed by an answer."
        )

    return question.strip() + "?", answer.strip()
