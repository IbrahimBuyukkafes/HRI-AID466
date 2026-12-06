import asyncio
from pathlib import Path
import tempfile

import pygame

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

    async def generate_audio(
        self, text, filename
    ):

        import edge_tts

        output_path = self.audio_dir / filename

        communicate = edge_tts.Communicate(
            text=text,
            voice=self.voice,
            rate=self.rate,
            volume=self.volume,
            pitch=self.pitch
        )

        await communicate.save(str(output_path))

        print(f"Audio generated: {output_path}")

        return output_path

    def generate(self, text, filename):

        return asyncio.run(
            self.generate_audio(text, filename)
        )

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

        import edge_tts
        from pydub import AudioSegment  # needs ffmpeg to read/write mp3

        question, separator, answer = text.partition("?")

        if not separator or not answer.strip():
            raise ValueError(
                "Question variant must contain "
                "a question followed by an answer."
            )

        question = question.strip() + "?"
        answer = answer.strip()

        output_path = self.audio_dir / filename

        with tempfile.TemporaryDirectory() as temp:

            question_path = Path(temp) / "question.mp3"
            answer_path = Path(temp) / "answer.mp3"

            for part, path in [
                (question, question_path),
                (answer, answer_path)
            ]:

                communicate = edge_tts.Communicate(
                    text=part,
                    voice=self.voice,
                    rate=self.rate,
                    volume=self.volume,
                    pitch=self.pitch
                )

                await communicate.save(str(path))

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
