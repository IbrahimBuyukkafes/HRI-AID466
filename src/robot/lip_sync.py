import numpy as np
import pygame

# The audio is decoded with pygame's own mp3 support (pygame.mixer.Sound) instead
# of pydub, so playing the study does not need ffmpeg installed (it was needed
# only for reading the mp3 here). The amplitude computation is unchanged.


class LipSync:

    def __init__(self, window_ms=25):

        self.window_ms = window_ms
        self.amplitudes = np.array([])
        self.duration_ms = 0

    def load_audio(self, audio_path):

        if not pygame.mixer.get_init():
            pygame.mixer.init()

        sound = pygame.mixer.Sound(str(audio_path))
        sample_rate, bits, _ = pygame.mixer.get_init()

        samples = pygame.sndarray.array(sound).astype(np.float32)
        if samples.ndim == 2:          # stereo -> mono
            samples = samples.mean(axis=1)

        samples /= float(2 ** (abs(bits) - 1))

        window_size = int(
            sample_rate * self.window_ms / 1000
        )

        amplitudes = []

        for start in range(
            0, len(samples), window_size
        ):

            chunk = samples[
                start:start + window_size
            ]

            rms = np.sqrt(
                np.mean(chunk ** 2)
            )

            amplitudes.append(rms)

        amplitudes = np.array(amplitudes)

        if len(amplitudes) > 0:

            reference = np.percentile(
                amplitudes, 95
            )

            if reference > 0:

                amplitudes /= reference

        amplitudes = np.clip(
            amplitudes, 0.0, 1.0
        )

        # Remove very quiet sounds
        amplitudes[amplitudes < 0.08] = 0.0

        self.amplitudes = amplitudes
        self.duration_ms = int(sound.get_length() * 1000)

        print(
            f"Lip sync loaded: "
            f"{self.duration_ms / 1000:.2f} seconds"
        )

    def get_mouth_openness(self, position_ms):

        if position_ms < 0:
            return 0.0

        index = int(
            position_ms / self.window_ms
        )

        if index >= len(self.amplitudes):
            return 0.0

        return float(self.amplitudes[index])
