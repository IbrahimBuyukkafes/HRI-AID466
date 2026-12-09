import numpy as np
import pygame

from .markup import load_timing
from .visemes import SHAPES, VisemeTrack, fallback_shape

# The audio is decoded with pygame's own mp3 support (pygame.mixer.Sound) instead
# of pydub, so playing the study does not need ffmpeg installed (it was needed
# only for reading the mp3 here). The amplitude computation is unchanged.
#
# Added for the viseme mouth (src/robot/visemes.py):
#  * the spectral centroid of every 25 ms window, normalized per file to a
#    "roundness" 0-1 (low centroid = rounded o/u, high = spread e/i), used when the
#    audio has no timing file;
#  * the word boundaries from <audio>.timing.json (scripts/generate_audio.py) if present;
#  * silences(): long quiet stretches (for the "listening" expression without timing).


class LipSync:

    def __init__(self, window_ms=25):

        self.window_ms = window_ms
        self.amplitudes = np.array([])
        self.roundness = np.array([])
        self.duration_ms = 0
        self.timing = None          # word boundaries or None
        self.track = None           # VisemeTrack if timing exists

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

        n_win = len(samples) // window_size
        frames = samples[:n_win * window_size].reshape(n_win, window_size) if n_win else np.zeros((0, window_size))

        amplitudes = np.sqrt(np.mean(frames ** 2, axis=1)) if n_win else np.array([])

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
        self.roundness = self._roundness(frames, sample_rate, amplitudes)
        self.duration_ms = int(sound.get_length() * 1000)
        self.timing = load_timing(audio_path)
        self.track = VisemeTrack(self.timing) if self.timing else None

        print(
            f"Lip sync loaded: "
            f"{self.duration_ms / 1000:.2f} seconds"
            + (" (word timing)" if self.timing else "")
        )

    @staticmethod
    def _roundness(frames, sample_rate, amplitudes):
        """Spectral centroid per window, mapped to 0-1 roundness (per-file percentiles)."""
        if len(frames) == 0:
            return np.array([])
        win = np.hanning(frames.shape[1]).astype(np.float32)
        spec = np.abs(np.fft.rfft(frames * win, axis=1))
        freqs = np.fft.rfftfreq(frames.shape[1], 1.0 / sample_rate)
        band = (freqs >= 80) & (freqs <= 5000)
        power = spec[:, band]
        centroid = (power * freqs[band]).sum(axis=1) / np.maximum(power.sum(axis=1), 1e-9)
        voiced = amplitudes > 0
        if voiced.sum() < 5:
            return np.zeros(len(frames))
        lo, hi = np.percentile(centroid[voiced], [10, 90])
        if hi - lo < 1e-6:
            return np.full(len(frames), 0.5)
        return np.clip((hi - centroid) / (hi - lo), 0.0, 1.0)

    def _index(self, position_ms):
        if position_ms < 0:
            return None
        index = int(position_ms / self.window_ms)
        return index if index < len(self.amplitudes) else None

    def get_mouth_openness(self, position_ms):

        index = self._index(position_ms)
        if index is None:
            return 0.0

        return float(self.amplitudes[index])

    def get_mouth_shape(self, position_ms):
        """MouthShape at this moment: visemes from the word timing if available,
        otherwise loudness + spectral centroid."""
        index = self._index(position_ms)
        if index is None:
            return SHAPES["REST"]
        rms = float(self.amplitudes[index])
        if self.track is not None:
            return self.track.shape_at(position_ms, rms)
        return fallback_shape(rms, float(self.roundness[index]) if len(self.roundness) > index else 0.5)

    def silences(self, min_ms=1000):
        """[(start_ms, end_ms)] of quiet stretches of at least min_ms."""
        out, start = [], None
        for i, a in enumerate(list(self.amplitudes) + [1.0]):
            if a <= 0.0 and start is None:
                start = i
            elif a > 0.0 and start is not None:
                if (i - start) * self.window_ms >= min_ms:
                    out.append((start * self.window_ms, i * self.window_ms))
                start = None
        return out
