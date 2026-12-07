r"""Generate all narration audio from content/topics.json into assets/audio/.

Needs an internet connection (Edge-TTS). The "question" variants also need ffmpeg
(pydub joins question + pause + answer). Existing files are OVERWRITTEN.
Run from the project root (conda activate hri):  python scripts/generate_audio.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.robot.narration import NarrationManager  # noqa: E402
from src.robot.tts_engine import TTSEngine  # noqa: E402


def main():

    narration = NarrationManager()
    tts = TTSEngine()

    narration.generate_all_audio(tts)

    print("\nAll audio files generated!")


if __name__ == "__main__":
    main()
