r"""Generate the narration audio from content/topics.json into assets/audio/.

Needs an internet connection (Edge-TTS). Expression marks such as {surprise} are
stripped first (src/robot/markup.py): they are never spoken.

  python scripts/generate_audio.py --timing-only
      Keeps the existing mp3 files and writes only <name>.timing.json (word timing for
      the viseme mouth and the expressions). Each text is synthesized again in memory;
      the timing is written only if that audio has the same length as the existing
      file (within 150 ms). A "mismatch" means the voice output changed: then the
      timing would not fit, and that file falls back to the audio-only mouth.

  python scripts/generate_audio.py [--only bees_1]
      Regenerates the audio (and its timing). FIRST copies assets/audio to
      assets/audio_backup_<date>_<time> (ignored by git). The "question" variants
      also need ffmpeg (pydub joins question + pause + answer).

Run from the project root (conda activate hri).
"""

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.robot.narration import NarrationManager  # noqa: E402
from src.robot.settings import AUDIO_DIR  # noqa: E402
from src.robot.tts_engine import TTSEngine  # noqa: E402


def backup_audio() -> Path | None:
    if not AUDIO_DIR.exists() or not any(AUDIO_DIR.iterdir()):
        return None
    dst = AUDIO_DIR.parent / f"audio_backup_{datetime.now():%Y%m%d_%H%M%S}"
    shutil.copytree(AUDIO_DIR, dst)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timing-only", action="store_true", help="keep the mp3 files, write only the word timing")
    ap.add_argument("--only", help="only files whose name contains this text (e.g. bees_1, standard)")
    ap.add_argument("--content", help="content file (default content/topics.json)")
    args = ap.parse_args()

    narration = NarrationManager(args.content)
    tts = TTSEngine()

    if not args.timing_only:
        dst = backup_audio()
        if dst is not None:
            print(f"Yedek: {dst}")

    results = narration.generate_all_audio(tts, timing_only=args.timing_only, only=args.only)

    bad = [(f, s) for f, s in results if s != "ok"]
    print(f"\n{len(results) - len(bad)}/{len(results)} ok")
    for f, s in bad:
        print(f"  {f}: {s}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
