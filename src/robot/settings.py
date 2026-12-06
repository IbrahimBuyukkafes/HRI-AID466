"""Robot module settings (window, colours, avatar size, TTS voice) and file locations.

Named settings.py (not config.py) so it is not confused with the project's
config/default.yaml, which holds the perception and adaptation parameters.
"""

from pathlib import Path

# Project paths: narration texts and pre-generated audio are study materials,
# so they live at the project root, not inside the code package.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONTENT_PATH = PROJECT_ROOT / "content" / "topics.json"
AUDIO_DIR = PROJECT_ROOT / "assets" / "audio"

# Window settings
WINDOW_WIDTH = 1000
WINDOW_HEIGHT = 700
FPS = 60

WINDOW_TITLE = "AID466 - Virtual Social Robot"

# Colors
BACKGROUND_COLOR = (12, 17, 27)
ROBOT_BODY_COLOR = (225, 232, 240)
ROBOT_SHADOW_COLOR = (148, 163, 184)
FACE_COLOR = (17, 30, 46)
EYE_COLOR = (103, 232, 249)
MOUTH_COLOR = (103, 232, 249)

# Robot settings
ROBOT_WIDTH = 340
ROBOT_HEIGHT = 260

# TTS settings
TTS_VOICE = "tr-TR-AhmetNeural"
TTS_RATE = "+0%"
TTS_VOLUME = "+0%"
TTS_PITCH = "+0Hz"

# Pause after the question in the "question" strategy (ms)
QUESTION_PAUSE_MS = 3000
