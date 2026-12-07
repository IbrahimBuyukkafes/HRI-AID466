# Virtual Social Robot (`src/robot`)

Animated 2D social robot for the Engagement-Aware Robot Explanations project
(AID466 Human–Robot Interaction). Originally developed by Emre Elmas as a
standalone `robot_module/`; integrated into this repository as the `src.robot`
package.

## Features

- Animated 2D robot avatar with natural blinking and a subtle idle movement
- Turkish text-to-speech (Edge-TTS, voice `tr-TR-AhmetNeural`), generated offline
- Audio-driven lip sync (RMS amplitude of the audio in 25 ms windows)
- Offline playback of pre-generated audio (no internet needed during the study)
- JSON-based narration content, split into segments
- Four narration strategies per segment, all carrying the same core information:
  `standard`, `short_summary`, `question`, `surprising_fact`
- Three-second pause after the question in the `question` strategy
- Control interface (`RobotController`) for the adaptation logic

## Files

| Path | Purpose |
|---|---|
| `src/robot/settings.py` | Window, colours, avatar size, TTS voice, file locations |
| `src/robot/avatar.py` | Avatar drawing and animation (blink, idle, mouth) |
| `src/robot/tts_engine.py` | Audio generation (Edge-TTS) and playback (pygame) |
| `src/robot/lip_sync.py` | Mouth openness from the audio amplitude |
| `src/robot/narration.py` | Topics, segments and audio file names |
| `src/robot/controller.py` | `RobotController`: the interface used by the adaptation logic |
| `content/topics.json` | Narration texts (all strategy variants) |
| `content/topics_test.json` | 6-segment test topic reusing the bees audio (segment field `"audio": "bees_1"`) |
| `assets/audio/` | Pre-generated audio: `<topic>_<segment>_<strategy>.mp3` |
| `scripts/run_robot_demo.py` | Standalone keyboard demo |
| `scripts/generate_audio.py` | Regenerates all audio from `content/topics.json` |

## Running

Set up the conda environment `hri` as described in the main `README.md`, then from the project root:

```
conda activate hri
python scripts/run_robot_demo.py
```

Playback does not need ffmpeg: the audio is decoded with pygame.

### Keyboard controls

| Key | Action |
|---|---|
| SPACE | Play the current segment with the selected strategy |
| 1 / 2 / 3 / 4 | Select standard / short summary / question / surprising fact |
| N | Next segment |
| A | Automatic standard narration of the whole topic |
| D | Toggle debug information |
| S | Stop narration |
| R | Reset topic |
| ESC | Exit |

## Regenerating audio

After editing `content/topics.json`:

```
conda activate hri
python scripts/generate_audio.py
```

This needs an internet connection (Edge-TTS) and, for the `question` variants,
**ffmpeg** on the PATH (pydub joins question + pause + answer). On Windows:
`winget install Gyan.FFmpeg`. Existing files in `assets/audio/` are overwritten.

## Integration interface

`RobotController` (import with `from src.robot import RobotController`):

- `RobotController(screen, content_path=None)`: another narration file (default `content/topics.json`)
- `select_topic(topic_id)`, `preload_audio()`
- `play_segment(strategy)`, `next_segment()`
- `play_audio_file(filename)`: plays a non-segment file such as `introduction.mp3` with lip sync
- `pause()`, `unpause()`: do not call `update()` while paused (the mixer reports "not busy")
- `is_speaking()`, `is_segment_completed()`, `is_finished()`
- `get_status()`, `update(dt)`, `draw()`, `stop()`, `reset()`

The adaptation policy chooses the strategy at segment boundaries: when a segment
is completed, it reads the engagement score and calls `next_segment()` followed by
`play_segment(<strategy>)`.

## Current limitations

- Sample content only: one topic (`bees`) with two segments. The study needs two
  topics with 6–8 segments each.
- `assets/audio/introduction.mp3` is not in `topics.json`; `scripts/run_session.py`
  plays it during the 30 s calibration (config `session.intro_audio`).

## Developer

Emre Elmas — AID466 Human–Robot Interaction, Hacettepe University
