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

Added for the study (pilot preparation; the original structure is kept):

- **Viseme mouth**: the mouth follows the letters of each word (Turkish is written as
  it is spoken), the loudness scales the opening and the mouth closes between words
  (`visemes.py`, word timing from `<audio>.timing.json`). Without a timing file the
  shape comes from the audio only (loudness + spectral centroid for round vs spread).
- **Eyebrows, eye size, pupils, head tilt and nod**, with eased 0.22 s transitions.
- **Expressions bound to the text** (`markup.py`): `neutral_speaking`, `curious`
  (a sentence ending with `?`), `listening` (the pause after it, >= 1.5 s),
  `surprised` (`{surprise}` marks in `content/topics.json`), `pleased` (segment end).
  The same rules in every condition; see `docs/expression_markup.md`.
- **Eyes follow the participant** (smoothed face position from the perception thread;
  straight ahead without a face and in `--mock`).
- Every new behaviour can be switched off (config `robot`), and `--static` turns them all off.

## Files

| Path | Purpose |
|---|---|
| `src/robot/settings.py` | Window, colours, avatar size, TTS voice, file locations |
| `src/robot/avatar.py` | Avatar drawing and animation (blink, idle, brows, pupils, mouth shapes, tilt/nod, expressions) |
| `src/robot/tts_engine.py` | Audio generation (Edge-TTS, with word timing) and playback (pygame) |
| `src/robot/lip_sync.py` | Mouth openness and shape from the audio (and the word timing) |
| `src/robot/visemes.py` | Letter -> mouth shape (width, height, roundness, teeth) |
| `src/robot/markup.py` | `{surprise}` marks, word times, the expression schedule of a segment |
| `src/robot/audio_info.py` | mp3 duration without decoding |
| `src/robot/narration.py` | Topics, segments and audio file names (marks stripped from the spoken text) |
| `src/robot/controller.py` | `RobotController`: the interface used by the adaptation logic |
| `content/topics.json` | Narration texts (all strategy variants) |
| `content/topics_test.json` | 6-segment test topic reusing the bees audio (segment field `"audio": "bees_1"`) |
| `assets/audio/` | Pre-generated audio: `<topic>_<segment>_<strategy>.mp3` and its word timing `<...>.timing.json` |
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
`winget install Gyan.FFmpeg`. Existing files in `assets/audio/` are overwritten;
the script first copies them to `assets/audio_backup_<date>_<time>/` (ignored by git).
`{surprise}` marks are stripped before synthesis. `--only bees_1` limits the files.

Word timing only (keeps the mp3 files; no ffmpeg needed):

```
python scripts/generate_audio.py --timing-only
```

The text is synthesized again in memory and its word boundaries are written to
`<audio>.timing.json` only if the new audio is as long as the existing file (within
150 ms); otherwise the file is reported as `mismatch` and keeps the audio-only mouth.

## Integration interface

`RobotController` (import with `from src.robot import RobotController`):

- `RobotController(screen, content_path=None, expressions=True, mouth="visemes")`: another
  narration file (default `content/topics.json`); `expressions=False` = original face
  (no brows/pupils, no expressions); `mouth="legacy"` = the original loudness-only ellipse
- `select_topic(topic_id)`, `preload_audio(extra=())` (extra files such as the intro)
- `play_segment(strategy)`, `next_segment()`
- `play_audio_file(filename)`: plays a non-segment file such as `introduction.mp3` with lip sync
- `pause()`, `unpause()`: do not call `update()` while paused (the mixer reports "not busy")
- `is_speaking()`, `is_segment_completed()`, `is_finished()`
- `get_status()`, `update(dt)`, `draw()`, `stop()`, `reset()`
- `pop_expression_events()`: expressions that started since the last call,
  `[{type, segment, strategy, word}]` (logged as `expression_start` by `run_session.py`)
- `set_gaze_target(x, y)`: eye direction in -1..1; `gaze_from_face(pos, mirrored, gain)`
  converts a face position in the camera image (a raw webcam image is not mirrored:
  a participant who moves to their right appears on the image left, and the robot,
  facing them, looks to its left = the viewer's right)

The adaptation policy chooses the strategy at segment boundaries: when a segment
is completed, it reads the engagement score and calls `next_segment()` followed by
`play_segment(<strategy>)`.

## Current limitations

- Two topics (`bees`, `volcanoes`) with 6 segments each; the standard segments last
  about 25-28 s (shorter than the 30-45 s planned in the proposal).
- `assets/audio/introduction.mp3` is not in `topics.json`; `scripts/run_session.py`
  plays it during the 30 s calibration (config `session.intro_audio`).

## Developer

Emre Elmas — AID466 Human–Robot Interaction, Hacettepe University
(original module: avatar, TTS, lip sync, narration, controller). Expressions, viseme
mouth, word timing and gaze following were added later for the study; see above.
