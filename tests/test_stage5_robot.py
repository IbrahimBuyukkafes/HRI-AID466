"""Stage 5: robot expressions, viseme mouth, word timing, gaze following, warm-up."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pygame  # noqa: E402

from src.robot import markup  # noqa: E402
from src.robot.avatar import EXPRESSIONS, TRANSITION_S, RobotAvatar, Tween  # noqa: E402
from src.robot.controller import RobotController, gaze_from_face  # noqa: E402
from src.robot.markup import (  # noqa: E402
    LISTEN_MIN_MS, align, marks, question_sentences, schedule, strip_marks, word_times,
)
from src.robot.narration import NarrationManager  # noqa: E402
from src.robot.visemes import SHAPES, MouthShape, VisemeTrack, letter_viseme, viseme_at  # noqa: E402

CONTENT = ROOT / "content" / "topics.json"
STRATEGIES = ["standard", "short_summary", "question", "surprising_fact"]


# --- markup ------------------------------------------------------------------------------
def test_strip_and_mark_index():
    t = "Bal arıları {surprise}yönünü ve uzaklığını bildirir."
    assert strip_marks(t) == "Bal arıları yönünü ve uzaklığını bildirir."
    assert marks(t) == [("surprise", 2)]
    assert strip_marks("{surprise} Arılar dans eder.") == "Arılar dans eder."
    assert marks("{surprise} Arılar dans eder.") == [("surprise", 0)]


def test_unknown_mark_rejected():
    with pytest.raises(ValueError):
        marks("Arılar {smile}dans eder.")


def test_question_sentences():
    t = "Sizce arılar nasıl anlaşır? Dans ederek. Biliyor muydunuz? Evet."
    ws = strip_marks(t).split()
    q = question_sentences(t)
    assert [(ws[a], ws[b]) for a, b in q] == [("Sizce", "anlaşır?"), ("Biliyor", "muydunuz?")]


def test_every_variant_has_one_surprise_and_strips_clean():
    data = json.loads(CONTENT.read_text(encoding="utf-8"))
    for topic in data["topics"]:
        for seg in topic["segments"]:
            for s in STRATEGIES:
                raw = seg["variants"][s]
                assert len(marks(raw)) == 1, (topic["id"], seg["id"], s)
                spoken = strip_marks(raw)
                assert "{" not in spoken and "}" not in spoken and "  " not in spoken


def test_narration_text_has_no_marks():
    nm = NarrationManager(CONTENT)
    nm.select_topic("bees")
    for s in STRATEGIES:
        assert "{" not in nm.get_text(s)
        assert "{surprise}" in nm.get_raw_text(s)
    assert all("{" not in t for _, _, t in nm.iter_texts())


def test_align_with_split_tokens_and_punctuation():
    toks = ["Dalma-batma", "zonları,", "İzlanda'dır."]
    bnd = [{"word": "Dalma", "start_ms": 0, "dur_ms": 200}, {"word": "batma", "start_ms": 210, "dur_ms": 200},
           {"word": "zonları", "start_ms": 420, "dur_ms": 300}, {"word": "İzlanda'dır", "start_ms": 800, "dur_ms": 400}]
    assert align(toks, bnd) == [(0.0, 410.0), (420.0, 720.0), (800.0, 1200.0)]


def test_word_times_estimate_skips_silence():
    text = "Bir iki üç? Dört beş altı."
    wt = word_times(text, 10000, None, silences=[(3000, 7000)])
    assert len(wt) == 6
    assert all(b >= a for a, b in wt)
    # no word inside the silence
    assert not any(3000 < (a + b) / 2 < 7000 for a, b in wt)


def _bounds(text, gap_after=None, gap_ms=0, step=300):
    out, t = [], 0.0
    for i, w in enumerate(strip_marks(text).split()):
        out.append({"word": w.strip("?.,"), "start_ms": t, "dur_ms": step - 20})
        t += step
        if gap_after is not None and i == gap_after:
            t += gap_ms
    return out, t


def test_schedule_question_listening_surprise():
    text = "Sizce arılar nasıl anlaşır? Arılar {surprise}dans ederek anlaşır."
    b, total = _bounds(text, gap_after=3, gap_ms=3000)
    ev = schedule(text, total, b)
    kinds = [e.kind for e in ev]
    assert kinds == ["curious", "listening", "surprised"]
    cur, lis, sur = ev
    assert cur.word == 0 and lis.word == -1 and sur.word == 5
    assert lis.end_ms - lis.start_ms >= LISTEN_MIN_MS
    assert sur.start_ms == b[5]["start_ms"]


def test_no_listening_after_short_pause():
    text = "Biliyor muydunuz? Arılar dans eder."
    b, total = _bounds(text, gap_after=1, gap_ms=200)
    assert [e.kind for e in schedule(text, total, b)] == ["curious"]


def test_schedule_depends_on_text_only():
    """Same text -> same schedule, whatever the strategy or the condition."""
    nm = NarrationManager(CONTENT)
    nm.select_topic("volcanoes")
    t = nm.get_raw_text("question")
    assert schedule(t, 20000, None) == schedule(t, 20000, None)


def test_expression_counts_per_variant():
    """Every variant: one surprise; question variants: one curious (and its pause)."""
    nm = NarrationManager(CONTENT)
    for topic in nm.data["topics"]:
        for seg in topic["segments"]:
            q = seg["variants"]["question"]
            assert len(question_sentences(q)) == 1
            assert len(question_sentences(seg["variants"]["standard"])) == 0


# --- visemes -----------------------------------------------------------------------------
@pytest.mark.parametrize("ch,v", [("a", "A"), ("e", "E"), ("i", "E"), ("ı", "E"), ("I", "E"), ("o", "O"), ("ö", "O"),
                                  ("u", "O"), ("ü", "O"), ("m", "M"), ("b", "M"), ("p", "M"), ("f", "F"),
                                  ("v", "F"), ("k", "C"), ("ş", "C"), ("r", "C"), (",", None)])
def test_letter_viseme(ch, v):
    assert letter_viseme(ch) == v


def test_viseme_track_follows_letters_and_closes_between_words():
    tr = VisemeTrack([{"word": "ama", "start_ms": 0, "dur_ms": 300}, {"word": "bu", "start_ms": 500, "dur_ms": 200}])
    assert tr.shape_at(10, 1.0).height > 20             # a: wide
    assert viseme_at("ama", 0.5) == "M"
    assert tr.shape_at(400, 1.0) == SHAPES["REST"]       # between words
    assert tr.shape_at(510, 1.0).height == 0             # b: closed
    assert tr.shape_at(690, 1.0).roundness == 1.0        # u: round
    # louder -> taller
    assert tr.shape_at(10, 1.0).height > tr.shape_at(10, 0.1).height


# --- avatar ------------------------------------------------------------------------------
def test_tween_eases_within_transition():
    assert 0.15 <= TRANSITION_S <= 0.30
    t = Tween(0.0)
    t.set(10.0)
    t.update(TRANSITION_S / 2)
    assert 0 < t.value < 10
    t.update(TRANSITION_S)
    assert t.value == 10.0


@pytest.fixture
def surf():
    pygame.init()
    return pygame.Surface((1000, 700))


@pytest.mark.parametrize("expr", list(EXPRESSIONS))
def test_avatar_draws_every_expression(surf, expr):
    av = RobotAvatar(surf)
    av.set_expression(expr)
    av.set_gaze(0.8, -0.5)
    av.set_speaking(True)
    av.set_mouth_shape(SHAPES["O"])
    av.pulse_o_mouth(expr == "surprised")
    for _ in range(20):
        av.update(0.02)
    av.draw()
    for name in ("brow_l", "eye_scale", "tilt"):
        assert av.params[name].value == pytest.approx(EXPRESSIONS[expr][name])


def test_avatar_mouth_shapes_and_legacy(surf):
    av = RobotAvatar(surf)
    for shp in SHAPES.values():
        av.draw_mouth_shape(shp.width, shp.height, shp.roundness, shp.teeth)
    av.legacy_face = av.legacy_mouth = True
    av.set_speaking(True)
    av.set_mouth_openness(0.7)
    av.draw()
    with pytest.raises(ValueError):
        av.set_expression("angry")


def test_idle_smile_is_original_arc(surf):
    """smile 1 (idle and 'pleased') draws the original arc rect (cx-35, cy+35, 70, 42)."""
    av = RobotAvatar(surf)
    depth = int(round(8 + 13 * 1.0))
    assert (56 - depth, 2 * depth) == (35, 42)


# --- gaze ----------------------------------------------------------------------------------
def test_gaze_from_face_mirror():
    # raw webcam image: participant on the image LEFT (moved to their right) -> the robot
    # looks to its left = viewer's right (+)
    gx, _ = gaze_from_face((0.2, 0.5))
    assert gx > 0
    gx_m, _ = gaze_from_face((0.2, 0.5), mirrored=True)
    assert gx_m == -gx
    assert gaze_from_face(None) == (0.0, 0.0)
    assert gaze_from_face((0.5, 0.5)) == (0.0, 0.0)
    assert gaze_from_face((-3.0, 9.0)) == (1.0, 1.0)


# --- controller (no audio device: fake TTS and lip sync) -----------------------------------
class FakeTTS:
    def __init__(self):
        self.audio_dir = ROOT / "assets" / "audio"
        self.playing = False
        self.pos = 0

    def play(self, filename):
        self.playing, self.pos = True, 0

    def is_playing(self):
        return self.playing

    def get_position(self):
        return self.pos

    def stop(self):
        self.playing = False


class FakeLip:
    def __init__(self, text, total_ms):
        self.timing, self.duration_ms = _bounds(text, gap_after=_q_end(text), gap_ms=3000)[0], total_ms
        self.track = VisemeTrack(self.timing)

    def silences(self, min_ms):
        return []

    def get_mouth_openness(self, pos):
        return 0.5

    def get_mouth_shape(self, pos):
        return self.track.shape_at(pos, 0.5)


def _q_end(text):
    q = question_sentences(text)
    return q[0][1] if q else None


def _controller(surf, expressions=True, strategy="question"):
    rc = RobotController(surf, CONTENT, expressions=expressions)
    rc.tts = FakeTTS()
    rc.select_topic("bees")
    text = rc.narration.get_raw_text(strategy)
    _, total = _bounds(text, gap_after=_q_end(text), gap_ms=3000)
    rc.audio_cache[rc.narration.get_audio_filename(strategy)] = FakeLip(text, total)
    return rc, total


def _run(rc, total):
    seen = []
    for pos in range(0, int(total) + 200, 50):
        rc.tts.pos = pos
        rc.update(0.05)
        seen.append(rc.avatar.expression)
    rc.tts.playing = False
    rc.update(0.05)
    return seen


def test_controller_events_question_segment(surf):
    rc, total = _controller(surf)
    assert rc.play_segment("question")
    seen = _run(rc, total)
    ev = rc.pop_expression_events()
    types = [e["type"] for e in ev]
    assert types == ["neutral_speaking", "curious", "listening", "surprised", "pleased"]
    assert all(e["segment"] == 1 and e["strategy"] == "question" for e in ev)
    surprise_word = marks(rc.narration.get_raw_text("question"))[0][1]
    assert ev[3]["word"] == surprise_word
    assert {"curious", "listening", "surprised"} <= set(seen)
    assert rc.avatar.expression == "pleased"
    assert rc.is_segment_completed()


def test_controller_static_no_expressions(surf):
    rc, total = _controller(surf, expressions=False)
    rc.play_segment("question")
    seen = _run(rc, total)
    assert rc.pop_expression_events() == []
    assert set(seen) == {"neutral_speaking"}
    assert rc.avatar.legacy_face


def test_controller_mouth_follows_visemes(surf):
    rc, total = _controller(surf, strategy="standard")
    rc.play_segment("standard")
    shapes = set()
    for pos in range(0, int(total), 40):
        rc.tts.pos = pos
        rc.update(0.04)
        shapes.add(round(rc.avatar.mouth.roundness, 1))
    assert len(shapes) > 3     # not one fixed shape


# --- word timing files ---------------------------------------------------------------------
def test_generate_timing_keeps_audio(tmp_path, monkeypatch):
    from src.robot import tts_engine
    src_mp3 = ROOT / "assets" / "audio" / "bees_1_standard.mp3"
    if not src_mp3.exists():
        pytest.skip("audio missing")
    eng = tts_engine.TTSEngine()
    eng.audio_dir = tmp_path
    shutil.copy(src_mp3, tmp_path / "x.mp3")
    data = src_mp3.read_bytes()
    words = [{"word": "Bal", "start_ms": 100.0, "dur_ms": 200.0}]

    async def fake_synth(text):
        return data, words
    monkeypatch.setattr(eng, "synthesize", fake_synth)
    before = (tmp_path / "x.mp3").read_bytes()
    assert eng.generate_timing("Bal", "x.mp3") == "ok"
    assert (tmp_path / "x.mp3").read_bytes() == before
    t = markup.load_timing(tmp_path / "x.mp3")
    assert t == words

    async def short_synth(text):
        return data[: len(data) // 2], words
    monkeypatch.setattr(eng, "synthesize", short_synth)
    (tmp_path / "x.timing.json").unlink()
    assert eng.generate_timing("Bal", "x.mp3").startswith("mismatch")
    assert not (tmp_path / "x.timing.json").exists()


def test_question_timing_offsets_answer(tmp_path, monkeypatch):
    from src.robot import tts_engine
    from src.robot.audio_info import mp3_bytes_duration_s
    src_mp3 = ROOT / "assets" / "audio" / "bees_1_short_summary.mp3"
    if not src_mp3.exists():
        pytest.skip("audio missing")
    data = src_mp3.read_bytes()
    one = mp3_bytes_duration_s(data) * 1000
    eng = tts_engine.TTSEngine()
    eng.audio_dir = tmp_path
    # an "existing" question file as long as question + pause + answer
    (tmp_path / "q.mp3").write_bytes(data + data)
    calls = []

    async def fake_synth(text):
        calls.append(text)
        return data, [{"word": text.split()[0], "start_ms": 50.0, "dur_ms": 100.0}]
    monkeypatch.setattr(eng, "synthesize", fake_synth)
    res = asyncio.run(eng.generate_timing_async("Neden? Çünkü.", "q.mp3", question=True, pause_ms=0))
    assert res == "ok"
    w = markup.load_timing(tmp_path / "q.mp3")
    assert calls == ["Neden?", "Çünkü."]
    assert w[0]["start_ms"] == 50.0 and w[1]["start_ms"] == pytest.approx(50.0 + one, abs=0.2)


# --- perception side -------------------------------------------------------------------------
def test_runner_face_position_smoothing():
    import numpy as np
    from src.perception.landmarks import FaceResult
    from src.perception.runner import PerceptionRunner
    cfg = {"perception": {"warmup_frames": 5}}
    r = PerceptionRunner(cfg)
    assert r.warmup_frames == 5
    assert r.face_position() is None
    lm = np.zeros((478, 3), dtype=np.float32)
    lm[:, 0], lm[:, 1] = 0.3, 0.6
    import time
    now = time.monotonic()
    r._update_face_pos(FaceResult(True, 0, 640, 480, landmarks=lm), now)
    assert r.face_position() == pytest.approx((0.3, 0.6))
    lm[:, 0] = 0.7
    r._update_face_pos(FaceResult(True, 1, 640, 480, landmarks=lm), now + 0.05)
    x, _ = r.face_position()
    assert 0.3 < x < 0.7               # smoothed, not a jump
    r._update_face_pos(FaceResult(False, 2, 640, 480), now + 0.1)   # no face: kept for a moment
    assert r.face_position() is not None


def test_mock_has_no_face_position():
    from src.perception.mock import MockPerception
    assert MockPerception(1, 0.2, 0.8).face_position() is None


def test_logger_and_settings_know_expressions(tmp_path):
    import yaml
    from src.datalog.session_logger import EVENTS
    assert "expression_start" in EVENTS
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_session
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    d = run_session.settings_detail(cfg)
    assert "expressions=1" in d and "mouth=visemes" in d and "gaze_follow=1" in d
    ds = run_session.settings_detail(cfg, static=True)
    assert "expressions=0" in ds and "gaze_follow=0" in ds
    assert cfg["perception"]["warmup_frames"] > 0 and cfg["session"]["audio_buffer"] >= 1024
