"""Inline expression marks in the narration texts and the expression schedule of a segment.

content/topics.json may contain marks such as {surprise} right before a word. They are
never spoken: strip_marks() removes them before TTS (scripts/generate_audio.py) and for
display (NarrationManager.get_text), and marks() turns them into word indices of the
spoken text (0-based, counting whitespace-separated words).

The expression schedule depends only on the TEXT (and its audio), never on the
strategy or the condition, so the robot follows the same rules in A and B:
  curious          every sentence that ends with "?" (from its first to its last word)
  listening        the silence after such a sentence, if it lasts >= LISTEN_MIN_MS (the
                   question pause of the "question" variant)
  surprised        each {surprise} mark (SURPRISE_MS from the marked word)
  neutral_speaking the rest of the speech (logged once at the segment start)
  pleased          after the segment has ended (logged by the controller)
Word times come from the <audio>.timing.json written by scripts/generate_audio.py
(edge-tts WordBoundary); without it they are estimated from the character position
and the silences in the audio (lip_sync amplitudes).
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

MARK_RE = re.compile(r"\{(surprise)\}")
KNOWN_MARKS = ("surprise",)
LISTEN_MIN_MS = 1500     # natural sentence pauses after a rhetorical "?" are ~1.1 s; the question pause >= 3 s
SURPRISE_MS = 900


def strip_marks(text: str) -> str:
    """The spoken text: marks removed (no double spaces left)."""
    out = MARK_RE.sub("", text)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def words(text: str) -> list[str]:
    return strip_marks(text).split()


def marks(text: str) -> list[tuple[str, int]]:
    """[(mark, word index)] in order; the index is that of the word right after the mark."""
    out = []
    unknown = re.findall(r"\{([^}]*)\}", text)
    bad = [u for u in unknown if u not in KNOWN_MARKS]
    if bad:
        raise ValueError(f"unknown expression marks {bad} (known: {KNOWN_MARKS})")
    for m in MARK_RE.finditer(text):
        before = strip_marks(text[:m.start()])
        idx = len(before.split()) if before else 0
        out.append((m.group(1), idx))
    return out


def question_sentences(text: str) -> list[tuple[int, int]]:
    """[(first word, last word)] of every sentence ending with '?'."""
    ws = words(text)
    out, start = [], 0
    for i, w in enumerate(ws):
        if w.endswith(("?", ".", "!", "?\"", ".\"")):
            if w.rstrip("\"").endswith("?"):
                out.append((start, i))
            start = i + 1
    return out


# --- word timing ---------------------------------------------------------------------------
def _norm(w: str) -> str:
    w = w.replace("I", "ı").replace("İ", "i").lower()
    return "".join(ch for ch in unicodedata.normalize("NFC", w) if ch.isalpha())


def timing_path(audio_path: str | Path) -> Path:
    p = Path(audio_path)
    return p.with_name(p.stem + ".timing.json")


def load_timing(audio_path: str | Path) -> list[dict] | None:
    """Word boundaries [{word, start_ms, dur_ms}] or None if there is no timing file."""
    p = timing_path(audio_path)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    return data.get("words") or None


def align(tokens: list[str], boundaries: list[dict]) -> list[tuple[float, float] | None]:
    """(start_ms, end_ms) per text token from TTS word boundaries; None where the
    alignment fails. A token may span several boundaries (e.g. 'dalma-batma')."""
    out: list[tuple[float, float] | None] = []
    j = 0
    for tok in tokens:
        target = _norm(tok)
        if not target:
            out.append(None)
            continue
        got, start, end, k = "", None, None, j
        while k < len(boundaries) and len(got) < len(target):
            b = _norm(boundaries[k]["word"])
            if not target.startswith(got + b):
                break
            got += b
            start = boundaries[k]["start_ms"] if start is None else start
            end = boundaries[k]["start_ms"] + boundaries[k]["dur_ms"]
            k += 1
        if got == target and start is not None:
            out.append((float(start), float(end)))
            j = k
        else:
            out.append(None)
    return out


def word_times(text: str, audio_ms: float, boundaries: list[dict] | None,
               silences: list[tuple[float, float]] | None = None) -> list[tuple[float, float]]:
    """(start_ms, end_ms) for every spoken word. From the timing file where possible,
    otherwise spread over the speech in proportion to the characters, skipping the
    given long silences (e.g. the question pause)."""
    toks = words(text)
    aligned = align(toks, boundaries) if boundaries else [None] * len(toks)
    if all(a is not None for a in aligned):
        return aligned  # type: ignore[return-value]
    # proportional estimate on the speech time (audio minus long silences)
    sil = sorted(silences or [])
    speech = [(0.0, audio_ms)]
    for s0, s1 in sil:
        nxt = []
        for a, b in speech:
            if s1 <= a or s0 >= b:
                nxt.append((a, b))
            else:
                if s0 > a:
                    nxt.append((a, s0))
                if s1 < b:
                    nxt.append((s1, b))
        speech = nxt
    lens = [len(t) + 1 for t in toks]
    # the long silences follow the questions (question variant): if their numbers match,
    # each part of the text is spread over its own stretch of speech
    breaks = [last + 1 for _, last in question_sentences(text) if last + 1 < len(toks)]
    if len(speech) == len(breaks) + 1 and breaks:
        parts = list(zip([0] + breaks, breaks + [len(toks)]))
    else:
        parts = [(0, len(toks))]
    est: list[tuple[float, float]] = []
    chunks = speech if len(parts) > 1 else [None]
    for (p0, p1), chunk in zip(parts, chunks):
        segs = [chunk] if chunk is not None else speech
        total = sum(b - a for a, b in segs) or 1.0
        char_total = sum(lens[p0:p1]) or 1

        def at(frac: float, segs=segs, total=total) -> float:
            rem = frac * total
            for a, b in segs:
                if rem <= b - a:
                    return a + rem
                rem -= b - a
            return segs[-1][1] if segs else 0.0

        csum = 0
        for n in lens[p0:p1]:
            est.append((at(csum / char_total), at((csum + n - 1) / char_total)))
            csum += n
    return [a if a is not None else e for a, e in zip(aligned, est)]


# --- schedule ------------------------------------------------------------------------------
@dataclass
class ExpressionEvent:
    kind: str          # curious | listening | surprised
    word: int          # word index where it starts (-1 for listening: after the question)
    start_ms: float
    end_ms: float


def schedule(text: str, audio_ms: float, boundaries: list[dict] | None = None,
             silences: list[tuple[float, float]] | None = None) -> list[ExpressionEvent]:
    """Expression events of one segment (sorted by start)."""
    wt = word_times(text, audio_ms, boundaries, silences)
    ev: list[ExpressionEvent] = []
    for first, last in question_sentences(text):
        if first >= len(wt):
            continue
        ev.append(ExpressionEvent("curious", first, wt[first][0], wt[last][1]))
        q_end = wt[last][1]
        nxt = wt[last + 1][0] if last + 1 < len(wt) else audio_ms
        if nxt - q_end >= LISTEN_MIN_MS:
            ev.append(ExpressionEvent("listening", -1, q_end, nxt))
    for kind, idx in marks(text):
        if idx < len(wt):
            s = wt[idx][0]
            ev.append(ExpressionEvent("surprised", idx, s, s + SURPRISE_MS))
    return sorted(ev, key=lambda e: (e.start_ms, e.kind))
