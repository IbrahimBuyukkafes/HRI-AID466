"""Mouth shapes from Turkish letters (visemes) and from the audio.

Turkish is written as it is spoken, so each letter maps to a mouth shape:
  a              A  wide open
  e, i, ı        E  spread, half open
  o, ö, u, ü     O  rounded
  m, b, p        M  closed
  f, v           F  lower lip against the teeth
  other consonants  C  half open
A shape is (width px, height px, roundness 0-1, teeth 0/1), drawn by
RobotAvatar.draw_mouth_shape(). The height is scaled by the loudness (RMS) of the audio
at that moment; between words the mouth closes (REST).

Timing: with a timing file (edge-tts WordBoundary, scripts/generate_audio.py) each word
is split over its letters (vowels weighted VOWEL_WEIGHT, they last longer) and the shape
follows the letter. Without it, fallback_shape() uses only the audio: loudness for the
opening and the spectral centroid for rounded (low, o/u) versus spread (high, e/i).
"""

from __future__ import annotations

from dataclasses import dataclass

VOWEL_WEIGHT = 1.6


@dataclass(frozen=True)
class MouthShape:
    width: float
    height: float
    roundness: float = 0.0
    teeth: float = 0.0

    def lerp(self, other: "MouthShape", a: float) -> "MouthShape":
        return MouthShape(*(x + (y - x) * a for x, y in zip(
            (self.width, self.height, self.roundness, self.teeth),
            (other.width, other.height, other.roundness, other.teeth))))

    def scaled(self, k: float) -> "MouthShape":
        return MouthShape(self.width, self.height * k, self.roundness, self.teeth)


SHAPES = {
    "A": MouthShape(72, 40, 0.10, 0),
    "E": MouthShape(76, 18, 0.00, 0),
    "O": MouthShape(46, 36, 1.00, 0),
    "M": MouthShape(56, 0, 0.00, 0),
    "F": MouthShape(60, 8, 0.05, 1),
    "C": MouthShape(60, 16, 0.20, 0),
    "REST": MouthShape(54, 0, 0.00, 0),
}

_LETTER = {}
for ch in "a":
    _LETTER[ch] = "A"
for ch in "eiı":
    _LETTER[ch] = "E"
for ch in "oöuü":
    _LETTER[ch] = "O"
for ch in "mbp":
    _LETTER[ch] = "M"
for ch in "fv":
    _LETTER[ch] = "F"
VOWELS = set("aeıioöuü")


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def letter_viseme(ch: str) -> str | None:
    """Viseme name of one letter; None for non-letters."""
    c = tr_lower(ch)
    if not c.isalpha():
        return None
    return _LETTER.get(c, "C")


def word_visemes(word: str) -> list[tuple[str, float]]:
    """[(viseme, weight)] for the letters of a word (punctuation dropped)."""
    out = []
    for ch in tr_lower(word):
        v = letter_viseme(ch)
        if v is not None:
            out.append((v, VOWEL_WEIGHT if ch in VOWELS else 1.0))
    return out


def viseme_at(word: str, frac: float) -> str:
    """Viseme at a fraction 0-1 of the word's duration."""
    vs = word_visemes(word)
    if not vs:
        return "REST"
    total = sum(w for _, w in vs)
    pos = max(0.0, min(0.999999, frac)) * total
    acc = 0.0
    for v, w in vs:
        acc += w
        if pos < acc:
            return v
    return vs[-1][0]


def loudness_scale(rms: float) -> float:
    """Height factor from the normalized loudness (0-1)."""
    return max(0.35, min(1.15, 0.45 + 0.75 * rms))


def fallback_shape(rms: float, roundness: float) -> MouthShape:
    """Audio-only shape: opening from loudness, rounded vs spread from the spectral
    centroid (roundness 1 = low centroid = o/u, 0 = high = e/i)."""
    if rms <= 0.0:
        return SHAPES["REST"]
    spread = SHAPES["E"].lerp(SHAPES["A"], 0.5)
    base = spread.lerp(SHAPES["O"], max(0.0, min(1.0, roundness)))
    return MouthShape(base.width, (8 + 34 * min(1.0, rms)), base.roundness, 0)


class VisemeTrack:
    """Mouth shape over time for one audio file, from word boundaries."""

    def __init__(self, boundaries: list[dict]):
        self.words = sorted(boundaries, key=lambda b: b["start_ms"])
        self._i = 0

    def shape_at(self, pos_ms: float, rms: float) -> MouthShape:
        ws = self.words
        if not ws:
            return SHAPES["REST"]
        if self._i >= len(ws) or ws[self._i]["start_ms"] > pos_ms:
            self._i = 0                       # seek backwards (rare): search from the start
        while self._i + 1 < len(ws) and ws[self._i + 1]["start_ms"] <= pos_ms:
            self._i += 1
        w = ws[self._i]
        if not (w["start_ms"] <= pos_ms < w["start_ms"] + w["dur_ms"]):
            return SHAPES["REST"]             # between words: closed
        frac = (pos_ms - w["start_ms"]) / max(1.0, w["dur_ms"])
        return SHAPES[viseme_at(w["word"], frac)].scaled(loudness_scale(rms))
