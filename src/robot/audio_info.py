"""MP3 duration without extra packages (no ffmpeg, no mutagen): walks the MPEG frame
headers and adds up their samples. Used by scripts/estimate_latency.py and by
scripts/generate_audio.py to check that timing files match the audio."""

from __future__ import annotations

from pathlib import Path

# bitrate tables (kbit/s), index 1..14
_BR_V1_L3 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
_BR_V2_L3 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]
_SR = {3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000]}  # by version id


def _skip_id3(data: bytes) -> int:
    if data[:3] == b"ID3" and len(data) >= 10:
        size = (data[6] << 21) | (data[7] << 14) | (data[8] << 7) | data[9]
        return 10 + size
    return 0


def mp3_duration_s(path: str | Path) -> float:
    """Duration of an MPEG-1/2/2.5 Layer III file in seconds (Xing/Info frames skipped)."""
    return mp3_bytes_duration_s(Path(path).read_bytes())


def mp3_bytes_duration_s(data: bytes) -> float:
    """mp3_duration_s for mp3 data in memory."""
    i, n = _skip_id3(data), len(data)
    samples, rate, first = 0, None, True
    while i + 4 <= n:
        b1, b2, b3 = data[i + 1], data[i + 2], data[i + 3]
        if data[i] != 0xFF or (b1 & 0xE0) != 0xE0:
            i += 1
            continue
        ver, layer = (b1 >> 3) & 3, (b1 >> 1) & 3
        br_i, sr_i, pad = (b2 >> 4) & 15, (b2 >> 2) & 3, (b2 >> 1) & 1
        if ver == 1 or layer != 1 or br_i in (0, 15) or sr_i == 3:   # reserved / not layer III
            i += 1
            continue
        sr = _SR[ver][sr_i]
        br = (_BR_V1_L3 if ver == 3 else _BR_V2_L3)[br_i] * 1000
        spf = 1152 if ver == 3 else 576
        length = (spf // 8) * br // sr + pad
        if length < 4:
            i += 1
            continue
        frame = data[i:i + length]
        if first and (b"Xing" in frame[:64] or b"Info" in frame[:64]):
            first = False                        # VBR/encoder info frame, no audio
            i += length
            continue
        first = False
        samples += spf
        rate = sr
        i += length
    return samples / rate if rate else 0.0
