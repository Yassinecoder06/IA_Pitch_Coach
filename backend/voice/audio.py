"""Recorded audio: decoding whatever the browser sent, loudness, and where to cut long takes."""

from __future__ import annotations

import io
import subprocess
import wave
from typing import List, Tuple

import numpy as np

SR = 16000
FRAME = SR // 50  # 20 ms
MAX_CHUNK_S = 28.0  # Whisper reads 30 s windows, and its prompt only steers the first one
MIN_CHUNK_S = 14.0
EDGE_S = 0.15
HIDDEN_PAUSE = 15  # frames (0.3 s): shorter gaps are part of a word, such as before the "t" in "hotel"


class BadAudio(ValueError):
    pass


def decode(data: bytes, max_seconds: float) -> np.ndarray:
    """Any browser recording (WebM, MP4, Ogg, WAV) to 16 kHz mono PCM16, cut at max_seconds.
    A playlist posing as a recording must not make ffmpeg open other files or addresses, hence the whitelist."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-protocol_whitelist", "pipe", "-i", "pipe:0", "-t", str(max_seconds), "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"],
            input=data, capture_output=True, timeout=180,
        )
    except subprocess.TimeoutExpired as e:
        raise BadAudio("The recording took too long to read.") from e
    if not out.stdout:
        raise BadAudio("The recording could not be read. Record it again.")
    return np.frombuffer(out.stdout[: len(out.stdout) // 2 * 2], dtype="<i2")


def to_wav(pcm: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.astype("<i2").tobytes())
    return buf.getvalue()


def levels(pcm: np.ndarray) -> np.ndarray:
    """dBFS per 20 ms frame."""
    n = len(pcm) // FRAME
    frames = pcm[: n * FRAME].reshape(n, FRAME).astype(np.float32) / 32768
    return 20 * np.log10(np.maximum(np.sqrt((frames ** 2).mean(axis=1)), 1e-6))


def speech_threshold(db: np.ndarray) -> float:
    """Speech/silence boundary: 10 dB over the noise floor, clamped to [-50, -35] dBFS."""
    floor = float(np.percentile(db, 10)) if len(db) else -60.0
    return min(-35.0, max(-50.0, floor + 10.0))


def split_at_pauses(pcm: np.ndarray) -> List[Tuple[float, np.ndarray]]:
    """[(start in seconds, samples)]: chunks cut at the quietest moment, without the silence at their edges
    (Whisper invents phrases such as "Thanks for watching" in trailing silence)."""
    db = levels(pcm)
    loud = db >= speech_threshold(db)
    smooth = np.convolve(db, np.ones(15) / 15, mode="same") if len(db) >= 15 else db
    chunks, start = [], 0
    while start < len(db):
        end = len(db)
        if end - start > MAX_CHUNK_S * 50:
            lo, hi = start + int(MIN_CHUNK_S * 50), start + int(MAX_CHUNK_S * 50)
            end = lo + int(np.argmin(smooth[lo:hi]))
        voiced = np.flatnonzero(loud[start:end])
        if len(voiced) >= 10:  # 0.2 s of sound: anything less is a click
            a = max(start, start + int(voiced[0]) - int(EDGE_S * 50))
            b = min(end, start + int(voiced[-1]) + 1 + int(EDGE_S * 50))
            chunks.append((a / 50, pcm[a * FRAME:b * FRAME]))
        start = end
    return chunks


def fit_to_sound(words: List[dict], db: np.ndarray) -> List[dict]:
    """Drops words the model placed in silence, trims the others to where they are heard (the API stretches words over
    the pauses next to them, which would hide those pauses), and stores each word's level ("db")."""
    threshold = speech_threshold(db)
    kept = []
    for w in words:
        first = int(w["start"] * 50)
        span = db[first: max(first + 1, int(np.ceil(w["end"] * 50)))]
        loud = np.flatnonzero(span >= threshold)
        if not len(loud):
            continue
        # The word is the longest stretch of sound without a pause inside it.
        run = max(np.split(loud, np.flatnonzero(np.diff(loud) > HIDDEN_PAUSE) + 1), key=len)
        a, b = int(run[0]), int(run[-1]) + 1
        kept.append({**w, "start": round(max(w["start"], (first + a) / 50), 3), "end": round(min(w["end"], (first + b) / 50), 3),
                     "db": round(float(np.percentile(span[a:b], 80)), 1)})
    return kept
