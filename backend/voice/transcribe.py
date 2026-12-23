"""
Speech to text through a Whisper API (Groq by default, or any OpenAI-compatible endpoint).

Whisper normally tidies speech up. Priming it with a hesitant prompt keeps "um" and "euh" in the
transcript, and the prompt only reaches the first 30 s window, so takes are sent in shorter chunks.
"""

from __future__ import annotations

import asyncio
import difflib
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List

import httpx
import numpy as np

from backend.analysis.lang import normalise
from backend.config.settings import settings
from backend.voice import audio

VERBATIM_PROMPTS = {
    "en": "Umm, so, uh, let me think, like, hmm... Okay, here's, um, what I'm, like, thinking.",
    "fr": "Euh, alors, bon, ben, en fait... Du coup, voilà, euh, ce que je, genre, pense.",
}
PARALLEL = 3
ATTEMPTS = 6


class TranscriptionError(RuntimeError):
    """The message is shown to the speaker."""


@dataclass
class Transcript:
    words: List[Dict[str, Any]]  # {"w", "start", "end", "prob", "db"}
    language: str


def _norm(token: str) -> str:
    return re.sub(r"[^\w']", "", token.lower())


def punctuate(words: List[dict], text: str) -> List[dict]:
    """The API's word list has no punctuation; pauses and fillers need it, so copy it from the full text."""
    tokens = text.split()
    ours, theirs = [_norm(w["w"]) for w in words], [_norm(t) for t in tokens]
    out = [dict(w) for w in words]
    for a, b, size in difflib.SequenceMatcher(None, ours, theirs, autojunk=False).get_matching_blocks():
        for k in range(size):
            if ours[a + k]:
                out[a + k]["w"] = tokens[b + k]
    return out


async def _request(client: httpx.AsyncClient, wav: bytes, language: str, prompt: str) -> Dict[str, Any]:
    data = {
        "model": settings.stt_model, "response_format": "verbose_json", "temperature": "0",
        "timestamp_granularities[]": ["word", "segment"],
    }
    if language != "auto":
        data["language"] = language
    if prompt:
        data["prompt"] = prompt
    for attempt in range(ATTEMPTS):
        last = attempt == ATTEMPTS - 1
        try:
            res = await client.post("/audio/transcriptions", data=data, files={"file": ("take.wav", wav, "audio/wav")})
        except httpx.TransportError as e:
            if last:
                raise TranscriptionError("The transcription service could not be reached. Try again in a minute.") from e
            await asyncio.sleep(2 ** attempt)
            continue
        if res.status_code == 200:
            return res.json()
        if res.status_code in (401, 403):
            raise TranscriptionError("The transcription key (STT_API_KEY) was refused. The site owner needs to fix it.")
        if last or (res.status_code != 429 and res.status_code < 500):
            raise TranscriptionError(f"The transcription service answered with an error ({res.status_code}). Try again in a minute.")
        try:
            wait = float(res.headers.get("retry-after", ""))
        except ValueError:
            wait = 2 ** attempt
        await asyncio.sleep(min(60.0, wait))
    raise AssertionError("unreachable")


def _words(body: Dict[str, Any], offset: float) -> List[dict]:
    segments = body.get("segments") or []

    def confidence(t: float) -> float:
        # The API scores segments, not words.
        seg = next((s for s in segments if s["start"] <= t <= s["end"]), None)
        return round(math.exp(min(0.0, seg.get("avg_logprob", 0.0))), 3) if seg else 1.0

    words = [
        {"w": w["word"].strip(), "start": w["start"], "end": w["end"], "prob": confidence((w["start"] + w["end"]) / 2)}
        for w in body.get("words") or [] if w["word"].strip()
    ]
    return [{**w, "start": round(w["start"] + offset, 3), "end": round(w["end"] + offset, 3)}
            for w in punctuate(words, body.get("text") or "")]


async def transcribe(pcm: np.ndarray, language: str) -> Transcript:
    """`language` is "en", "fr" or "auto" (detected from the first chunk)."""
    if not settings.stt_api_key:
        raise TranscriptionError("Transcription is not set up yet: the site owner needs to add STT_API_KEY.")
    chunks = audio.split_at_pauses(pcm)
    if not chunks:
        raise TranscriptionError("No speech was heard. Check that the right microphone is selected.")
    async with httpx.AsyncClient(
        base_url=settings.stt_base_url, headers={"Authorization": f"Bearer {settings.stt_api_key}"}, timeout=120,
    ) as client:
        if language == "auto":  # no prompt here: it is written in one language and would bias the answer
            detected = await _request(client, audio.to_wav(chunks[0][1]), "auto", "")
            language = normalise(detected.get("language"))
        gate = asyncio.Semaphore(PARALLEL)

        async def one(start: float, samples: np.ndarray) -> List[dict]:
            async with gate:
                return _words(await _request(client, audio.to_wav(samples), language, VERBATIM_PROMPTS[language]), start)

        parts = await asyncio.gather(*(one(*c) for c in chunks))
    words = audio.fit_to_sound([w for part in parts for w in part], audio.levels(pcm))
    return Transcript(words, language)
