"""
Speech to text through a Whisper API (Groq by default, or any OpenAI-compatible endpoint).
With STT_OWN_BASE_URL set, your own Whisper server goes first and that API is the backup.

Whisper normally tidies speech up. Priming it with a hesitant prompt keeps "um" and "euh" in the
transcript, and the prompt only reaches the first 30 s window, so takes are sent in shorter chunks.
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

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
OWN_ATTEMPTS = 2  # the backup is ready, so do not wait long for a computer that is switched off

logger = logging.getLogger(__name__)


class TranscriptionError(RuntimeError):
    """The message is shown to the speaker."""


@dataclass(frozen=True)
class Service:
    name: str
    base_url: str
    api_key: str
    model: str
    attempts: int = ATTEMPTS
    connect_timeout: float = 120
    proxy: Optional[str] = None


def services() -> List[Service]:
    """In the order they are tried."""
    found = []
    if settings.stt_own_base_url:
        found.append(Service("own server", settings.stt_own_base_url, settings.stt_own_api_key or "", settings.stt_own_model,
                             OWN_ATTEMPTS, 6, settings.stt_own_proxy))
    if settings.stt_api_key:
        found.append(Service("transcription service", settings.stt_base_url, settings.stt_api_key, settings.stt_model))
    return found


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


async def _request(client: httpx.AsyncClient, service: Service, wav: bytes, language: str, prompt: str) -> Dict[str, Any]:
    data = {
        "model": service.model, "response_format": "verbose_json", "temperature": "0",
        "timestamp_granularities[]": ["word", "segment"],
    }
    if language != "auto":
        data["language"] = language
    if prompt:
        data["prompt"] = prompt
    for attempt in range(service.attempts):
        last = attempt == service.attempts - 1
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
    available = services()
    if not available:
        raise TranscriptionError("Transcription is not set up yet: the site owner needs to add STT_API_KEY.")
    chunks = audio.split_at_pauses(pcm)
    if not chunks:
        raise TranscriptionError("No speech was heard. Check that the right microphone is selected.")
    for service in available:
        try:
            words, spoken = await _transcribe(service, chunks, language)
            logger.info(f"Transcribed by the {service.name} ({service.model})")
            return Transcript(audio.fit_to_sound(words, audio.levels(pcm)), spoken)
        except TranscriptionError as e:
            if service is available[-1]:
                raise
            logger.warning(f"The {service.name} failed, using the next one: {e}")
    raise AssertionError("unreachable")


async def _transcribe(service: Service, chunks: List[Tuple[float, np.ndarray]], language: str) -> Tuple[List[dict], str]:
    async with httpx.AsyncClient(
        base_url=service.base_url, headers={"Authorization": f"Bearer {service.api_key}"},
        timeout=httpx.Timeout(120, connect=service.connect_timeout), proxy=service.proxy,
    ) as client:
        if language == "auto":  # no prompt here: it is written in one language and would bias the answer
            detected = await _request(client, service, audio.to_wav(chunks[0][1]), "auto", "")
            language = normalise(detected.get("language"))
        gate = asyncio.Semaphore(PARALLEL)

        async def one(start: float, samples: np.ndarray) -> List[dict]:
            async with gate:
                return _words(await _request(client, service, audio.to_wav(samples), language, VERBATIM_PROMPTS[language]), start)

        parts = await asyncio.gather(*(one(*c) for c in chunks))
    return [w for part in parts for w in part], language
