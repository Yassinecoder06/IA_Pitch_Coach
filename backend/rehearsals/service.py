"""Takes: store the recording, transcribe and analyse it, report, and the coach's feedback."""

from __future__ import annotations

import asyncio
import logging
import subprocess
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sqlalchemy import delete, select, update
from sqlalchemy.orm import selectinload

from backend.analysis.feedback import Feedback, verified
from backend.analysis.report import analyse_take
from backend.analysis.timing import join_words
from backend.config.settings import settings
from backend.db import database
from backend.db.models import Profile, Rehearsal, RehearsalSlideSegment, iso
from backend.db.types import utcnow
from backend.decks.repository import deck_repository
from backend.voice import audio
from backend.voice.transcribe import TranscriptionError, transcribe

logger = logging.getLogger(__name__)

_running: Dict[str, asyncio.Task] = {}
_slots = asyncio.Semaphore(2)  # pitch tracking keeps a CPU core busy


def recordings_dir() -> Path:
    path = Path(settings.data_dir) / "recordings"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _store_audio(rehearsal_id: str, pcm: np.ndarray) -> str:
    out = recordings_dir() / f"{rehearsal_id}.m4a"  # AAC plays in every browser, older iPhones included
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "wav", "-i", "pipe:0", "-c:a", "aac", "-b:a", "48k", "-movflags", "+faststart", str(out)],
        input=audio.to_wav(pcm), check=True, timeout=180,
    )
    return out.name


def summary_dict(r: Rehearsal) -> Dict[str, Any]:
    return {
        "id": r.id,
        "deck_id": r.deck_id,
        "title": r.title,
        "status": r.status,
        "progress": r.progress,
        "target_seconds": r.target_seconds,
        "duration_sec": r.duration_sec,
        "overall_score": r.overall_score,
        "scores": r.scores_json,
        "cue_ids": [c["id"] for c in (r.cues_json or [])],
        "error": r.error,
        "language": r.language,
        "created_at": iso(r.created_at),
        "completed_at": iso(r.completed_at),
    }


def full_dict(r: Rehearsal) -> Dict[str, Any]:
    return {
        **summary_dict(r),
        "transcript": r.transcript,
        "words": r.words_json or [],
        "analysis": r.metrics_json,
        "cues": r.cues_json or [],
        "feedback": r.judge_json,
        "segments": [
            {"slide_idx": s.slide_idx, "start": s.start_sec, "end": s.end_sec, "stats": s.metrics_json}
            for s in r.segments
        ],
        "has_audio": bool(r.audio_path),
    }


class RehearsalService:
    @staticmethod
    def with_segments():
        return select(Rehearsal).options(selectinload(Rehearsal.segments))

    async def _get(self, s, rehearsal_id: str, profile_id: str) -> Optional[Rehearsal]:
        return (await s.execute(
            self.with_segments().where(Rehearsal.id == rehearsal_id, Rehearsal.profile_id == profile_id)
        )).scalar_one_or_none()

    async def submit(
        self, profile: Profile, title: str, recording: bytes, deck_id: Optional[str], target_seconds: Optional[int],
        slide_events: Sequence[dict], language: str, hot_seat_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Stores a finished recording and analyses it in the background.
        Raises LookupError (no such deck) or BadAudio."""
        if deck_id and not await deck_repository.get(deck_id, profile.id):
            raise LookupError("Deck not found")
        pcm = await asyncio.to_thread(audio.decode, recording, settings.max_take_minutes * 60)
        duration = len(pcm) / audio.SR
        async with database.session() as s:
            r = Rehearsal(
                profile_id=profile.id, title=title, deck_id=deck_id, target_seconds=target_seconds, status="processing",
                progress="saving", duration_sec=round(duration, 1), language=language, hot_seat_id=hot_seat_id,
                sensors_json={"slide_events": list(slide_events)},
            )
            s.add(r)
            await s.flush()
            out = summary_dict(r)
        # Saved before transcription, so an outage never costs the speaker their take.
        try:
            await self.set_fields(r.id, audio_path=await asyncio.to_thread(_store_audio, r.id, pcm))
        except Exception:  # a full disk: the browser still has the recording, so do not leave a take that never finishes
            await self.delete(r.id, profile.id)
            raise
        self._start(r.id, profile.id, pcm)
        return out

    def _start(self, rehearsal_id: str, profile_id: str, pcm: Optional[np.ndarray]) -> None:
        task = asyncio.create_task(self._process(rehearsal_id, profile_id, pcm))
        _running[rehearsal_id] = task  # keeps a reference: the loop holds tasks weakly
        task.add_done_callback(lambda _: _running.pop(rehearsal_id, None))

    async def retry(self, rehearsal_id: str, profile_id: str) -> bool:
        """Analyses a failed take again from its saved recording."""
        async with database.session() as s:
            changed = (await s.execute(
                update(Rehearsal).where(
                    Rehearsal.id == rehearsal_id, Rehearsal.profile_id == profile_id,
                    Rehearsal.status == "failed", Rehearsal.audio_path.is_not(None),
                ).values(status="processing", progress="saving", error=None)
            )).rowcount
        if not changed:
            return False
        self._start(rehearsal_id, profile_id, None)
        return True

    async def fail_interrupted(self) -> None:
        """At startup: takes that were being analysed when the server stopped."""
        async with database.session() as s:
            await s.execute(update(Rehearsal).where(Rehearsal.status.in_(("processing", "recording"))).values(
                status="failed", progress=None, error="The server restarted during the analysis. Try again."))

    async def list(self, profile_id: str, deck_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        async with database.session() as s:
            q = select(Rehearsal).where(Rehearsal.profile_id == profile_id, Rehearsal.hot_seat_id.is_(None))
            if deck_id:
                q = q.where(Rehearsal.deck_id == deck_id)
            rows = (await s.execute(q.order_by(Rehearsal.created_at.desc()).limit(limit))).scalars()
            return [summary_dict(r) for r in rows]

    async def get(self, rehearsal_id: str, profile_id: str) -> Optional[Dict[str, Any]]:
        async with database.session() as s:
            r = await self._get(s, rehearsal_id, profile_id)
            return full_dict(r) if r else None

    async def audio_path(self, rehearsal_id: str, profile_id: str) -> Optional[Path]:
        async with database.session() as s:
            r = await self._get(s, rehearsal_id, profile_id)
            return recordings_dir() / r.audio_path if r and r.audio_path else None

    async def delete(self, rehearsal_id: str, profile_id: str) -> bool:
        async with database.session() as s:
            r = await self._get(s, rehearsal_id, profile_id)
            if not r:
                return False
            if r.audio_path:
                (recordings_dir() / r.audio_path).unlink(missing_ok=True)
            await s.delete(r)
            return True

    async def set_fields(self, rehearsal_id: str, **fields: Any) -> None:
        async with database.session() as s:
            r = await s.get(Rehearsal, rehearsal_id)
            if r:
                for k, v in fields.items():
                    setattr(r, k, v)

    async def _process(self, rehearsal_id: str, profile_id: str, pcm: Optional[np.ndarray]) -> None:
        try:
            async with _slots:
                await self._analyse(rehearsal_id, profile_id, pcm)
        except Exception as e:
            known = isinstance(e, TranscriptionError)
            if known:
                logger.warning(f"Take {rehearsal_id}: {e}")
            else:
                logger.exception(f"Take {rehearsal_id}: analysis failed")
            message = str(e) if known else "Something broke while analysing this take. Try again."
            await self.set_fields(rehearsal_id, status="failed", progress=None, error=message)

    async def _analyse(self, rehearsal_id: str, profile_id: str, pcm: Optional[np.ndarray]) -> None:
        async with database.session() as s:
            r = await self._get(s, rehearsal_id, profile_id)
            if not r:
                return  # deleted while it was queued
            profile = await s.get(Profile, profile_id)
        if pcm is None:
            path = recordings_dir() / r.audio_path
            pcm = await asyncio.to_thread(lambda: audio.decode(path.read_bytes(), settings.max_take_minutes * 60))
        deck = await deck_repository.get(r.deck_id, profile_id) if r.deck_id else None

        await self.set_fields(rehearsal_id, progress="transcribing")
        transcript = await transcribe(pcm, r.language or "en")
        await self.set_fields(rehearsal_id, progress="measuring")
        analysis = await asyncio.to_thread(
            analyse_take, transcript.words, audio.to_wav(pcm), r.duration_sec or 0.0, (r.sensors_json or {}).get("slide_events") or [],
            deck["slides"] if deck else [], r.target_seconds, transcript.language,
        )

        async with database.session() as s:
            r = await self._get(s, rehearsal_id, profile_id)
            if not r:
                return
            await s.execute(delete(RehearsalSlideSegment).where(RehearsalSlideSegment.rehearsal_id == rehearsal_id))
            for seg in analysis["segments"]:
                s.add(RehearsalSlideSegment(rehearsal_id=rehearsal_id, slide_idx=seg["slide_idx"],
                                            start_sec=seg["start"], end_sec=seg["end"], metrics_json=seg["stats"]))
            r.words_json, r.transcript, r.language = transcript.words, join_words(transcript.words), transcript.language
            r.metrics_json = {k: v for k, v in analysis.items() if k not in ("cues", "segments")}
            r.cues_json = analysis["cues"]
            r.scores_json = {**analysis["scores"], "delivery": analysis["delivery_score"], "content": None}
            r.overall_score = analysis["delivery_score"]
            r.status, r.progress, r.error, r.completed_at = "done", None, None, utcnow()
            if profile and not profile.keep_recordings and r.audio_path:
                await s.flush()  # the report is safely written before its audio goes, and both show up together
                (recordings_dir() / r.audio_path).unlink(missing_ok=True)
                r.audio_path = None

    async def save_feedback(self, rehearsal_id: str, profile_id: str, feedback: Feedback, source: str) -> Optional[Dict[str, Any]]:
        """Stores the coach's feedback; its content score joins the measured delivery score."""
        current = await self.get(rehearsal_id, profile_id)
        if not current or current["status"] != "done":
            return None
        stored = {**verified(feedback, current), "source": source, "created_at": iso(utcnow())}
        content = feedback.scorecard.content
        async with database.session() as s:
            r = await self._get(s, rehearsal_id, profile_id)
            if not r:
                return None
            r.judge_json = stored
            r.scores_json = {**(r.scores_json or {}), "content": content}
            r.overall_score = round(mean(v for v in (r.scores_json.get("delivery"), content) if v is not None), 1)
        return await self.get(rehearsal_id, profile_id)


rehearsal_service = RehearsalService()
