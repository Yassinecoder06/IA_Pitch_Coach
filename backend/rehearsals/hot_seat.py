"""Investor hot seat: the coach writes questions, the speaker answers them out loud against the clock.

One round of answers is one recording. It goes through the same analysis as a take, with questions where a take has slides.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field
from sqlalchemy import func, select

from backend.analysis.timing import words_in
from backend.db import database
from backend.db.models import HotSeat, Profile, Rehearsal, iso
from backend.db.types import utcnow
from backend.rehearsals.service import full_dict, rehearsal_service

MAX_QUESTIONS = 10
MIN_SECONDS, MAX_SECONDS = 15, 180


class AnswerReview(BaseModel):
    question_number: int = Field(ge=1, description="1-based, as shown by get_hot_seat")
    verdict: Literal["answered", "partly", "dodged"] = Field(description="Did the answer address the question that was asked?")
    feedback: str = Field(max_length=1000, description="One or two sentences: how it landed with an investor, and why")
    better_answer: Optional[str] = Field(default=None, max_length=1500, description=(
        "A stronger answer in the speaker's voice that fits the time limit. Only facts the speaker gave; write [your number] for a missing one"))


class HotSeatReview(BaseModel):
    summary: str = Field(max_length=1500, description="Two or three sentences: the best answer, the weakest one, and what to practise")
    answers: List[AnswerReview] = Field(min_length=1, max_length=MAX_QUESTIONS)


def _round(r: Rehearsal) -> Dict[str, Any]:
    d = full_dict(r)
    answers = []
    for seg in d["segments"]:
        words = words_in(d["words"], seg["start"], seg["end"])
        st = seg["stats"]
        answers.append({
            "question_number": seg["slide_idx"] + 1, "start": seg["start"], "said": st["text"], "seconds": st["duration"],
            "started_after": round(max(0.0, words[0]["start"] - seg["start"]), 1) if words else None,
            "wpm": st["wpm"] if words else None, "fillers": st["fillers"],
        })
    return {**{k: d[k] for k in ("id", "status", "error", "has_audio", "created_at")}, "answers": answers, "review": d["feedback"]}


class HotSeatService:
    async def create(self, profile_id: str, title: str, questions: Sequence[str], seconds: int, source: str) -> str:
        async with database.session() as s:
            seat = HotSeat(profile_id=profile_id, title=title, seconds=seconds, questions_json=list(questions), source=source)
            s.add(seat)
            await s.flush()
            return seat.id

    async def list(self, profile_id: str) -> List[Dict[str, Any]]:
        rounds = select(func.count()).where(Rehearsal.hot_seat_id == HotSeat.id).scalar_subquery()
        async with database.session() as s:
            rows = await s.execute(
                select(HotSeat, rounds).where(HotSeat.profile_id == profile_id).order_by(HotSeat.created_at.desc()).limit(50))
            return [{"id": h.id, "title": h.title, "seconds": h.seconds, "questions": len(h.questions_json), "rounds": n,
                     "created_at": iso(h.created_at)} for h, n in rows]

    async def get(self, seat_id: str, profile_id: str) -> Optional[Dict[str, Any]]:
        """The questions, and every round of answers, newest first."""
        async with database.session() as s:
            seat = await s.get(HotSeat, seat_id)
            if not seat or seat.profile_id != profile_id:
                return None
            rounds = (await s.execute(rehearsal_service.with_segments().where(Rehearsal.hot_seat_id == seat_id)
                                      .order_by(Rehearsal.created_at.desc()))).scalars().all()
            return {"id": seat.id, "title": seat.title, "seconds": seat.seconds, "questions": seat.questions_json,
                    "source": seat.source, "created_at": iso(seat.created_at), "rounds": [_round(r) for r in rounds]}

    async def latest_answered(self, profile_id: str) -> Optional[str]:
        async with database.session() as s:
            return (await s.execute(
                select(Rehearsal.hot_seat_id).where(Rehearsal.profile_id == profile_id, Rehearsal.hot_seat_id.is_not(None))
                .order_by(Rehearsal.created_at.desc()).limit(1))).scalar_one_or_none()

    async def answer(self, seat_id: str, profile: Profile, recording: bytes, events: Sequence[dict], seconds: int) -> None:
        """Stores a round of answers. Raises LookupError or BadAudio."""
        async with database.session() as s:
            seat = await s.get(HotSeat, seat_id)
            if not seat or seat.profile_id != profile.id:
                raise LookupError("Hot seat not found")
            title, asked = seat.title, len(seat.questions_json)
            seat.seconds = seconds  # the speaker may have changed it for this round
        events = [e for e in events if e["index"] < asked]
        await rehearsal_service.submit(profile, title, recording, None, None, events, profile.language, hot_seat_id=seat_id)

    async def save_review(self, seat_id: str, profile_id: str, review: HotSeatReview, source: str) -> Optional[int]:
        """Saves the review on the newest round. Returns how many answers it covers; None without a finished round."""
        seat = await self.get(seat_id, profile_id)
        done = next((r for r in (seat or {}).get("rounds", []) if r["status"] == "done"), None)
        if not done:
            return None
        asked = {a["question_number"] for a in done["answers"]}
        answers = [a for a in review.model_dump()["answers"] if a["question_number"] in asked]
        stored = {"summary": review.summary, "answers": answers, "source": source, "created_at": iso(utcnow())}
        await rehearsal_service.set_fields(done["id"], judge_json=stored)
        return len(answers)

    async def delete(self, seat_id: str, profile_id: str) -> bool:
        seat = await self.get(seat_id, profile_id)
        if not seat:
            return False
        for r in seat["rounds"]:
            await rehearsal_service.delete(r["id"], profile_id)
        async with database.session() as s:
            await s.delete(await s.get(HotSeat, seat_id))
        return True


hot_seat_service = HotSeatService()
