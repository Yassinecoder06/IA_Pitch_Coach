"""Investor hot seats: read the questions, send a round of answers, delete."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend.api.deps import get_account, get_profile_id
from backend.api.routers.rehearsals import SlideEvent, parse_info, read_recording
from backend.db.models import Profile
from backend.rehearsals.hot_seat import MAX_QUESTIONS, MAX_SECONDS, MIN_SECONDS, hot_seat_service
from backend.voice.audio import BadAudio

router = APIRouter(prefix="/api/hot-seats", tags=["hot seats"])


class RoundInfo(BaseModel):
    seconds: int = Field(ge=MIN_SECONDS, le=MAX_SECONDS)
    # When each question appeared.
    events: List[SlideEvent] = Field(min_length=1, max_length=MAX_QUESTIONS)


@router.get("")
async def list_hot_seats(profile_id: str = Depends(get_profile_id)):
    return {"hot_seats": await hot_seat_service.list(profile_id)}


@router.get("/{seat_id}")
async def get_hot_seat(seat_id: str, profile_id: str = Depends(get_profile_id)):
    seat = await hot_seat_service.get(seat_id, profile_id)
    if not seat:
        raise HTTPException(status_code=404, detail="Hot seat not found")
    return seat


@router.post("/{seat_id}/rounds", status_code=202)
async def answer_hot_seat(
    seat_id: str, audio: UploadFile = File(...), info: str = Form(max_length=10_000), account: Profile = Depends(get_account),
):
    round_info = parse_info(RoundInfo, info)
    data = await read_recording(audio)
    try:
        await hot_seat_service.answer(seat_id, account, data, [e.model_dump() for e in round_info.events], round_info.seconds)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except BadAudio as e:
        raise HTTPException(status_code=415, detail=str(e)) from e
    return {"ok": True}


@router.delete("/{seat_id}")
async def delete_hot_seat(seat_id: str, profile_id: str = Depends(get_profile_id)):
    if not await hot_seat_service.delete(seat_id, profile_id):
        raise HTTPException(status_code=404, detail="Hot seat not found")
    return {"ok": True}
