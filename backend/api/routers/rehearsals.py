"""Takes: upload a recording, read its report, replay it, compare two, and set goals."""

from __future__ import annotations

from typing import List, Literal, Optional, TypeVar

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

from backend.api.deps import get_account, get_profile_id
from backend.db.models import Profile
from backend.rehearsals import privacy
from backend.rehearsals.compare import compare
from backend.rehearsals.goals import GOAL_METRICS, OPS, goal_service
from backend.rehearsals.service import rehearsal_service
from backend.voice.audio import BadAudio

router = APIRouter(prefix="/api/rehearsals", tags=["rehearsals"])


MAX_UPLOAD_BYTES = 60 * 1024 * 1024
Info = TypeVar("Info", bound=BaseModel)


class SlideEvent(BaseModel):
    index: int = Field(ge=0, le=500)
    t: float = Field(ge=0)


class TakeInfo(BaseModel):
    title: str = Field(default="Take", min_length=1, max_length=200)
    deck_id: Optional[str] = None
    target_seconds: Optional[int] = Field(default=None, ge=10, le=3600)
    language: Optional[Literal["en", "fr", "auto"]] = None  # None: the choice in Settings
    slide_events: List[SlideEvent] = Field(default_factory=list, max_length=2000)


def parse_info(model: type[Info], info: str) -> Info:
    try:
        return model.model_validate_json(info)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors(include_url=False, include_context=False, include_input=False)) from e


async def read_recording(audio: UploadFile) -> bytes:
    data = await audio.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The recording is too large (60 MB max).")
    return data


@router.post("", status_code=202)
async def submit_take(
    audio: UploadFile = File(...), info: str = Form(max_length=2_000_000), account: Profile = Depends(get_account),
):
    """A finished recording, with its slide changes as JSON in `info`."""
    take = parse_info(TakeInfo, info)
    data = await read_recording(audio)
    try:
        return await rehearsal_service.submit(
            account, take.title.strip() or "Take", data, take.deck_id, take.target_seconds,
            [e.model_dump() for e in take.slide_events], take.language or account.language,
        )
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except BadAudio as e:
        raise HTTPException(status_code=415, detail=str(e)) from e


@router.get("")
async def list_rehearsals(deck_id: Optional[str] = None, profile_id: str = Depends(get_profile_id)):
    return {"rehearsals": await rehearsal_service.list(profile_id, deck_id)}


class GoalCreate(BaseModel):
    metric: str
    op: str = "gte"
    target: float
    target_max: Optional[float] = None


# Static paths are declared before "/{rehearsal_id}" so they are not captured by it.
@router.get("/compare")
async def compare_rehearsals(a: str, b: str, profile_id: str = Depends(get_profile_id)):
    ra = await rehearsal_service.get(a, profile_id)
    rb = await rehearsal_service.get(b, profile_id)
    if not ra or not rb:
        raise HTTPException(status_code=404, detail="Rehearsal not found")
    if ra["status"] != "done" or rb["status"] != "done":
        raise HTTPException(status_code=409, detail="Both rehearsals need a finished report")
    return compare(ra, rb)


@router.get("/goals")
async def list_goals(profile_id: str = Depends(get_profile_id)):
    return {"goals": await goal_service.list(profile_id), "metrics": list(GOAL_METRICS), "ops": list(OPS)}


@router.post("/goals")
async def create_goal(payload: GoalCreate, profile_id: str = Depends(get_profile_id)):
    try:
        return await goal_service.create(profile_id, payload.metric, payload.op, payload.target, payload.target_max)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@router.delete("/goals/{goal_id}")
async def delete_goal(goal_id: str, profile_id: str = Depends(get_profile_id)):
    if not await goal_service.delete(profile_id, goal_id):
        raise HTTPException(status_code=404, detail="Goal not found")
    return {"ok": True}


@router.get("/{rehearsal_id}")
async def get_rehearsal(rehearsal_id: str, profile_id: str = Depends(get_profile_id)):
    r = await rehearsal_service.get(rehearsal_id, profile_id)
    if not r:
        raise HTTPException(status_code=404, detail="Rehearsal not found")
    return r


@router.delete("/{rehearsal_id}")
async def delete_rehearsal(rehearsal_id: str, profile_id: str = Depends(get_profile_id)):
    if not await rehearsal_service.delete(rehearsal_id, profile_id):
        raise HTTPException(status_code=404, detail="Rehearsal not found")
    return {"ok": True}


@router.get("/{rehearsal_id}/audio")
async def rehearsal_audio(rehearsal_id: str, profile_id: str = Depends(get_profile_id)):
    path = await rehearsal_service.audio_path(rehearsal_id, profile_id)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="No recording kept for this rehearsal")
    media = {".m4a": "audio/mp4", ".ogg": "audio/ogg"}.get(path.suffix, "audio/wav")
    return FileResponse(path, media_type=media)


@router.delete("/{rehearsal_id}/audio")
async def delete_rehearsal_audio(rehearsal_id: str, profile_id: str = Depends(get_profile_id)):
    """Deletes only the recording; the report stays."""
    if not await privacy.drop_recording(rehearsal_id, profile_id):
        raise HTTPException(status_code=404, detail="No recording kept for this rehearsal")
    return {"ok": True}


@router.post("/{rehearsal_id}/retry", status_code=202)
async def retry(rehearsal_id: str, profile_id: str = Depends(get_profile_id)):
    if not await rehearsal_service.retry(rehearsal_id, profile_id):
        raise HTTPException(status_code=409, detail="Only a failed take with a saved recording can be tried again.")
    return {"ok": True}
