"""The consent page and the list of connected chat apps."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, StringConstraints

from backend.api.deps import get_profile_id
from backend.config.settings import settings
from backend.mcp_server import oauth

router = APIRouter(prefix="/api/connect", tags=["connect"])


class Decision(BaseModel):
    approve: bool


class NewToken(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


@router.get("")
async def status(profile_id: str = Depends(get_profile_id)):
    return {
        "server_url": f"{settings.public_url}/mcp",
        "reachable": settings.public_url.startswith("https://"),  # chat apps refuse plain http
        "apps": await oauth.connections(profile_id),
    }


@router.post("/tokens")
async def create_token(payload: NewToken, profile_id: str = Depends(get_profile_id)):
    return {"token": await oauth.create_token(profile_id, payload.name)}


@router.delete("/apps/{client_id}")
async def disconnect(client_id: str, profile_id: str = Depends(get_profile_id)):
    if not await oauth.disconnect(profile_id, client_id):
        raise HTTPException(status_code=404, detail="That app is not connected.")
    return {"ok": True}


def _expired():
    return HTTPException(status_code=404, detail="This request expired. Go back to your chat app and connect again.")


@router.get("/requests/{request}")
async def read_request(request: str, profile_id: str = Depends(get_profile_id)):
    pending = await oauth.pending_request(request)
    if not pending:
        raise _expired()
    return pending


@router.post("/requests/{request}")
async def decide(request: str, payload: Decision, profile_id: str = Depends(get_profile_id)):
    url = await oauth.decide(request, profile_id, payload.approve)
    if not url:
        raise _expired()
    return {"redirect": url}
