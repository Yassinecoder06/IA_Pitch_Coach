"""The owner: first setup, unlock, settings, passphrase."""

from __future__ import annotations

import asyncio
from typing import Annotated, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from backend.api.deps import get_account
from backend.auth import owner
from backend.auth.ratelimit import Backoff
from backend.config.settings import settings
from backend.db.models import Profile
from backend.rehearsals.privacy import sweep_recordings

router = APIRouter(prefix="/api/auth", tags=["auth"])

# shortcut: shared by every visitor, so someone guessing also makes the owner wait to sign in (browsers already
# signed in are not affected). Key it on Cloudflare's client address if that ever happens.
passphrase_backoff = Backoff(free_attempts=5)
code_backoff = Backoff(free_attempts=5)
_one_guess = asyncio.Lock()  # guesses sent all at once would each slip past the wait

NewPassphrase = Annotated[str, Field(min_length=10, max_length=200)]


class Setup(BaseModel):
    code: str = Field(max_length=40)
    passphrase: NewPassphrase


class Unlock(BaseModel):
    passphrase: str = Field(max_length=200)


class PassphraseChange(BaseModel):
    current: str = Field(max_length=200)
    new: NewPassphrase


class Preferences(BaseModel):
    language: Optional[Literal["en", "fr", "auto"]] = None
    keep_recordings: Optional[bool] = None
    recording_retention_days: Optional[int] = Field(default=None, ge=1, le=3650)


def _set_cookie(response: Response, profile: Profile) -> None:
    response.set_cookie(
        key=owner.SESSION_COOKIE, value=owner.create_session_token(profile), max_age=owner.SESSION_TTL_SECONDS,
        httponly=True, samesite="strict", secure=settings.secure_cookies, path="/",
    )


def _wait(backoff: Backoff) -> None:
    retry = backoff.retry_after()
    if retry:
        raise HTTPException(status_code=429, detail=f"Too many failed attempts. Try again in {retry}s.")


async def _check(passphrase: str, failure: str, status: int) -> Profile:
    async with _one_guess:
        _wait(passphrase_backoff)
        profile = await owner.check_passphrase(passphrase)
        if not profile:
            passphrase_backoff.fail()
            raise HTTPException(status_code=status, detail=failure)
    passphrase_backoff.succeed()
    return profile


@router.get("/me")
async def me(request: Request):
    profile = await owner.verify_session_token(request.cookies.get(owner.SESSION_COOKIE))
    return {"configured": bool(profile or await owner.get_owner()), "account": profile.to_dict() if profile else None}


@router.post("/setup")
async def setup(payload: Setup, response: Response):
    """Chooses the passphrase with the code from the server log: the first time, or after forgetting it."""
    _wait(code_backoff)
    profile = await owner.claim(payload.code, payload.passphrase)
    if not profile:
        code_backoff.fail()
        raise HTTPException(status_code=403, detail="That code is not correct. Use the last one printed in the server log.")
    code_backoff.succeed()
    passphrase_backoff.succeed()
    _set_cookie(response, profile)
    return {"account": profile.to_dict()}


@router.post("/unlock")
async def unlock(payload: Unlock, response: Response):
    profile = await _check(payload.passphrase, "That passphrase is not correct.", 401)
    _set_cookie(response, profile)
    return {"account": profile.to_dict()}


@router.post("/lock")
async def lock(response: Response):
    response.delete_cookie(owner.SESSION_COOKIE, path="/")
    return {"ok": True}


@router.patch("/me")
async def update_me(payload: Preferences, account: Profile = Depends(get_account)):
    fields = payload.model_dump(exclude_unset=True)
    for key in ("language", "keep_recordings"):  # only the retention may be cleared with null
        if fields.get(key, "") is None:
            fields.pop(key)
    updated = await owner.update_owner(account.id, **fields)
    if {"keep_recordings", "recording_retention_days"} & fields.keys():
        await sweep_recordings(account.id)
    return {"account": updated.to_dict()}


@router.post("/passphrase")
async def change_passphrase(payload: PassphraseChange, response: Response, _: Profile = Depends(get_account)):
    """Signs out every other browser and disconnects chat apps; this browser gets a fresh cookie."""
    await _check(payload.current, "Your current passphrase is not correct.", 400)
    _set_cookie(response, await owner.set_passphrase(payload.new))
    return {"ok": True}
