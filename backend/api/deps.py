"""FastAPI dependencies: is the owner signed in."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request

from backend.auth.owner import SESSION_COOKIE, verify_session_token
from backend.db.models import Profile


async def get_account(request: Request) -> Profile:
    profile = await verify_session_token(request.cookies.get(SESSION_COOKIE))
    if profile is None:
        raise HTTPException(status_code=401, detail={"error": "Enter your passphrase to continue.", "code": "auth_required"})
    return profile


async def get_profile_id(account: Profile = Depends(get_account)) -> str:
    return account.id
