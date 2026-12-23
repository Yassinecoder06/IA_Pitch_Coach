"""
One owner per install. The first visitor who has the setup code from the server log picks the passphrase;
the same code, renewed at every start and after every use, resets a forgotten one.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import secrets
import time
from typing import Any, Optional

from sqlalchemy import delete, select

from backend.config.settings import settings
from backend.db import database
from backend.db.models import OAuthGrant, Profile

SESSION_COOKIE = "pitch_coach_session"
SESSION_TTL_SECONDS = 60 * 60 * 24 * 30  # 30 days
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # without I, O, 0 and 1


def hash_secret(secret: str, n: int = 32768) -> str:
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(secret.encode("utf-8"), salt=salt, n=n, r=8, p=1, maxmem=64 * 1024 * 1024, dklen=32)
    b64 = base64.urlsafe_b64encode
    return f"scrypt${n}$8$1${b64(salt).decode()}${b64(derived).decode()}"


def verify_secret(secret: str, stored: Optional[str]) -> bool:
    parts = (stored or "").split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    salt = base64.urlsafe_b64decode(parts[4])
    expected = base64.urlsafe_b64decode(parts[5])
    actual = hashlib.scrypt(
        secret.encode("utf-8"), salt=salt, n=int(parts[1]), r=int(parts[2]), p=int(parts[3]),
        maxmem=64 * 1024 * 1024, dklen=len(expected),
    )
    return hmac.compare_digest(actual, expected)


# --- Setup code ---

_code: Optional[str] = None


def setup_code() -> str:
    global _code
    if _code is None:
        half = ["".join(secrets.choice(CODE_ALPHABET) for _ in range(4)) for _ in range(2)]
        _code = "-".join(half)
    return _code


def print_setup_code(configured: bool) -> None:
    purpose = "Only needed if you forget your passphrase." if configured else "Enter it in the browser to choose your passphrase."
    line = "=" * 60
    print(f"\n{line}\n  Pitch Coach setup code: {setup_code()}\n  {purpose}\n{line}\n", flush=True)


def _use_code(given: str) -> bool:
    global _code
    typed = "".join(c for c in given.upper() if c.isalnum())
    if not hmac.compare_digest(typed.encode(), setup_code().replace("-", "").encode()):
        return False
    _code = None  # works once
    return True


# --- The owner ---

async def get_owner() -> Optional[Profile]:
    async with database.session() as s:
        return (await s.execute(select(Profile).where(Profile.passphrase_hash.is_not(None)).limit(1))).scalar_one_or_none()


async def set_passphrase(passphrase: str) -> Profile:
    """Sets the first passphrase or replaces it. Signs out every browser and disconnects every chat app, in case the old one leaked."""
    passphrase_hash = await asyncio.to_thread(hash_secret, passphrase)
    async with database.session() as s:
        # Without an owner, take over the profile last used in the old local version, with its decks and takes.
        owner = (await s.execute(select(Profile).order_by(
            Profile.passphrase_hash.is_(None), Profile.last_used_at.desc().nulls_last(), Profile.created_at).limit(1))).scalar_one_or_none()
        if owner is None:
            owner = Profile(name="Owner")
            s.add(owner)
        owner.passphrase_hash = passphrase_hash
        await s.flush()
        await s.execute(delete(OAuthGrant).where(OAuthGrant.profile_id == owner.id))
        return owner


async def claim(code: str, passphrase: str) -> Optional[Profile]:
    """None when the code is wrong."""
    if not _use_code(code):
        return None
    owner = await set_passphrase(passphrase)
    print_setup_code(configured=True)
    return owner


async def check_passphrase(passphrase: str) -> Optional[Profile]:
    owner = await get_owner()
    ok = owner and await asyncio.to_thread(verify_secret, passphrase, owner.passphrase_hash)
    return owner if ok else None


async def update_owner(owner_id: str, **fields: Any) -> Profile:
    async with database.session() as s:
        p = await s.get(Profile, owner_id)
        for k, v in fields.items():
            setattr(p, k, v)
        await s.flush()
        return p


# --- Session cookie ---

def _sign(payload: str, passphrase_hash: str) -> str:
    # Keyed on the passphrase hash too, so changing the passphrase signs out every other browser.
    key = hashlib.sha256(f"{settings.secret_key}:{passphrase_hash}".encode()).digest()
    return hmac.new(key, payload.encode(), hashlib.sha256).hexdigest()


def create_session_token(profile: Profile) -> str:
    payload = f"{profile.id}:{int(time.time()) + SESSION_TTL_SECONDS}"
    return f"{payload}:{_sign(payload, profile.passphrase_hash or '')}"


async def verify_session_token(token: Optional[str]) -> Optional[Profile]:
    """The owner, or None if the token is missing, forged or expired."""
    parts = (token or "").split(":")
    if len(parts) != 3 or not parts[1].isdigit() or int(parts[1]) < time.time():
        return None
    async with database.session() as s:
        profile = await s.get(Profile, parts[0])
    if not profile or not profile.passphrase_hash:
        return None
    expected = _sign(f"{parts[0]}:{parts[1]}", profile.passphrase_hash)
    return profile if hmac.compare_digest(expected.encode(), parts[2].encode()) else None
