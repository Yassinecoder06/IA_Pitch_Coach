"""
Sign-in for chat apps (OAuth 2.1 with PKCE and dynamic registration, as the MCP spec asks).

The MCP SDK serves /authorize, /token, /register and /revoke; this class stores what they need.
The speaker approves each app on our own consent page (/connect/authorize).
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import timedelta
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    AuthorizeError,
    OAuthAuthorizationServerProvider,
    RefreshToken,
    RegistrationError,
    TokenError,
    construct_redirect_uri,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from sqlalchemy import delete, func, select

from backend.config.settings import settings
from backend.db import database
from backend.db.models import OAuthClient, OAuthGrant, iso
from backend.db.types import utcnow

SCOPE = "pitch"
TTL = {
    "request": timedelta(minutes=15),
    "code": timedelta(minutes=5),
    "access": timedelta(hours=1),
    "refresh": timedelta(days=90),  # renewed on every use
    "token": timedelta(days=365),  # made by the speaker for an app that cannot open our sign-in page
}
MAX_NEW_APPS_PER_HOUR = 30  # anyone may register, so a stranger could fill the disk
MAX_PENDING_REQUESTS = 200  # the same goes for asking to connect: the oldest unanswered ones make room
MAX_STORED_CHARS = 8192  # what one app may say about itself, or about one request
LOOPBACK = ("localhost", "127.0.0.1", "[::1]", "::1")


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def client_name(info: Dict[str, Any]) -> str:
    return (info.get("client_name") or "A chat app")[:80]


async def _grant(kind: str, client_id: str, profile_id: Optional[str], data: Dict[str, Any], prefix: str = "") -> str:
    secret = prefix + secrets.token_urlsafe(32)
    async with database.session() as s:
        s.add(OAuthGrant(id=_hash(secret), kind=kind, client_id=client_id, profile_id=profile_id, data_json=data,
                         expires_at=utcnow() + TTL[kind]))
    return secret


async def _load(kind: str, secret: str, client_id: Optional[str] = None) -> Optional[OAuthGrant]:
    async with database.session() as s:
        g = await s.get(OAuthGrant, _hash(secret))
    if not g or g.kind != kind or g.expires_at <= utcnow() or (client_id and g.client_id != client_id):
        return None
    return g


async def _use_once(kind: str, secret: str) -> bool:
    """Deletes the grant. False if someone else already used it."""
    async with database.session() as s:
        return (await s.execute(delete(OAuthGrant).where(OAuthGrant.id == _hash(secret), OAuthGrant.kind == kind))).rowcount == 1


class ChatAppSignIn(OAuthAuthorizationServerProvider[AuthorizationCode, RefreshToken, AccessToken]):
    async def get_client(self, client_id: str) -> Optional[OAuthClientInformationFull]:
        async with database.session() as s:
            c = await s.get(OAuthClient, client_id)
        return OAuthClientInformationFull.model_validate(c.info_json) if c else None

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        for uri in client_info.redirect_uris or []:
            # The consent page sends the browser here, so never accept javascript: and friends.
            if not (uri.scheme == "https" or (uri.scheme == "http" and uri.host in LOOPBACK)):
                raise RegistrationError("invalid_redirect_uri", "Redirect addresses must use https, or http on localhost.")
        if len(client_info.model_dump_json()) > MAX_STORED_CHARS:
            raise RegistrationError("invalid_client_metadata", "The app sent too much about itself.")
        async with database.session() as s:
            recent = await s.scalar(select(func.count()).select_from(OAuthClient).where(OAuthClient.created_at > utcnow() - timedelta(hours=1)))
        if recent >= MAX_NEW_APPS_PER_HOUR:
            raise RegistrationError("invalid_client_metadata", "Too many apps tried to connect. Try again in an hour.")
        async with database.session() as s:
            s.add(OAuthClient(client_id=client_info.client_id, info_json=client_info.model_dump(mode="json", exclude_none=True)))

    async def authorize(self, client: OAuthClientInformationFull, params: AuthorizationParams) -> str:
        if len(params.model_dump_json()) > MAX_STORED_CHARS:
            raise AuthorizeError("invalid_request", "The request is too long.")
        request = await _grant("request", client.client_id, None, params.model_dump(mode="json"))
        async with database.session() as s:
            newest = select(OAuthGrant.id).where(OAuthGrant.kind == "request").order_by(OAuthGrant.created_at.desc()).limit(MAX_PENDING_REQUESTS)
            await s.execute(delete(OAuthGrant).where(OAuthGrant.kind == "request", OAuthGrant.id.not_in(newest)))
        return f"{settings.public_url}/connect/authorize?request={request}"

    async def load_authorization_code(self, client: OAuthClientInformationFull, authorization_code: str) -> Optional[AuthorizationCode]:
        g = await _load("code", authorization_code, client.client_id)
        if not g:
            return None
        return AuthorizationCode(
            code=authorization_code, client_id=g.client_id, subject=g.profile_id, scopes=[SCOPE],
            expires_at=g.expires_at.timestamp(), **{k: g.data_json[k] for k in (
                "code_challenge", "redirect_uri", "redirect_uri_provided_explicitly", "resource")},
        )

    async def _issue(self, client_id: str, profile_id: str) -> OAuthToken:
        return OAuthToken(
            access_token=await _grant("access", client_id, profile_id, {}),
            refresh_token=await _grant("refresh", client_id, profile_id, {}),
            expires_in=int(TTL["access"].total_seconds()), scope=SCOPE,
        )

    async def exchange_authorization_code(self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode) -> OAuthToken:
        if not await _use_once("code", authorization_code.code):
            raise TokenError("invalid_grant", "This code was already used.")
        return await self._issue(client.client_id, authorization_code.subject)

    async def load_refresh_token(self, client: OAuthClientInformationFull, refresh_token: str) -> Optional[RefreshToken]:
        g = await _load("refresh", refresh_token, client.client_id)
        return g and RefreshToken(token=refresh_token, client_id=g.client_id, scopes=[SCOPE], subject=g.profile_id,
                                  expires_at=int(g.expires_at.timestamp()))

    async def exchange_refresh_token(self, client: OAuthClientInformationFull, refresh_token: RefreshToken, scopes: List[str]) -> OAuthToken:
        if not await _use_once("refresh", refresh_token.token):
            raise TokenError("invalid_grant", "This refresh token was already used.")
        return await self._issue(client.client_id, refresh_token.subject)

    async def load_access_token(self, token: str) -> Optional[AccessToken]:
        g = await _load("access", token) or await _load("token", token)
        return g and AccessToken(token=token, client_id=g.client_id, scopes=[SCOPE], subject=g.profile_id,
                                 expires_at=int(g.expires_at.timestamp()))

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        await disconnect(token.subject, token.client_id)


# --- What the consent page and the "connected apps" list need ---

async def pending_request(request: str) -> Optional[Dict[str, Any]]:
    g = await _load("request", request)
    if not g:
        return None
    async with database.session() as s:
        client = await s.get(OAuthClient, g.client_id)
    return {"app": client_name(client.info_json), "host": urlsplit(g.data_json["redirect_uri"]).hostname}


async def decide(request: str, profile_id: str, approve: bool) -> Optional[str]:
    """Where to send the browser next, or None when the request expired."""
    g = await _load("request", request)
    if not g or not await _use_once("request", request):
        return None
    uri, state = g.data_json["redirect_uri"], g.data_json.get("state")
    if not approve:
        return construct_redirect_uri(uri, error="access_denied", state=state)
    code = await _grant("code", g.client_id, profile_id, g.data_json)
    return construct_redirect_uri(uri, code=code, state=state)


async def connections(profile_id: str) -> List[Dict[str, Any]]:
    """Apps that can still reach this account (they hold a live refresh token, or an access token the speaker made)."""
    async with database.session() as s:
        rows = (await s.execute(
            select(OAuthClient, OAuthGrant.created_at, OAuthGrant.kind).join(OAuthGrant, OAuthGrant.client_id == OAuthClient.client_id)
            .where(OAuthGrant.profile_id == profile_id, OAuthGrant.kind.in_(("refresh", "token")), OAuthGrant.expires_at > utcnow())
            .order_by(OAuthGrant.created_at.desc())
        )).all()
    seen: Dict[str, Dict[str, Any]] = {}
    for c, at, kind in rows:
        seen.setdefault(c.client_id, {"client_id": c.client_id, "app": client_name(c.info_json), "last_used_at": iso(at),
                                      "token": kind == "token"})
    return list(seen.values())


async def create_token(profile_id: str, name: str) -> str:
    """An access token, shown once. It appears among the connected apps, where it can be disconnected."""
    client_id = f"token-{secrets.token_hex(8)}"
    async with database.session() as s:
        s.add(OAuthClient(client_id=client_id, info_json={"client_id": client_id, "client_name": name, "redirect_uris": None}))
    return await _grant("token", client_id, profile_id, {}, prefix="pitch_mcp_")


async def disconnect(profile_id: str, client_id: str) -> bool:
    async with database.session() as s:
        return (await s.execute(delete(OAuthGrant).where(
            OAuthGrant.profile_id == profile_id, OAuthGrant.client_id == client_id))).rowcount > 0


async def sweep_grants() -> None:
    """Forgets expired grants, and apps that registered half a year ago and hold no grant."""
    async with database.session() as s:
        await s.execute(delete(OAuthGrant).where(OAuthGrant.expires_at <= utcnow()))
        await s.execute(delete(OAuthClient).where(
            OAuthClient.created_at < utcnow() - timedelta(days=180),
            OAuthClient.client_id.not_in(select(OAuthGrant.client_id))))
