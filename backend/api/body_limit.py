"""How much a request may send. Uploads are read in full before any sign-in check runs, so strangers only get to send a little."""

from __future__ import annotations

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from starlette.requests import Request

from backend.auth.owner import SESSION_COOKIE, verify_session_token

STRANGER_BYTES = 64 * 1024
SIGNED_IN_BYTES = 64 * 1024 * 1024  # a 60 MB file and the form around it


class BodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] == "/mcp":  # /mcp checks its bearer token before it reads anything
            return await self.app(scope, receive, send)
        request = Request(scope)
        declared, limit, signed_in = int(request.headers.get("content-length") or 0), STRANGER_BYTES, False
        if declared > limit or "transfer-encoding" in request.headers:
            signed_in = await verify_session_token(request.cookies.get(SESSION_COOKIE)) is not None
            limit = SIGNED_IN_BYTES if signed_in else limit
        if declared > limit:
            refusal = (JSONResponse({"detail": "The file is too large (60 MB max)."}, 413) if signed_in else
                       JSONResponse({"detail": {"error": "Enter your passphrase to continue.", "code": "auth_required"}}, 401))
            return await refusal(scope, receive, send)
        seen = 0

        async def counted():  # for requests that do not say how long they are
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > limit:
                raise HTTPException(status_code=413, detail="The request is too large.")
            return message

        await self.app(scope, counted, send)
