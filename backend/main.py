"""Pitch Coach: the website's API, the MCP server chat apps connect to, and the built web client."""

from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.routing import Route

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.api.body_limit import BodyLimit
from backend.api.routers.arcade import router as arcade_router
from backend.api.routers.auth import router as auth_router
from backend.api.routers.connect import router as connect_router
from backend.api.routers.decks import router as decks_router
from backend.api.routers.hot_seats import router as hot_seats_router
from backend.api.routers.rehearsals import router as rehearsals_router
from backend.auth.owner import get_owner, print_setup_code
from backend.config.settings import settings
from backend.db import database
from backend.mcp_server.oauth import sweep_grants
from backend.mcp_server.server import mcp, mcp_app
from backend.rehearsals.privacy import sweep_recordings
from backend.rehearsals.service import rehearsal_service

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("pitch_coach")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await database.upgrade()  # a broken schema must stop startup, not limp along
    await rehearsal_service.fail_interrupted()

    async def housekeeping():
        while True:
            try:
                await sweep_recordings()
                await sweep_grants()
            except Exception:  # never let housekeeping take the server down
                logger.exception("Housekeeping failed")
            await asyncio.sleep(6 * 3600)

    task = asyncio.create_task(housekeeping())
    if not settings.stt_api_key and not settings.stt_own_base_url:
        logger.warning("STT_API_KEY is not set: takes will be saved but cannot be transcribed.")
    if not settings.secure_cookies:
        logger.warning(f"PUBLIC_URL is {settings.public_url}: chat apps can only connect to an https address.")
    async with mcp.session_manager.run():
        logger.info(f"Ready on {settings.public_url} (MCP server at {settings.public_url}/mcp)")
        print_setup_code(configured=await get_owner() is not None)
        yield
    task.cancel()


app = FastAPI(title="Pitch Coach", version="5.0.0", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

app.add_middleware(BodyLimit)

# CORS only for the local Vite dev server; the production client is served same-origin.
app.add_middleware(
    CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)


@app.middleware("http")
async def browser_safety(request, call_next):
    """Another site must not be able to frame the consent page and trick a click out of someone,
    and a passphrase must never be typed on a plain http page (the tunnel answers on both)."""
    if settings.secure_cookies and request.headers.get("x-forwarded-proto") == "http":
        query = f"?{request.url.query}" if request.url.query else ""
        return RedirectResponse(f"{settings.public_url}{request.url.path}{query}", status_code=308)
    response = await call_next(request)
    if settings.secure_cookies:
        response.headers["Strict-Transport-Security"] = "max-age=31536000"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    return response


for router in (auth_router, decks_router, rehearsals_router, hot_seats_router, arcade_router, connect_router):
    app.include_router(router)


@app.get("/health")
async def health():
    return {"status": "ok"}


# /mcp, /authorize, /token, /register, /revoke and /.well-known/*: handled whole by the MCP app
app.router.routes.extend(Route(r.path, endpoint=mcp_app) for r in mcp_app.routes)

web_dist = ROOT_DIR / "web" / "dist"
if web_dist.exists():
    app.mount("/assets", StaticFiles(directory=str(web_dist / "assets")), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        file_path = (web_dist / full_path).resolve()
        if file_path.is_relative_to(web_dist) and file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(web_dist / "index.html", headers={"Cache-Control": "no-cache"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host=settings.host, port=settings.port, reload=settings.debug)
