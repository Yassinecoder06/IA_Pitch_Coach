import os
import sys

# Tests must never touch the real data folder, key or transcription account
os.environ["SECRET_KEY"] = "test-only-secret-key"
os.environ["STT_API_KEY"] = "test-key"
os.environ["STT_BASE_URL"] = "http://stt.invalid"
os.environ["STT_OWN_BASE_URL"] = ""
os.environ["PUBLIC_URL"] = "http://localhost:8000"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import asyncio
import time

import anyio.from_thread
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.routers import auth as auth_router
from backend.auth import owner
from backend.config.settings import settings
from backend.db import database
from backend.db.models import Profile
from backend.rehearsals import service as service_mod
from backend.voice.audio import SR, to_wav
from backend.voice.transcribe import Transcript

PASSPHRASE = "correct horse battery"
# Set TEST_POSTGRES_URL=postgresql://user:pw@host:port/db to run the suite against PostgreSQL.
TEST_POSTGRES_URL = os.environ.get("TEST_POSTGRES_URL")


def run(coro):
    """Run a coroutine from a synchronous test."""
    return asyncio.run(coro)


def _reset_postgres(url: str) -> None:
    import sqlalchemy as sa
    engine = sa.create_engine(url.replace("postgresql://", "postgresql+psycopg://", 1))
    with engine.begin() as conn:
        conn.execute(sa.text("DROP SCHEMA public CASCADE; CREATE SCHEMA public"))
    engine.dispose()


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    """Every test gets its own migrated database (SQLite by default), data folder and sign-in state."""
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    if TEST_POSTGRES_URL:
        _reset_postgres(TEST_POSTGRES_URL)
        database.configure(TEST_POSTGRES_URL, null_pool=True)
    else:
        database.configure(f"sqlite:///{tmp_path / 'test.db'}")
    database.upgrade_sync()
    auth_router.passphrase_backoff.reset()
    auth_router.code_backoff.reset()
    yield


@pytest.fixture
def client():
    """One event loop for the whole test, so background analysis keeps running between requests."""
    from backend.main import app
    c = TestClient(app)
    with anyio.from_thread.start_blocking_portal() as c.portal:
        yield c


def set_up(c):
    """Claims the install with the code from the server log."""
    res = c.post("/api/auth/setup", json={"code": owner.setup_code(), "passphrase": PASSPHRASE})
    assert res.status_code == 200, res.text
    return res.json()["account"]


def become_someone_else(c):
    """Signs in as a second profile, which only old databases have: nothing may leak between profiles."""
    async def add():
        async with database.session() as s:
            p = Profile(name="Other", passphrase_hash="x")
            s.add(p)
            await s.flush()
            return p
    c.cookies.clear()
    c.cookies.set(owner.SESSION_COOKIE, owner.create_session_token(run(add())))


@pytest.fixture
def account(client):
    return set_up(client)


@pytest.fixture
def signed_in(client, account):
    return client


@pytest.fixture
def profile_id(account):
    return account["id"]


# --- recordings ---

def voiced(seconds, hz=150.0):
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * (hz + 20 * np.sin(2 * np.pi * 0.5 * t)) * t) * 32767).astype("<i2")


def silence(seconds):
    return np.zeros(int(seconds * SR), dtype="<i2")


def wav(*parts):
    return to_wav(np.concatenate(parts))


def upload(c, recording, **info):
    import json
    return c.post("/api/rehearsals", files={"audio": ("take.webm", recording, "audio/webm")}, data={"info": json.dumps(info)})


def wait_for_report(c, rehearsal_id):
    for _ in range(300):
        r = c.get(f"/api/rehearsals/{rehearsal_id}").json()
        if r["status"] != "processing":
            return r
        time.sleep(0.05)
    raise AssertionError("the analysis did not finish")


def words_from(text, step=0.35):
    return [{"w": w, "start": round(i * step, 3), "end": round(i * step + 0.3, 3), "prob": 0.95, "db": -20.0}
            for i, w in enumerate(text.split())]


@pytest.fixture
def heard(monkeypatch):
    """What the transcription service "hears": set heard["text"]. Records the language it was asked for."""
    state = {"text": "Retailers overpay for shipping by thirty percent. We pool their volume.", "language": "en", "asked": []}

    async def transcribe(pcm, language):
        state["asked"].append(language)
        return Transcript(words_from(state["text"]), state["language"])
    monkeypatch.setattr(service_mod, "transcribe", transcribe)
    return state


def feedback(**over):
    dims = ("clarity", "structure", "persuasion", "delivery", "confidence", "relevance")
    return {
        "scorecard": {k: {"score": 7, "feedback": "ok"} for k in dims},
        "summary": "Solid.", "strengths": ["Clear ask"],
        "priorities": [{"title": "Lead with the saving", "detail": "Open on it.", "evidence": ["overpay for shipping", "we have a billion users"]}],
        "slide_feedback": [{"slide_number": 1, "feedback": "Good hook."}, {"slide_number": 40, "feedback": "No such slide."}],
        "rewrite": None, **over,
    }
