"""What strangers and accidents must not be able to do."""

import asyncio

import numpy as np
import pytest
from fastapi import HTTPException
from sqlalchemy import func, select

from backend.analysis import prosody
from backend.api.body_limit import STRANGER_BYTES
from backend.api.routers import auth
from backend.db import database
from backend.db.models import OAuthGrant
from backend.mcp_server import oauth
from backend.rehearsals import service as service_mod
from backend.voice.audio import SR, BadAudio, decode
from tests.conftest import run, set_up, voiced, wav


def test_a_stranger_cannot_send_much(client):
    big = b"x" * (STRANGER_BYTES + 1)
    chunks = (big for _ in range(2))  # sent without saying how long it is
    assert client.post("/api/rehearsals", files={"audio": big}, data={"info": "{}"}).status_code == 401
    assert client.post("/api/auth/unlock", content=big).status_code == 401
    assert client.post("/api/auth/unlock", content=chunks).status_code == 413
    assert client.post("/register", content=big).status_code == 401
    set_up(client)
    assert client.post("/api/rehearsals", files={"audio": big}, data={"info": "{}"}).status_code == 415  # read, and it is not a recording


def test_only_so_many_apps_can_register(client, monkeypatch):
    monkeypatch.setattr(oauth, "MAX_NEW_APPS_PER_HOUR", 2)
    app = {"redirect_uris": ["https://example.com/cb"], "token_endpoint_auth_method": "none"}
    assert [client.post("/register", json=app).status_code for _ in range(3)] == [201, 201, 400]


def test_connection_requests_from_strangers_do_not_pile_up(client, monkeypatch):
    monkeypatch.setattr(oauth, "MAX_PENDING_REQUESTS", 3)
    app = {"redirect_uris": ["https://example.com/cb"], "token_endpoint_auth_method": "none"}
    ask = {"client_id": client.post("/register", json=app).json()["client_id"], "redirect_uri": "https://example.com/cb",
           "response_type": "code", "code_challenge": "c" * 43, "code_challenge_method": "S256"}

    def where(**extra):
        return client.post("/authorize", data={**ask, **extra}, follow_redirects=False).headers["location"]

    async def stored():
        async with database.session() as s:
            return await s.scalar(select(func.count()).select_from(OAuthGrant))
    newest = [where() for _ in range(6)][-1]
    assert run(stored()) == 3
    assert run(oauth.pending_request(newest.split("request=")[1]))  # the latest one still works
    assert "error=invalid_request" in where(state="x" * 20_000)
    assert client.post("/register", json={**app, "client_name": "x" * 20_000}).status_code == 400


def test_a_recording_cannot_make_the_server_open_other_files(tmp_path):
    secret = tmp_path / "secret.wav"
    secret.write_bytes(wav(voiced(1)))
    for playlist in (f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nfile://{secret}\n#EXT-X-ENDLIST\n", f"ffconcat version 1.0\nfile 'file:{secret}'\n"):
        with pytest.raises(BadAudio):
            decode(playlist.encode(), 10)


def test_guesses_sent_at_once_still_wait(client):
    set_up(client)

    async def guess():
        try:
            await auth._check("wrong passphrase", "no", 401)
        except HTTPException as e:
            return e.status_code

    async def many():
        return await asyncio.gather(*(guess() for _ in range(12)))
    assert run(many()).count(401) == 5


def test_a_take_that_cannot_be_stored_leaves_nothing_behind(client, monkeypatch):
    set_up(client)

    def full_disk(*_):
        raise OSError("No space left on device")
    monkeypatch.setattr(service_mod, "_store_audio", full_disk)
    with pytest.raises(OSError):
        client.post("/api/rehearsals", files={"audio": wav(voiced(2))}, data={"info": '{"title": "Lost"}'})
    assert client.get("/api/rehearsals").json()["rehearsals"] == []


def test_pitch_is_the_same_in_pieces(monkeypatch):
    t = np.arange(SR * 8) / SR
    y = (0.3 * np.sin(2 * np.pi * 150 * t + 20 * np.sin(t)) * (np.sin(t * 2) > -0.5)).astype(np.float32)
    whole = prosody.pitch_track(y)
    monkeypatch.setattr(prosody, "PIECE", 100)
    pieces = prosody.pitch_track(y)
    assert len(pieces) == len(whole)
    both = ~np.isnan(whole) & ~np.isnan(pieces)
    assert both.sum() > 0.97 * (~np.isnan(whole)).sum()
    assert np.median(np.abs(12 * np.log2(pieces[both] / whole[both]))) < 0.1
