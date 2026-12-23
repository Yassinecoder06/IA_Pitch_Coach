"""Upgrading a database created by v3.0 (before Alembic) must keep all user data."""

import json
import sqlite3
from pathlib import Path

from backend.auth.owner import hash_secret
from backend.db import DEFAULT_PROFILE_ID, database
from backend.db.models import Profile
from tests.conftest import run, set_up

LEGACY_SCHEMA = (Path(__file__).parent / "fixtures" / "legacy_v3_schema.sql").read_text()


def _legacy_db(path: Path, passphrase_hash: str = "scrypt$hash") -> None:
    conn = sqlite3.connect(path)
    conn.executescript(LEGACY_SCHEMA)
    uid = DEFAULT_PROFILE_ID
    conn.execute("INSERT INTO app_owner (id, passphrase_hash, session_salt) VALUES (1, ?, 'salt')", (passphrase_hash,))
    conn.execute(
        "INSERT INTO sessions (id, user_id, title, current_mode, created_at, updated_at) VALUES (?,?,?,?,?,?)",
        ("s1", uid, "Seed pitch", "investor_qa", "2026-06-01T10:00:00+00:00", "2026-06-01T10:05:00.123456+00:00"),
    )
    conn.execute(
        "INSERT INTO messages (id, session_id, user_id, role, content, scores_json, created_at) VALUES (?,?,?,?,?,?,?)",
        ("m1", "s1", uid, "assistant", "Nice hook.", json.dumps({"overall": 71}), "2026-06-01T10:05:00+00:00"),
    )
    conn.execute(
        "INSERT INTO speech_metrics (id, session_id, user_id, words_per_minute) VALUES ('x', 's1', ?, 150)", (uid,)
    )
    conn.execute(
        "INSERT INTO ai_providers (id, user_id, kind, name, api_key_encrypted, key_hint, models_json) "
        "VALUES ('p1', ?, 'gemini', 'Gemini', 'blob', '...1234', ?)",
        (uid, json.dumps([{"id": "gemini-2.5-flash", "label": "Flash"}])),
    )
    conn.execute(
        "INSERT INTO ai_preferences (user_id, chat_models_json, fallback_models_json, tts_voice) VALUES (?,?,?,?)",
        (uid, json.dumps(["p1:gemini-2.5-flash"]), json.dumps(["builtin:default"]), "en_US-lessac-medium"),
    )
    conn.commit()
    conn.close()


def test_upgrade_from_legacy_v3(tmp_path):
    path = tmp_path / "legacy.db"
    _legacy_db(path)
    database.configure(f"sqlite:///{path}")
    database.upgrade_sync()
    database.upgrade_sync()  # idempotent

    async def profile():
        async with database.session() as s:
            return await s.get(Profile, DEFAULT_PROFILE_ID)
    p = run(profile())
    assert p.passphrase_hash == "scrypt$hash" and p.keep_recordings is True

    db = sqlite3.connect(path)
    # Data of the retired local version is kept, even though nothing reads it any more.
    assert db.execute("SELECT passphrase_hash FROM app_owner").fetchone() == ("scrypt$hash",)
    assert db.execute("SELECT current_mode, profile_id FROM sessions").fetchone() == ("investor_qa", DEFAULT_PROFILE_ID)
    assert json.loads(db.execute("SELECT scores_json FROM messages").fetchone()[0]) == {"overall": 71}
    assert db.execute("SELECT key_hint FROM ai_providers").fetchone() == ("...1234",)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "speech_metrics" not in tables and "ai_preferences" not in tables
    assert {"profiles", "decks", "slides", "rehearsals", "goals", "game_runs", "oauth_clients", "oauth_grants"} <= tables


def test_the_old_passphrase_still_unlocks(tmp_path, client):
    path = tmp_path / "legacy.db"
    _legacy_db(path, hash_secret("my old one"))  # shorter than a new one may be
    database.configure(f"sqlite:///{path}")
    database.upgrade_sync()
    assert client.get("/api/auth/me").json() == {"configured": True, "account": None}
    res = client.post("/api/auth/unlock", json={"passphrase": "my old one"})
    assert res.status_code == 200 and res.json()["account"]["id"] == DEFAULT_PROFILE_ID


def test_setup_takes_over_the_profile_of_an_unclaimed_install(client):
    """A new database already holds the default profile; no second one appears."""
    assert set_up(client)["id"] == DEFAULT_PROFILE_ID
