import pytest

from backend.rehearsals import service as service_mod
from backend.voice.transcribe import TranscriptionError
from tests.conftest import become_someone_else, run, silence, upload, voiced, wait_for_report, wav


def _deck(c):
    return c.post("/api/decks", json={"title": "Seed", "slides": [
        {"title": "Problem", "time_budget_sec": 1}, {"title": "Solution", "time_budget_sec": 2}]}).json()


def test_upload_analyse_report(signed_in, heard):
    c = signed_in
    deck = _deck(c)
    res = upload(c, wav(voiced(3), silence(1)), title="Take 1", deck_id=deck["id"], target_seconds=15,
                 slide_events=[{"index": 0, "t": 0}, {"index": 1, "t": 2.4}])
    assert res.status_code == 202, res.text
    assert res.json()["status"] == "processing"
    report = wait_for_report(c, res.json()["id"])
    assert report["status"] == "done", report["error"]
    assert report["transcript"].startswith("Retailers overpay") and report["duration_sec"] == 4.0
    assert [s["slide_idx"] for s in report["segments"]] == [0, 1]
    assert report["scores"]["content"] is None and report["overall_score"] == report["scores"]["delivery"] > 0
    assert report["analysis"]["prosody"]["range_st"] > 0

    audio = c.get(f"/api/rehearsals/{report['id']}/audio")
    assert audio.status_code == 200 and audio.headers["content-type"] == "audio/mp4" and len(audio.content) > 1000
    assert [r["id"] for r in c.get(f"/api/rehearsals?deck_id={deck['id']}").json()["rehearsals"]] == [report["id"]]
    assert c.delete(f"/api/rehearsals/{report['id']}").status_code == 200
    assert c.get(f"/api/rehearsals/{report['id']}").status_code == 404


def test_a_failed_take_keeps_its_audio_and_can_be_retried(signed_in, heard, monkeypatch, profile_id):
    c = signed_in
    works = service_mod.transcribe

    async def down(pcm, language):
        raise TranscriptionError("The transcription service could not be reached.")
    monkeypatch.setattr(service_mod, "transcribe", down)
    take = upload(c, wav(voiced(3))).json()
    failed = wait_for_report(c, take["id"])
    assert failed["status"] == "failed" and "could not be reached" in failed["error"] and failed["has_audio"]

    monkeypatch.setattr(service_mod, "transcribe", works)
    assert c.post(f"/api/rehearsals/{take['id']}/retry").status_code == 202
    assert wait_for_report(c, take["id"])["status"] == "done"
    assert c.post(f"/api/rehearsals/{take['id']}/retry").status_code == 409


def test_bad_uploads(signed_in, heard):
    c = signed_in
    assert upload(c, b"not audio").status_code == 415
    assert upload(c, wav(voiced(1)), deck_id="nope").status_code == 404
    assert upload(c, wav(voiced(1)), slide_events=[{"index": -1, "t": 0}]).status_code == 422


def test_takes_are_private(signed_in, heard):
    c = signed_in
    take = upload(c, wav(voiced(1))).json()
    wait_for_report(c, take["id"])
    become_someone_else(c)
    for path in ("", "/audio"):
        assert c.get(f"/api/rehearsals/{take['id']}{path}").status_code == 404
    assert c.delete(f"/api/rehearsals/{take['id']}").status_code == 404
    assert c.post(f"/api/rehearsals/{take['id']}/retry").status_code == 409


def test_interrupted_takes_are_marked_failed(signed_in, profile_id):
    from backend.db import database
    from backend.db.models import Rehearsal

    async def seed():
        async with database.session() as s:
            s.add(Rehearsal(id="stuck", profile_id=profile_id, title="t", status="processing"))
        await service_mod.rehearsal_service.fail_interrupted()
    run(seed())
    assert signed_in.get("/api/rehearsals/stuck").json()["status"] == "failed"


@pytest.mark.parametrize("path", ["/api/rehearsals", "/api/decks", "/api/arcade", "/api/connect"])
def test_everything_needs_an_account(client, path):
    assert client.get(path).status_code == 401
