from datetime import timedelta

from backend.db import database
from backend.db.models import Rehearsal
from backend.db.types import utcnow
from backend.rehearsals.compare import compare_cues, compare_scores
from backend.rehearsals.service import recordings_dir
from tests.conftest import run, upload, voiced, wait_for_report, wav


def test_compare_scores_and_cues():
    pairs = {p["metric"]: p for p in compare_scores({"overall": 60, "pace": 50, "energy": None},
                                                    {"overall": 72, "pace": 40, "energy": 80})}
    assert pairs["overall"]["delta"] == 12 and pairs["pace"]["delta"] == -10
    assert pairs["energy"]["delta"] is None and pairs["energy"]["b"] == 80
    changes = compare_cues(
        [{"id": "pace_fast@1", "message": "fast"}, {"id": "monotone", "message": "flat"}],
        [{"id": "monotone", "message": "flat"}, {"id": "hedging", "message": "hedges"}],
    )
    assert [(c["id"], c["status"]) for c in changes] == [("pace_fast@1", "resolved"), ("monotone", "persisting"), ("hedging", "new")]


async def _make_done(profile_id, overall, scores, cues, wpm, pitch, created=None, audio=None):
    async with database.session() as s:
        r = Rehearsal(profile_id=profile_id, title=f"take {overall}", status="done", overall_score=overall,
                      scores_json=scores, cues_json=cues, duration_sec=60,
                      metrics_json={"pace": {"wpm": wpm}, "fillers": {"per_minute": 2}, "prosody": {"range_st": pitch},
                                    "language": {"hedges_per_minute": 1}},
                      audio_path=audio)
        if created:
            r.created_at = created
        s.add(r)
        await s.flush()
        return r.id


def test_compare_endpoint(signed_in, profile_id):
    a = run(_make_done(profile_id, 60, {"pace": 50, "delivery": 60}, [{"id": "monotone", "message": "flat"}], 190, 40))
    b = run(_make_done(profile_id, 75, {"pace": 90, "delivery": 80}, [], 150, 70))
    res = signed_in.get(f"/api/rehearsals/compare?a={a}&b={b}")
    assert res.status_code == 200
    body = res.json()
    scores = {s["metric"]: s for s in body["scores"]}
    assert scores["overall"]["delta"] == 15 and scores["pace"]["delta"] == 40
    facts = {f["metric"]: f for f in body["facts"]}
    assert facts["wpm"]["delta"] == -40 and facts["pitch_range_st"]["delta"] == 30
    assert body["cues"] == [{"id": "monotone", "status": "resolved", "message": "flat"}]
    assert signed_in.get(f"/api/rehearsals/compare?a={a}&b=nope").status_code == 404


def test_goals_are_checked_against_the_latest_take(signed_in, profile_id):
    c = signed_in
    run(_make_done(profile_id, 60, {"energy": 40}, [], 190, 40, created=utcnow() - timedelta(days=1)))
    run(_make_done(profile_id, 75, {"energy": 70}, [], 150, 70))
    assert c.post("/api/rehearsals/goals", json={"metric": "pitch_range_st", "op": "gte", "target": 65}).status_code == 200
    assert c.post("/api/rehearsals/goals", json={"metric": "wpm", "op": "between", "target": 130, "target_max": 145}).status_code == 200
    assert c.post("/api/rehearsals/goals", json={"metric": "bogus", "op": "gte", "target": 1}).status_code == 422
    assert c.post("/api/rehearsals/goals", json={"metric": "wpm", "op": "between", "target": 160, "target_max": 130}).status_code == 422
    goals = {g["metric"]: g for g in c.get("/api/rehearsals/goals").json()["goals"]}
    assert goals["pitch_range_st"]["status"] == "met" and goals["pitch_range_st"]["latest"] == 70
    assert goals["pitch_range_st"]["recent_avg"] == 55
    assert goals["wpm"]["status"] == "not_met"
    assert c.delete(f"/api/rehearsals/goals/{goals['wpm']['id']}").status_code == 200


def test_retention_deletes_old_audio_and_keeps_reports(signed_in, profile_id):
    c = signed_in
    folder = recordings_dir()
    (folder / "old.m4a").write_bytes(b"x")
    (folder / "new.m4a").write_bytes(b"y")
    old = run(_make_done(profile_id, 60, {}, [], 150, 50, created=utcnow() - timedelta(days=40), audio="old.m4a"))
    new = run(_make_done(profile_id, 70, {}, [], 150, 50, audio="new.m4a"))

    assert c.patch("/api/auth/me", json={"recording_retention_days": 30}).json()["account"]["recording_retention_days"] == 30
    assert not (folder / "old.m4a").exists() and (folder / "new.m4a").exists()
    report = c.get(f"/api/rehearsals/{old}").json()
    assert report["has_audio"] is False and report["overall_score"] == 60
    assert c.patch("/api/auth/me", json={"recording_retention_days": None}).json()["account"]["recording_retention_days"] is None

    assert c.delete(f"/api/rehearsals/{new}/audio").status_code == 200
    assert not (folder / "new.m4a").exists()
    assert c.delete(f"/api/rehearsals/{new}/audio").status_code == 404


def test_audio_is_not_kept_when_recordings_are_off(signed_in, heard):
    c = signed_in
    c.patch("/api/auth/me", json={"keep_recordings": False})
    take = upload(c, wav(voiced(3))).json()
    report = wait_for_report(c, take["id"])
    assert report["status"] == "done" and report["analysis"]["prosody"]["range_st"] > 0
    assert report["has_audio"] is False and not list(recordings_dir().iterdir())
