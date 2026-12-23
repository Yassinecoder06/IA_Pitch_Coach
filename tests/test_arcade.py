from datetime import timedelta

from backend.arcade.service import ArcadeService
from backend.db import database
from backend.db.models import GameRun, Rehearsal
from backend.db.types import utcnow
from tests.conftest import run


def test_runs_personal_bests_and_validation(signed_in):
    c = signed_in
    first = c.post("/api/arcade/runs", json={"game": "pitch_surfer", "difficulty": "easy", "score": 60}).json()
    assert first["personal_best"] is True
    assert c.post("/api/arcade/runs", json={"game": "pitch_surfer", "difficulty": "easy", "score": 40}).json()["personal_best"] is False
    better = c.post("/api/arcade/runs", json={"game": "pitch_surfer", "difficulty": "easy", "score": 75}).json()
    assert better["personal_best"] is True and better["previous_best"] == 60
    assert c.post("/api/arcade/runs", json={"game": "filler_ninja", "score": 1}).status_code == 422  # retired: it needed live captions
    assert c.post("/api/arcade/runs", json={"game": "pitch_surfer", "difficulty": "insane", "score": 1}).status_code == 422

    summary = c.get("/api/arcade").json()
    surfer = next(g for g in summary["games"] if g["id"] == "pitch_surfer")
    assert surfer["bests"] == {"easy": 75}
    assert summary["streak_days"] == 1 and summary["played_today"] is True
    assert len(summary["recent"]) == 3


def test_streak_counts_consecutive_days(signed_in, profile_id):
    async def seed():
        async with database.session() as s:
            for d in (0, 1, 2, 4):
                s.add(GameRun(profile_id=profile_id, game="pitch_surfer", difficulty="medium", score=10,
                              created_at=utcnow() - timedelta(days=d)))
    run(seed())
    assert signed_in.get("/api/arcade").json()["streak_days"] == 3


def test_queue_targets_weakest_metrics(signed_in, profile_id):
    async def seed():
        async with database.session() as s:
            s.add(Rehearsal(profile_id=profile_id, title="t", status="done",
                            scores_json={"fillers": 20, "vocal_variety": 45, "pace": 95}))
    run(seed())
    queue = signed_in.get("/api/arcade").json()["queue"]
    assert [q["game"] for q in queue] == ["pause_power", "pitch_surfer"]
    assert "your fillers score averaged 20 out of 100" in queue[0]["reason"]


def test_default_queue_without_rehearsals():
    assert [q["game"] for q in ArcadeService.queue([])] == ["pause_power", "pitch_surfer"]
