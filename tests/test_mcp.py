"""A chat app registers, the speaker approves it, and it coaches through the tools."""

import base64
import hashlib
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from backend.rehearsals.service import recordings_dir
from tests.conftest import PASSPHRASE, become_someone_else, feedback, upload, voiced, wait_for_report, wav

CALLBACK = "https://claude.ai/api/mcp/auth_callback"
VERIFIER = "v" * 60
CHALLENGE = base64.urlsafe_b64encode(hashlib.sha256(VERIFIER.encode()).digest()).rstrip(b"=").decode()


def register(c, uri=CALLBACK):
    return c.post("/register", json={"client_name": "Claude", "redirect_uris": [uri], "token_endpoint_auth_method": "none",
                                     "grant_types": ["authorization_code", "refresh_token"], "response_types": ["code"]})


def start(c, client_id):
    """What the browser sees after the chat app opens /authorize: the id of the consent request."""
    res = c.get("/authorize", params={"client_id": client_id, "redirect_uri": CALLBACK, "response_type": "code", "state": "s1",
                                      "code_challenge": CHALLENGE, "code_challenge_method": "S256", "scope": "pitch"}, follow_redirects=False)
    assert res.status_code == 302, res.text
    target = urlsplit(res.headers["location"])
    assert target.path == "/connect/authorize"
    return parse_qs(target.query)["request"][0]


def token(c, client_id, **data):
    return c.post("/token", data={"client_id": client_id, **data})


def connect(c):
    client_id = register(c).json()["client_id"]
    request = start(c, client_id)
    assert c.get(f"/api/connect/requests/{request}").json() == {"app": "Claude", "host": "claude.ai"}
    back = parse_qs(urlsplit(c.post(f"/api/connect/requests/{request}", json={"approve": True}).json()["redirect"]).query)
    assert back["state"] == ["s1"]
    grant = {"grant_type": "authorization_code", "code": back["code"][0], "redirect_uri": CALLBACK}
    return client_id, grant


def rpc(c, access, method, **params):
    res = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, headers={
        "Authorization": f"Bearer {access}", "Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-06-18"})
    assert res.status_code == 200, res.text
    return res.json()["result"]


def call(c, access, name, **args):
    res = rpc(c, access, "tools/call", name=name, arguments=args)
    return res.get("isError", False), res["content"][0]["text"] if res["content"] else ""


@pytest.fixture(scope="module")
def served():
    """The MCP session manager starts with the app and can only run once per process."""
    import anyio.from_thread

    from backend.mcp_server.server import mcp
    with anyio.from_thread.start_blocking_portal() as portal:
        with portal.wrap_async_context_manager(mcp.session_manager.run()):
            yield portal


@pytest.fixture
def app(served, account):
    from fastapi.testclient import TestClient

    from backend.main import app
    c = TestClient(app)
    c.portal = served
    c.post("/api/auth/unlock", json={"passphrase": PASSPHRASE})
    return c


def test_sign_in_flow_is_one_time_and_revocable(app):
    c = app
    assert c.post("/mcp", json={}).status_code == 401
    meta = c.get("/.well-known/oauth-authorization-server").json()
    assert meta["authorization_endpoint"].endswith("/authorize") and meta["code_challenge_methods_supported"] == ["S256"]

    client_id, grant = connect(c)
    assert token(c, client_id, **grant, code_verifier="x" * 60).status_code == 400  # wrong PKCE verifier
    tokens = token(c, client_id, **grant, code_verifier=VERIFIER).json()
    assert token(c, client_id, **grant, code_verifier=VERIFIER).status_code == 400  # a code works once
    assert rpc(c, tokens["access_token"], "tools/list")["tools"]

    renew = {"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"]}
    renewed = token(c, client_id, **renew).json()
    assert token(c, client_id, **renew).status_code == 400  # rotated

    status = c.get("/api/connect").json()
    assert status["server_url"] == "http://localhost:8000/mcp" and not status["reachable"]
    assert [a["app"] for a in status["apps"]] == ["Claude"]
    assert c.delete(f"/api/connect/apps/{client_id}").status_code == 200
    assert c.post("/mcp", json={}, headers={"Authorization": f"Bearer {renewed['access_token']}"}).status_code == 401


def test_consent_can_be_refused_and_redirects_are_checked(app):
    c = app
    assert register(c, "javascript:alert(1)").status_code == 400
    assert register(c, "http://evil.example/cb").status_code == 400
    request = start(c, register(c).json()["client_id"])
    signed_out = dict(c.cookies)
    c.cookies.clear()
    assert c.post(f"/api/connect/requests/{request}", json={"approve": True}).status_code == 401
    c.cookies.update(signed_out)
    url = c.post(f"/api/connect/requests/{request}", json={"approve": False}).json()["redirect"]
    assert url.startswith(CALLBACK) and "error=access_denied" in url and "code=" not in url
    assert c.post(f"/api/connect/requests/{request}", json={"approve": True}).status_code == 404
    assert c.get("/connect/authorize").headers.get("x-frame-options") == "DENY"


def test_hot_seat_from_questions_to_review(app, heard):
    c = app
    client_id, grant = connect(c)
    access = token(c, client_id, **grant, code_verifier=VERIFIER).json()["access_token"]
    assert call(c, access, "get_hot_seat")[0]
    take = upload(c, wav(voiced(4)), title="Demo day").json()
    wait_for_report(c, take["id"])

    ask = {"questions": ["Who pays you today?", "Why will Shopify not copy this?", "What does the money buy?"], "seconds_per_answer": 20}
    assert call(c, access, "create_hot_seat", **{**ask, "seconds_per_answer": 5})[0]  # too short
    assert call(c, access, "create_hot_seat", **{**ask, "questions": ["Why you, why now?"] * 11})[0]  # too many
    error, made = call(c, access, "create_hot_seat", **ask)
    seat = c.get("/api/hot-seats").json()["hot_seats"][0]
    assert not error and seat["id"] in made and (seat["questions"], seat["seconds"], seat["rounds"], seat["title"]) == (3, 20, 0, "Demo day")
    url = f"/api/hot-seats/{seat['id']}"
    assert "Not answered yet" in call(c, access, "get_hot_seat", hot_seat_id=seat["id"])[1]

    def answer(**info):
        return c.post(f"{url}/rounds", files={"audio": ("a.webm", wav(voiced(6)), "audio/webm")}, data={"info": json.dumps(info)})
    assert answer(seconds=5, events=[{"index": 0, "t": 0}]).status_code == 422
    # Eleven words, one every 0.35 s: six for the first question, then the second one is shown; the third is never reached.
    assert answer(seconds=30, events=[{"index": 0, "t": 0}, {"index": 1, "t": 2.0}, {"index": 7, "t": 5}]).status_code == 202
    round_id = c.get(url).json()["rounds"][0]["id"]
    wait_for_report(c, round_id)
    body = c.get(url).json()
    first, second = body["rounds"][0]["answers"]
    assert body["seconds"] == 30  # the speaker's own choice is kept
    assert first["said"].startswith("Retailers overpay") and second["said"].endswith("volume.")
    assert first["started_after"] == 0 and second["started_after"] == pytest.approx(0.1, abs=0.06)

    # Answers are not takes: they never become "the latest take", the trend or a goal.
    assert [r["id"] for r in c.get("/api/rehearsals").json()["rehearsals"]] == [take["id"]]
    assert "# Demo day" in call(c, access, "get_pitch")[1] and len(json.loads(call(c, access, "get_progress")[1])["scores_oldest_first"]) == 1

    _, text = call(c, access, "get_hot_seat")
    assert "Question 2: Why will Shopify not copy this?" in text and "Judging a hot seat" in text and "Question 3" not in text
    error, saved = call(c, access, "save_hot_seat_review", hot_seat_id=seat["id"], review={"summary": "Good start.", "answers": [
        {"question_number": 1, "verdict": "answered", "feedback": "Direct."}, {"question_number": 3, "verdict": "dodged", "feedback": "Never asked."}]})
    review = c.get(url).json()["rounds"][0]["review"]
    assert not error and "1 answer" in saved and [a["question_number"] for a in review["answers"]] == [1] and review["source"] == "Claude"

    owner_cookies = dict(c.cookies)
    become_someone_else(c)
    assert c.get(url).status_code == c.delete(url).status_code == answer(seconds=30, events=[{"index": 0, "t": 0}]).status_code == 404
    assert c.get("/api/hot-seats").json() == {"hot_seats": []}
    c.cookies.clear()
    assert c.get(url).status_code == 401
    c.cookies.update(owner_cookies)
    audio = recordings_dir() / f"{round_id}.m4a"
    assert audio.exists() and c.delete(url).status_code == 200
    assert not audio.exists() and c.get(url).status_code == 404 and c.get(f"/api/rehearsals/{round_id}").status_code == 404


def test_coaching_through_the_tools(app, heard):
    c = app
    client_id, grant = connect(c)
    access = token(c, client_id, **grant, code_verifier=VERIFIER).json()["access_token"]
    assert call(c, access, "get_pitch") == (True, "Error executing tool get_pitch: No takes yet. The speaker records one at http://localhost:8000, then asks again.")

    error, made = call(c, access, "create_deck", title="Seed", slides=[{"title": "Shipping is broken", "bullets": ["30% wasted"], "time_budget_sec": 30}])
    deck_id = c.get("/api/decks").json()["decks"][0]["id"]
    assert not error and deck_id in made
    call(c, access, "save_deck_review", deck_id=deck_id, review={"overall": "Clear.", "missing_sections": ["ask"], "slides": [
        {"slide_number": 1, "density": "ok"}, {"slide_number": 9, "density": "ok"}]})
    review = c.get(f"/api/decks/{deck_id}").json()["critique"]
    assert [s["slide_number"] for s in review["slides"]] == [1] and review["source"] == "Claude" and review["density"][0]["words"] == 5

    take = upload(c, wav(voiced(4)), title="Demo day", deck_id=deck_id).json()
    wait_for_report(c, take["id"])
    _, text = call(c, access, "get_pitch")
    assert "### Slide 1: Shipping is broken" in text and "Retailers overpay" in text and "How to coach this take" in text
    assert "Playing the investor" in call(c, access, "start_investor_questions", pitch_id=take["id"])[1]

    error, saved = call(c, access, "save_feedback", pitch_id=take["id"], feedback=feedback())
    assert not error and "1 piece(s) of evidence were dropped" in saved
    report = c.get(f"/api/rehearsals/{take['id']}").json()
    assert report["feedback"]["source"] == "Claude" and report["scores"]["content"] == 70
    assert report["overall_score"] == pytest.approx((70 + report["scores"]["delivery"]) / 2, abs=0.1)
    assert report["feedback"]["priorities"][0]["evidence"] == ["overpay for shipping"]
    assert [f["slide_idx"] for f in report["feedback"]["slide_feedback"]] == [0]

    assert json.loads(call(c, access, "get_progress")[1])["scores_oldest_first"][0]["title"] == "Demo day"
    wording = json.loads(call(c, access, "check_wording", text="I think we basically, um, leverage synergies.")[1])
    assert wording["wording"] and "um" in wording["fillers"]


def test_another_profile_cannot_read_the_take(app, heard):
    c = app
    take = upload(c, wav(voiced(2))).json()
    wait_for_report(c, take["id"])
    become_someone_else(c)
    client_id, grant = connect(c)
    access = token(c, client_id, **grant, code_verifier=VERIFIER).json()["access_token"]
    assert call(c, access, "get_pitch", pitch_id=take["id"])[0] is True
    assert call(c, access, "save_feedback", pitch_id=take["id"], feedback=feedback())[0] is True


def test_access_tokens_for_apps_that_cannot_open_a_browser(app, heard):
    c = app
    made = c.post("/api/connect/tokens", json={"name": "  Laptop "}).json()["token"]
    assert made.startswith("pitch_mcp_")
    assert c.post("/api/connect/tokens", json={"name": "   "}).status_code == 422
    row = c.get("/api/connect").json()["apps"][0]
    assert row["app"] == "Laptop" and row["token"] and made not in str(row)

    take = upload(c, wav(voiced(2)), title="Token take").json()
    wait_for_report(c, take["id"])
    assert "Token take" in call(c, made, "get_pitch")[1]
    call(c, made, "save_feedback", pitch_id=take["id"], feedback=feedback())
    assert c.get(f"/api/rehearsals/{take['id']}").json()["feedback"]["source"] == "Laptop"

    assert c.delete(f"/api/connect/apps/{row['client_id']}").status_code == 200
    assert c.post("/mcp", json={}, headers={"Authorization": f"Bearer {made}"}).status_code == 401
    c.cookies.clear()
    assert c.post("/api/connect/tokens", json={"name": "x"}).status_code == 401


def test_prompts_and_resources(app, heard):
    c = app
    access = c.post("/api/connect/tokens", json={"name": "Laptop"}).json()["token"]
    prompts = {p["name"] for p in rpc(c, access, "prompts/list")["prompts"]}
    assert prompts == {"coach_my_last_pitch", "investor_questions", "investor_hot_seat", "compare_my_last_two_takes", "write_a_deck"}
    asked = rpc(c, access, "prompts/get", name="write_a_deck", arguments={"about": "Parcel sharing", "minutes": "3"})
    assert "Parcel sharing" in asked["messages"][0]["content"]["text"] and "3 minute" in asked["messages"][0]["content"]["text"]

    take = upload(c, wav(voiced(2)), title="Resource take").json()
    wait_for_report(c, take["id"])
    for uri in ("pitch://takes/latest", f"pitch://takes/{take['id']}"):
        assert "# Resource take" in rpc(c, access, "resources/read", uri=uri)["contents"][0]["text"]

    become_someone_else(c)
    other = c.post("/api/connect/tokens", json={"name": "Other"}).json()["token"]
    res = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {"uri": f"pitch://takes/{take['id']}"}}, headers={
        "Authorization": f"Bearer {other}", "Accept": "application/json, text/event-stream"}).json()
    assert "error" in res and "Resource take" not in str(res)
