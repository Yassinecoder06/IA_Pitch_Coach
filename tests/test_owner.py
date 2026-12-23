from backend.api.routers import auth as auth_router
from backend.auth import owner
from backend.auth.owner import SESSION_COOKIE
from backend.config.settings import LEGACY_DEFAULT_SECRET, Settings, settings
from tests.conftest import PASSPHRASE, set_up


def test_first_setup_lock_and_unlock(client, capsys):
    c = client
    assert c.get("/api/auth/me").json() == {"configured": False, "account": None}
    assert c.post("/api/auth/unlock", json={"passphrase": PASSPHRASE}).status_code == 401
    code = owner.setup_code()
    assert c.post("/api/auth/setup", json={"code": "AAAA-AAAA", "passphrase": PASSPHRASE}).status_code == 403
    assert c.post("/api/auth/setup", json={"code": code, "passphrase": "too short"}).status_code == 422
    # Typed in lower case, with stray spaces and no dash
    res = c.post("/api/auth/setup", json={"code": f" {code.lower().replace('-', ' ')} ", "passphrase": PASSPHRASE})
    assert res.status_code == 200 and "passphrase_hash" not in res.json()["account"]
    assert c.get("/api/auth/me").json() == {"configured": True, "account": res.json()["account"]}

    c.post("/api/auth/lock")
    assert c.get("/api/rehearsals").status_code == 401
    assert c.post("/api/auth/unlock", json={"passphrase": "nope"}).status_code == 401
    assert c.post("/api/auth/unlock", json={"passphrase": PASSPHRASE}).status_code == 200
    assert c.get("/api/rehearsals").status_code == 200


def test_a_code_works_once_and_a_new_one_resets_a_forgotten_passphrase(client, capsys):
    c, code = client, owner.setup_code()
    account = set_up(c)
    deck = c.post("/api/decks", json={"title": "Kept", "slides": [{"title": "One"}]}).json()
    c.post("/api/connect/tokens", json={"name": "Laptop"})
    old = c.cookies.get(SESSION_COOKIE)
    assert owner.setup_code() != code and owner.setup_code() in capsys.readouterr().out
    c.cookies.clear()
    assert c.post("/api/auth/setup", json={"code": code, "passphrase": "someone else's"}).status_code == 403

    reset = c.post("/api/auth/setup", json={"code": owner.setup_code(), "passphrase": "a brand new one"})
    assert reset.json()["account"]["id"] == account["id"]
    assert [d["id"] for d in c.get("/api/decks").json()["decks"]] == [deck["id"]]
    assert c.get("/api/connect").json()["apps"] == []  # chat apps are disconnected
    c.cookies.clear()
    c.cookies.set(SESSION_COOKIE, old)
    assert c.get("/api/decks").status_code == 401
    c.cookies.clear()
    assert c.post("/api/auth/unlock", json={"passphrase": PASSPHRASE}).status_code == 401
    assert c.post("/api/auth/unlock", json={"passphrase": "a brand new one"}).status_code == 200


def test_guessing_is_slowed_down(client):
    free = auth_router.code_backoff.free_attempts
    for _ in range(free):
        assert client.post("/api/auth/setup", json={"code": "AAAA-AAAA", "passphrase": PASSPHRASE}).status_code == 403
    assert client.post("/api/auth/setup", json={"code": owner.setup_code(), "passphrase": PASSPHRASE}).status_code == 429
    auth_router.code_backoff.reset()
    set_up(client)
    for _ in range(free):
        assert client.post("/api/auth/unlock", json={"passphrase": "wrong"}).status_code == 401
    assert client.post("/api/auth/unlock", json={"passphrase": PASSPHRASE}).status_code == 429
    assert client.get("/api/rehearsals").status_code == 200  # browsers already signed in keep working


def test_cookie_is_strict_httponly_and_cannot_be_forged(client):
    res = client.post("/api/auth/setup", json={"code": owner.setup_code(), "passphrase": PASSPHRASE})
    header = res.headers["set-cookie"].lower()
    assert "httponly" in header and "samesite=strict" in header
    who, expires, signature = client.cookies.get(SESSION_COOKIE).split(":")
    client.cookies.clear()
    client.cookies.set(SESSION_COOKIE, f"{who}:{int(expires) + 1}:{signature}")
    assert client.get("/api/auth/me").json()["account"] is None


def test_changing_the_passphrase_signs_out_other_browsers(signed_in):
    c = signed_in
    old = c.cookies.get(SESSION_COOKIE)
    assert c.post("/api/auth/passphrase", json={"current": "wrong", "new": "a brand new one"}).status_code == 400
    assert c.post("/api/auth/passphrase", json={"current": PASSPHRASE, "new": "a brand new one"}).status_code == 200
    assert c.get("/api/rehearsals").status_code == 200  # this browser got a fresh cookie
    c.cookies.clear()
    c.cookies.set(SESSION_COOKIE, old)
    assert c.get("/api/rehearsals").status_code == 401


def test_plain_http_visitors_are_sent_to_https(client, monkeypatch):
    http = {"X-Forwarded-Proto": "http"}
    assert client.get("/health", headers=http, follow_redirects=False).status_code == 200  # PUBLIC_URL is http here
    monkeypatch.setattr(settings, "public_url_env", "https://pitch.example.com")
    res = client.get("/health?a=1", headers=http, follow_redirects=False)
    assert res.status_code == 308 and res.headers["location"] == "https://pitch.example.com/health?a=1"
    assert client.get("/health", headers={"X-Forwarded-Proto": "https"}).headers["strict-transport-security"]
    assert client.get("/health").status_code == 200  # straight on this computer


def test_secret_key_is_generated_once_and_private(tmp_path):
    s = Settings(DATA_DIR=str(tmp_path), SECRET_KEY=LEGACY_DEFAULT_SECRET)
    key = s.secret_key
    assert key != LEGACY_DEFAULT_SECRET and len(key) >= 48
    assert ((tmp_path / "secret.key").stat().st_mode & 0o777) == 0o600
    assert Settings(DATA_DIR=str(tmp_path), SECRET_KEY="").secret_key == key
    assert Settings(DATA_DIR=str(tmp_path / "other"), SECRET_KEY="mine").secret_key == "mine"
