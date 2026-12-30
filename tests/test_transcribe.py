"""The Whisper API client, against a fake service."""

import json
import re

import httpx
import numpy as np
import pytest

from backend.analysis.timing import pauses
from backend.voice import transcribe as mod
from backend.voice.audio import SR, split_at_pauses
from tests.conftest import run, silence, voiced


def reply(text, words, language="English", logprob=-0.1):
    return {"text": text, "language": language, "words": [{"word": w, "start": a, "end": b} for w, a, b in words],
            "segments": [{"start": 0, "end": 30, "avg_logprob": logprob}]}


@pytest.fixture
def service(monkeypatch):
    """Answers each request with the next reply (the last one repeats); keeps the form fields it was sent."""
    state = {"replies": [], "fields": []}

    def handler(request):
        body = request.content
        state["fields"].append({k.decode(): v.decode() for k, v in re.findall(rb'name="([^"]+)"\r\n\r\n(.*?)\r\n', body, re.S)})
        r = state["replies"].pop(0) if len(state["replies"]) > 1 else state["replies"][0]
        return r if isinstance(r, httpx.Response) else httpx.Response(200, content=json.dumps(r))

    real = httpx.AsyncClient
    monkeypatch.setattr(mod.httpx, "AsyncClient", lambda **kw: real(**kw, transport=httpx.MockTransport(handler)))

    async def no_wait(_):
        return None
    monkeypatch.setattr(mod.asyncio, "sleep", no_wait)
    return state


def test_words_get_punctuation_times_and_loudness(service):
    pcm = np.concatenate([silence(1), voiced(2), silence(1)])
    service["replies"] = [reply(" Um, we ship.", [("Um", 0.2, 0.5), ("we", 0.6, 0.8), ("ship", 0.9, 1.4)])]
    t = run(mod.transcribe(pcm, "en"))
    assert [w["w"] for w in t.words] == ["Um,", "we", "ship."]
    assert t.words[0]["start"] == pytest.approx(1.05, abs=0.1)  # the leading silence was cut and added back
    assert all(-20 < w["db"] < -5 for w in t.words) and t.words[0]["prob"] == pytest.approx(0.905, abs=0.01)
    assert service["fields"][0]["language"] == "en" and "Umm" in service["fields"][0]["prompt"]


def test_words_invented_in_silence_are_dropped(service):
    pcm = np.concatenate([voiced(2), silence(3), voiced(1)])
    service["replies"] = [reply("We ship. Thanks for watching. Now", [
        ("We", 0.1, 0.5), ("ship", 0.6, 1.4), ("Thanks", 2.6, 3.0), ("for", 3.1, 3.3), ("watching", 3.4, 4.4), ("Now", 5.2, 5.6)])]
    assert [w["w"] for w in run(mod.transcribe(pcm, "en")).words] == ["We", "ship.", "Now"]


def test_words_stretched_over_silence_give_the_pauses_back(service):
    """Groq reports no gaps: each word runs until the next one starts, or starts before the silence in front of it."""
    pcm = np.concatenate([voiced(1), silence(1), voiced(1), silence(0.1), voiced(0.4), silence(1.5), voiced(1)])
    service["replies"] = [reply("Hello. We ship today", [("Hello", 0, 2.0), ("We", 2.0, 2.5), ("ship", 2.5, 3.5), ("today", 3.5, 6.0)])]
    words = run(mod.transcribe(pcm, "en")).words
    assert [(round(w["start"], 1), round(w["end"], 1)) for w in words] == [(0.0, 1.0), (2.0, 2.5), (2.5, 3.5), (5.0, 6.0)]
    found = pauses(words)
    assert [p["duration"] for p in found["items"]] == pytest.approx([1.0, 1.5], abs=0.05)
    assert [p["kind"] for p in found["items"]] == ["strategic", "hesitation"]


def test_auto_detects_the_language_before_priming(service):
    service["replies"] = [reply("Bonjour", [], "French"), reply("Euh, bonjour.", [("Euh", 0.1, 0.4), ("bonjour", 0.5, 1)], "French")]
    assert run(mod.transcribe(voiced(2), "auto")).language == "fr"
    detect, final = service["fields"]
    assert "language" not in detect and "prompt" not in detect
    assert final["language"] == "fr" and "Euh" in final["prompt"]


def test_busy_service_is_retried_and_a_bad_key_is_not(service):
    ok = reply("Hi.", [("Hi", 0.1, 0.5)])
    service["replies"] = [httpx.Response(429, headers={"retry-after": "1"}), httpx.Response(503), ok]
    assert len(run(mod.transcribe(voiced(1), "en")).words) == 1
    service.update(replies=[httpx.Response(401)], fields=[])
    with pytest.raises(mod.TranscriptionError, match="key"):
        run(mod.transcribe(voiced(1), "en"))
    assert len(service["fields"]) == 1


def test_silence_is_reported_not_transcribed(service):
    with pytest.raises(mod.TranscriptionError, match="No speech"):
        run(mod.transcribe(silence(4), "en"))
    assert not service["fields"]


def test_long_takes_are_cut_in_pauses():
    pcm = np.concatenate([voiced(20), silence(1), voiced(20), silence(1), voiced(10)])
    chunks = split_at_pauses(pcm)
    assert [round(start) for start, _ in chunks] == [0, 21, 42] and all(len(s) / SR <= 28 for _, s in chunks)
    nonstop = split_at_pauses(voiced(70))
    assert sum(len(s) for _, s in nonstop) == 70 * SR and all(len(s) / SR <= 28 for _, s in nonstop)


@pytest.fixture
def own_server(monkeypatch):
    """Your own server first, then the service. Records which host got each request; `down` hosts do not answer."""
    state = {"hosts": [], "models": [], "down": set(), "status": {}}

    def handler(request):
        host = request.url.host
        state["hosts"].append(host)
        state["models"].append(re.search(rb'name="model"\r\n\r\n(.*?)\r\n', request.content).group(1).decode())
        if host in state["down"]:
            raise httpx.ConnectError("off")
        return httpx.Response(state["status"].get(host, 200), json=reply(f"{host}.", [(host, 0.1, 0.5)]))

    real = httpx.AsyncClient
    monkeypatch.setattr(mod.httpx, "AsyncClient", lambda **kw: real(**kw, transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(mod.settings, "stt_own_base_url", "http://own/v1")
    monkeypatch.setattr(mod.settings, "stt_own_api_key", "own-key")

    async def no_wait(_):
        return None
    monkeypatch.setattr(mod.asyncio, "sleep", no_wait)
    return state


def test_own_server_goes_first(own_server):
    assert [w["w"] for w in run(mod.transcribe(voiced(1), "en")).words] == ["own."]
    assert own_server["hosts"] == ["own"] and own_server["models"] == ["whisper-large-v3"]


@pytest.mark.parametrize("problem", [{"down": {"own"}}, {"status": {"own": 401}}, {"status": {"own": 500}}])
def test_the_service_takes_over_when_the_own_server_fails(own_server, problem):
    own_server.update(problem)
    assert [w["w"] for w in run(mod.transcribe(voiced(1), "en")).words] == ["stt.invalid."]
    assert own_server["hosts"].count("own") <= mod.OWN_ATTEMPTS and own_server["hosts"][-1] == "stt.invalid"


def test_both_failing_is_reported(own_server):
    own_server["down"] = {"own", "stt.invalid"}
    with pytest.raises(mod.TranscriptionError, match="could not be reached"):
        run(mod.transcribe(voiced(1), "en"))
