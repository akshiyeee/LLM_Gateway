"""Runs the whole app against fake providers, so no network or API keys are needed."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from gateway.app import create_app
from gateway.breaker import CircuitBreaker
from gateway.cache import ResponseCache
from gateway.config import Config, Provider, Target, load_config


class FakeProviders:
    """Answers as providers a and b. Set .reply['a'] to change how a behaves."""

    def __init__(self):
        self.calls, self.reply = [], {}

    def __call__(self, request):
        name = request.url.host.split(".")[0]
        body = json.loads(request.content)
        self.calls.append((name, body["model"], request.headers.get("authorization")))
        if name in self.reply:
            return self.reply[name](request)
        if body.get("stream"):
            return httpx.Response(200, content=b'data: {"n": 1}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json={"choices": [{"message": {"content": f"hi from {name}"}}]})


def make_config(**kw):
    providers = {n: Provider(n, f"https://{n}.test/v1", f"key-{n}") for n in "ab"}
    routes = {
        "fast": [Target("a", "small"), Target("b", "small")],
        "smart": [Target("a", "large"), Target("b", "large")],
    }
    return Config(**{"providers": providers, "routes": routes, "breaker_failures": 2, **kw})


@pytest.fixture
def fake():
    return FakeProviders()


@pytest.fixture
def client(fake):
    with TestClient(create_app(make_config(), httpx.MockTransport(fake))) as c:
        yield c


def ask(client, text="hello", headers=None, **kw):
    body = {"model": "fast", "messages": [{"role": "user", "content": text}], **kw}
    return client.post("/v1/chat/completions", json=body, headers=headers)


def status(code, **headers):
    return lambda _: httpx.Response(code, headers=headers, json={"error": {"message": "no"}})


def test_answers_from_primary_with_its_own_key(client, fake):
    r = ask(client)
    assert r.status_code == 200
    assert r.headers["x-served-by"] == "a/small"
    assert fake.calls == [("a", "small", "Bearer key-a")]


def test_repeat_is_served_from_cache(client, fake):
    first, second = ask(client), ask(client)
    assert second.headers["x-cache"] == "hit"
    assert second.json() == first.json()
    assert len(fake.calls) == 1


def test_different_settings_are_not_shared_in_cache(client, fake):
    ask(client, temperature=0)
    assert ask(client, temperature=1).headers["x-cache"] == "miss"


def test_no_store_skips_cache(client, fake):
    for _ in range(2):
        assert ask(client, headers={"Cache-Control": "no-store"}).headers["x-cache"] == "bypass"
    assert len(fake.calls) == 2


@pytest.mark.parametrize("code", [401, 429, 500, 503])
def test_fails_over(client, fake, code):
    fake.reply["a"] = status(code)
    r = ask(client)
    assert r.headers["x-served-by"] == "b/small"
    assert client.get("/stats").json()["failovers"] == 1


def test_fails_over_on_timeout_and_bad_json(client, fake):
    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    fake.reply["a"] = timeout
    assert ask(client, "one").headers["x-served-by"] == "b/small"
    fake.reply["a"] = lambda _: httpx.Response(200, content=b"<html>")
    assert ask(client, "two").headers["x-served-by"] == "b/small"


def test_bad_request_is_returned_without_failover(client, fake):
    fake.reply["a"] = status(400)
    assert ask(client).status_code == 400
    assert len(fake.calls) == 1


def test_breaker_skips_a_failing_provider(client, fake):
    fake.reply["a"] = status(500)
    for i in range(4):
        assert ask(client, f"q{i}").status_code == 200
    assert [c[0] for c in fake.calls].count("a") == 2
    assert client.get("/stats").json()["breakers"]["a/small"] == "open"


def test_retry_after_pauses_everything(client, fake):
    fake.reply["a"] = fake.reply["b"] = status(429, **{"retry-after": "60"})
    assert ask(client).status_code == 502
    r = ask(client)
    assert r.status_code == 503
    assert 0 < int(r.headers["retry-after"]) <= 60


@pytest.mark.parametrize("text,model", [("short", "small"), ("x" * 601, "large")])
def test_auto_routes_by_prompt_length(client, fake, text, model):
    ask(client, text, model="auto")
    assert fake.calls[0][1] == model


def test_direct_model_has_no_fallback(client, fake):
    fake.reply["b"] = status(500)
    assert ask(client, model="b/org/custom").status_code == 502
    assert [c[:2] for c in fake.calls] == [("b", "org/custom")]


def test_streaming_with_failover(client, fake):
    fake.reply["a"] = status(503)
    r = ask(client, stream=True)
    assert r.headers["x-served-by"] == "b/small"
    assert r.text.endswith("data: [DONE]\n\n")


def test_mid_stream_drop_is_reported(client, fake):
    class Dropped(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"n": 1}\n\n'
            raise httpx.ReadError("gone")

    fake.reply["a"] = lambda _: httpx.Response(200, stream=Dropped())
    r = ask(client, stream=True)
    assert '{"n": 1}' in r.text and "disconnected mid-stream" in r.text


@pytest.mark.parametrize("body", [b"{", b"[]", b"{}", b'{"messages": []}', b'{"messages": ["x"], "model": 5}'])
def test_rejects_invalid_bodies(client, body):
    assert client.post("/v1/chat/completions", content=body).status_code == 400


def test_unknown_model(client):
    assert ask(client, model="nope").status_code == 404


def test_gateway_key(fake):
    with TestClient(create_app(make_config(api_key="secret"), httpx.MockTransport(fake))) as c:
        assert ask(c).status_code == 401
        assert ask(c, headers={"Authorization": "Bearer secret"}).status_code == 200
        assert c.get("/health").status_code == 200


def test_provider_without_key_is_skipped(fake):
    config = make_config(providers={"a": Provider("a", "https://a.test/v1"), "b": Provider("b", "https://b.test/v1", "k")})
    with TestClient(create_app(config, httpx.MockTransport(fake))) as c:
        assert ask(c).headers["x-served-by"] == "b/small"


def test_breaker_lets_one_probe_through():
    now = [0.0]
    b = CircuitBreaker(1, 10, lambda: now[0])
    b.failure()
    assert not b.acquire()
    now[0] = 10
    assert b.acquire() and not b.acquire()
    b.failure()
    assert b.state == "open"
    now[0] = 20
    assert b.acquire()
    b.success()
    assert b.state == "closed"


def test_cache_expiry_and_eviction():
    now = [0.0]
    c = ResponseCache(5, 2, lambda: now[0])
    c.set("x", {}), c.set("y", {}), c.get("x"), c.set("z", {})
    assert c.get("y") is None and c.get("x") == {}
    now[0] = 5
    assert c.get("x") is None


def test_shipped_config_loads():
    config = load_config("gateway.toml", env={"GROQ_API_KEY": "k"})
    assert config.providers["groq"].ready and not config.providers["mistral"].ready
