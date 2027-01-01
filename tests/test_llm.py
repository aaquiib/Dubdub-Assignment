import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from crossword_engine import llm as llm_module
from crossword_engine.llm import DailyLimitReached, Groq, LLMError


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    word: str


OK = {"choices": [{"message": {"content": '{"word": "HI"}'}}], "usage": {"total_tokens": 500, "prompt_tokens_details": {"cached_tokens": 100}}}


def make(tmp_path, monkeypatch, responses):
    """A client whose server replies with `responses` in order, and whose clock is fake."""
    monkeypatch.setenv("GROQ_API_KEY", "secret-key")
    clock = [1_000_000.0]
    monkeypatch.setattr(llm_module.time, "time", lambda: clock[0])
    calls = []

    def handler(request):
        calls.append(clock[0])
        return responses[min(len(calls), len(responses)) - 1]

    def sleep(seconds):
        clock[0] += seconds

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return Groq(tmp_path, http, sleep), calls


def ask(client, sample=0):
    return client.ask("m", "system", "user", Answer, max_tokens=2000, sample=sample)


def test_answers_are_saved_and_cached_tokens_are_free(tmp_path, monkeypatch):
    client, calls = make(tmp_path, monkeypatch, [httpx.Response(200, json=OK)])
    assert ask(client) == ask(client) == Answer(word="HI")
    assert len(calls) == 1
    assert client.usage("m") == (1, 400)


def test_waits_for_the_per_minute_limit(tmp_path, monkeypatch):
    client, calls = make(tmp_path, monkeypatch, [httpx.Response(200, json=OK)])
    for sample in range(30):
        ask(client, sample)
    for start in calls:
        assert sum(start <= t < start + 60 for t in calls) <= llm_module.MAX_REQUESTS_PER_MINUTE


def test_stops_before_the_daily_limit(tmp_path, monkeypatch):
    client, calls = make(tmp_path, monkeypatch, [httpx.Response(200, json=OK)])
    with pytest.raises(DailyLimitReached):
        for sample in range(200):
            ask(client, sample)
    per_hour = llm_module.MAX_REQUESTS_PER_DAY / 24
    hours = (calls[-1] - calls[0]) / 3600
    assert llm_module.MAX_REQUESTS_PER_DAY - 1 <= len(calls) <= llm_module.MAX_REQUESTS_PER_DAY + per_hour * hours + 1


def test_obeys_retry_after(tmp_path, monkeypatch):
    busy = httpx.Response(429, headers={"retry-after": "20"}, json={"error": {"message": "slow down"}})
    client, calls = make(tmp_path, monkeypatch, [busy, httpx.Response(200, json=OK)])
    assert ask(client).word == "HI"
    assert calls[1] - calls[0] >= 20


def test_long_retry_after_stops_the_run(tmp_path, monkeypatch):
    busy = httpx.Response(429, headers={"retry-after": "3600"}, json={"error": {"message": "daily"}})
    client, calls = make(tmp_path, monkeypatch, [busy])
    with pytest.raises(DailyLimitReached):
        ask(client)
    assert len(calls) == 1


def test_errors_do_not_show_the_key(tmp_path, monkeypatch):
    client, _ = make(tmp_path, monkeypatch, [httpx.Response(401, json={"error": {"message": "bad key"}})])
    with pytest.raises(LLMError) as e:
        ask(client)
    assert "401" in str(e.value) and "secret-key" not in str(e.value)
