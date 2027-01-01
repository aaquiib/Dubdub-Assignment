"""Groq client that stays inside the account's rate limits.

Every answer is saved, so repeating a run costs nothing and an interrupted run resumes.
Usage is tracked on disk: the client waits for the per-minute limits and stops with a
clear error before the daily ones.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

API_URL = "https://api.groq.com/openai/v1/chat/completions"
CACHE = Path("data/cache/llm")
MINUTE, DAY = 60, 24 * 3600

# Limits per model on this account, with some headroom below 10 / 8K / 100 / 200K.
MAX_REQUESTS_PER_MINUTE = 8
MAX_TOKENS_PER_MINUTE = 7_800
MAX_REQUESTS_PER_DAY = 96
MAX_TOKENS_PER_DAY = 192_000


class LLMError(Exception):
    pass


class DailyLimitReached(LLMError):
    pass


class Groq:
    def __init__(self, cache: Path = CACHE, http: httpx.Client | None = None, sleep=time.sleep):
        load_dotenv()
        self.key = os.environ.get("GROQ_API_KEY", "").strip()
        self.cache = cache
        self.http = http or httpx.Client(timeout=120)
        self.sleep = sleep

    def ask[T: BaseModel](
        self,
        model: str,
        system: str,
        user: str,
        schema: type[T],
        *,
        max_tokens: int = 2500,
        effort: str = "low",
        temperature: float = 0.6,
        sample: int = 0,
    ) -> T:
        """Return the model's answer as `schema`. Change `sample` to get a fresh answer."""
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "reasoning_effort": effort,
            "max_completion_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": True,
                    "schema": schema.model_json_schema(),
                },
            },
        }
        digest = hashlib.sha256(json.dumps([body, sample], sort_keys=True).encode()).hexdigest()
        path = self.cache / f"{digest[:32]}.json"
        if path.exists():
            return schema.model_validate_json(path.read_text(encoding="utf-8"))
        content, answer = self._send(body, schema)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return answer

    def _send[T: BaseModel](self, body: dict, schema: type[T]) -> tuple[str, T]:
        if not self.key:
            raise LLMError("GROQ_API_KEY is missing: add it to .env")
        model = body["model"]
        # Groq reserves the full completion allowance up front, so count it too.
        prompt_size = sum(len(m["content"]) for m in body["messages"]) // 4
        estimate = prompt_size + body["max_completion_tokens"]
        problem = ""
        for attempt in range(6):
            self._wait_for_room(model, estimate)
            try:
                r = self.http.post(
                    API_URL, json=body, headers={"Authorization": f"Bearer {self.key}"}
                )
            except httpx.TransportError as e:
                problem = type(e).__name__
                self.sleep(2**attempt)
                continue
            if r.status_code == 200:
                data = r.json()
                self._record(model, _billed_tokens(data.get("usage", {})))
                content = data["choices"][0]["message"]["content"] or ""
                try:
                    return content, schema.model_validate_json(content)
                except ValidationError:
                    problem = f"unusable answer ({data['choices'][0].get('finish_reason')})"
                    continue
            # A 400 is an answer that was generated but came out malformed: it still costs tokens.
            self._record(model, estimate if r.status_code == 400 else 0)
            problem = f"{r.status_code} {_error_text(r)}"
            if "too large" in problem:  # waiting cannot help
                break
            if r.status_code == 429:
                wait = float(r.headers.get("retry-after", 30))
                if wait > 5 * MINUTE:
                    raise DailyLimitReached(
                        f"{model}: Groq asks to wait {wait / 60:.0f} minutes. "
                        "Run the same command again later; finished work is saved."
                    )
                self.sleep(wait + 1)
            elif r.status_code >= 500:
                self.sleep(2**attempt)
            elif r.status_code != 400:  # 400 can be a one-off badly formed answer
                break
        raise LLMError(f"{model} failed: {problem}")

    # Usage ledger: one [time, model, tokens] entry per request in the last 24 hours.

    def _ledger(self) -> list:
        path = self.cache / "usage.json"
        entries = json.loads(path.read_text()) if path.exists() else []
        return [e for e in entries if e[0] > time.time() - DAY]

    def _record(self, model: str, tokens: int) -> None:
        self.cache.mkdir(parents=True, exist_ok=True)
        entries = [*self._ledger(), [time.time(), model, tokens]]
        (self.cache / "usage.json").write_text(json.dumps(entries))

    def usage(self, model: str) -> tuple[int, int]:
        """Requests and tokens used in the last 24 hours."""
        mine = [e[2] for e in self._ledger() if e[1] == model]
        return len(mine), sum(mine)

    def _request_level(self, model: str) -> float:
        """Requests still counted against the daily limit.

        Groq hands the daily requests back steadily (100 a day is one every 14.4 minutes),
        as its x-ratelimit-reset-requests header shows, not all at once after 24 hours.
        """
        level, last = 0.0, 0.0
        for when in [e[0] for e in self._ledger() if e[1] == model] + [time.time()]:
            level = max(0.0, level - (when - last) * MAX_REQUESTS_PER_DAY / DAY) + 1
            last = when
        return level - 1

    def _wait_for_room(self, model: str, estimate: int) -> None:
        requests, tokens = self.usage(model)
        if self._request_level(model) > MAX_REQUESTS_PER_DAY - 1 or tokens + estimate > MAX_TOKENS_PER_DAY:
            raise DailyLimitReached(
                f"{model}: {requests} requests and {tokens} tokens used in 24 hours. "
                "Run the same command again later; finished work is saved."
            )
        while True:
            recent = [e for e in self._ledger() if e[1] == model and e[0] > time.time() - MINUTE]
            if not recent or (
                len(recent) < MAX_REQUESTS_PER_MINUTE
                and sum(e[2] for e in recent) + estimate <= MAX_TOKENS_PER_MINUTE
            ):
                return
            self.sleep(max(0.5, recent[0][0] + MINUTE - time.time()))


def _billed_tokens(usage: dict) -> int:
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return usage.get("total_tokens", 0) - cached


def _error_text(r: httpx.Response) -> str:
    try:
        return r.json()["error"]["message"][:300]
    except (ValueError, KeyError, TypeError):
        return r.reason_phrase
