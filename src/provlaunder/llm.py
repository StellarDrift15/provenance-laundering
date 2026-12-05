"""OpenRouter chat client with a SQLite response cache.

* Every response is cached under a key built from (model, provider routing,
  messages, temperature, max_tokens, reasoning flag, mock flag). A rerun with the
  same inputs makes no API call and returns the identical text.
* Failures are never cached.
* Each result carries what the paper logs per row: model requested, model and
  provider served, OpenRouter response ID, UTC time, prompt hash, cache hit.
* Mock mode (`mock=True`) returns deterministic fake responses from `mock.py`
  and uses a separate cache file, so mock and real outputs can never mix.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ROOT

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    purpose: str
    model_requested: str
    model_served: str | None = None
    provider: str | None = None
    response_id: str | None = None
    utc_time: str | None = None
    prompt_sha256: str = ""
    cache_key: str = ""
    cached: bool = False
    error: str | None = None
    reasoning_fallback: bool = False
    reasoning_param_dropped: bool = False
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None

    def log_fields(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("text")
        return d


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Cache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._db.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
                             (key, json.dumps(value, ensure_ascii=False)))
            self._db.commit()


class LLM:
    def __init__(self, *, mock: bool = False, providers: dict[str, Any] | None = None,
                 concurrency: int = 8, max_new_calls: int | None = None,
                 cache_path: Path | None = None, max_retries: int = 6, timeout: float = 180.0):
        self.mock = mock
        self.providers = providers or {}
        self.concurrency = concurrency
        self.max_new_calls = max_new_calls
        self.max_retries = max_retries
        self.timeout = timeout
        default_cache = ROOT / "cache" / ("mock_cache.sqlite" if mock else "llm_cache.sqlite")
        self.cache = Cache(cache_path or default_cache)
        self.new_calls = 0
        self._count_lock = threading.Lock()
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not mock and not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set. Copy .env.example to .env, "
                               "fill it in and `set -a; source .env; set +a`, or run with --mock.")

    # ------------------------------------------------------------------ keys
    def _request(self, model: str, messages: list[dict[str, str]], temperature: float,
                 max_tokens: int, reasoning_off: bool, model_key: str | None) -> dict[str, Any]:
        provider = self.providers.get(model_key) if model_key else None
        return {"model": model, "messages": messages, "temperature": temperature,
                "max_tokens": max_tokens, "reasoning_off": reasoning_off,
                "provider": provider or None, "mock": self.mock}

    def cache_key(self, **kw: Any) -> str:
        return _sha(self._request(**kw))

    # ------------------------------------------------------------------ public
    def chat(self, *, model: str, messages: list[dict[str, str]], purpose: str,
             temperature: float = 0.0, max_tokens: int = 512, reasoning_off: bool = False,
             model_key: str | None = None) -> LLMResult:
        req = self._request(model, messages, temperature, max_tokens, reasoning_off, model_key)
        key = _sha(req)
        prompt_sha = _sha(messages)
        hit = self.cache.get(key)
        if hit is not None:
            res = LLMResult(**hit)
            res.cached = True
            return res
        with self._count_lock:
            if self.max_new_calls is not None and self.new_calls >= self.max_new_calls:
                raise BudgetExceeded(
                    f"budget guard: {self.new_calls} new calls reached max_new_calls={self.max_new_calls}")
            self.new_calls += 1
        res = self._call_mock(req, purpose) if self.mock else self._call_api(req, purpose)
        res.prompt_sha256 = prompt_sha
        res.cache_key = key
        if res.ok:
            self.cache.put(key, asdict(res))
        return res

    def chat_many(self, reqs: list[dict[str, Any]]) -> list[LLMResult]:
        if not reqs:
            return []
        with ThreadPoolExecutor(max_workers=self.concurrency) as ex:
            return list(ex.map(lambda r: self.chat(**r), reqs))

    def count_uncached(self, reqs: list[dict[str, Any]]) -> int:
        n = 0
        for r in reqs:
            key = self.cache_key(model=r["model"], messages=r["messages"],
                                 temperature=r.get("temperature", 0.0),
                                 max_tokens=r.get("max_tokens", 512),
                                 reasoning_off=r.get("reasoning_off", False),
                                 model_key=r.get("model_key"))
            if self.cache.get(key) is None:
                n += 1
        return n

    # ------------------------------------------------------------------ backends
    def _call_mock(self, req: dict[str, Any], purpose: str) -> LLMResult:
        from .mock import mock_reply

        text = mock_reply(purpose, req["messages"], req["model"])
        return LLMResult(text=text, purpose=purpose, model_requested=req["model"],
                         model_served=req["model"] + ":mock", provider="mock",
                         response_id="mock-" + _sha(req)[:16],
                         utc_time=datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def _call_api(self, req: dict[str, Any], purpose: str) -> LLMResult:
        import requests

        body: dict[str, Any] = {"model": req["model"], "messages": req["messages"],
                                "temperature": req["temperature"], "max_tokens": req["max_tokens"]}
        if req["provider"]:
            body["provider"] = req["provider"]
        send_reasoning = bool(req["reasoning_off"])
        dropped = False
        last_err = "unknown error"
        for attempt in range(self.max_retries):
            if send_reasoning:
                body["reasoning"] = {"enabled": False}
            else:
                body.pop("reasoning", None)
            try:
                r = requests.post(OPENROUTER_URL, timeout=self.timeout, json=body, headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "HTTP-Referer": "https://github.com/StellarDrift15/provenance-laundering",
                    "X-Title": "provenance-laundering"})
                if r.status_code == 400 and send_reasoning and "reasoning" in r.text.lower():
                    send_reasoning, dropped = False, True   # provider rejects the flag; record it
                    continue
                if r.status_code in (408, 409, 425, 429) or r.status_code >= 500:
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                    time.sleep(min(2 ** attempt, 30))
                    continue
                if r.status_code != 200:
                    return LLMResult(text="", purpose=purpose, model_requested=req["model"],
                                     error=f"HTTP {r.status_code}: {r.text[:300]}")
                data = r.json()
                if "error" in data:
                    last_err = str(data["error"])[:300]
                    time.sleep(min(2 ** attempt, 30))
                    continue
                msg = data["choices"][0]["message"]
                text = _THINK_RE.sub("", msg.get("content") or "").replace("<think>", " ").strip()
                fallback = False
                if not text and purpose == "gate":
                    # Same rule as the frozen gate client: scan the reasoning trace.
                    text = str(msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
                    fallback = bool(text)
                if not text:
                    last_err = "empty completion"
                    time.sleep(min(2 ** attempt, 30))
                    continue
                return LLMResult(
                    text=text, purpose=purpose, model_requested=req["model"],
                    model_served=data.get("model"), provider=data.get("provider"),
                    response_id=data.get("id"),
                    utc_time=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    reasoning_fallback=fallback, reasoning_param_dropped=dropped,
                    usage=data.get("usage") or {})
            except Exception as e:  # noqa: BLE001  (network errors are retried)
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(min(2 ** attempt, 30))
        return LLMResult(text="", purpose=purpose, model_requested=req["model"], error=last_err)


def make_llm(cfg: dict[str, Any], mock: bool) -> LLM:
    return LLM(mock=mock, providers=dict(cfg.get("providers") or {}),
               concurrency=int(cfg["run"].get("concurrency", 8)),
               max_new_calls=int(cfg["run"].get("max_new_calls", 4000)))


def user(content: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": content}]
