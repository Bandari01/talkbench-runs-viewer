"""Model checks for the LLM calls page: a model is offered in the call pickers only once one real request to it,
made the way the platform makes it, came back with an answer.

ai-agent-system's application.properties lists models (Qwen/*, inception/*, ...) that exist on Talkdesk's own
endpoints but not on the Azure resource a local platform uses, so picking one fails every call it gets. The
platform has no "does this model answer" API, so the viewer sends the request itself, shaped like
OfficialOpenAiInvokerImpl's: same base URL (the recording proxy, a /via/ URL or the model's own endpoint), same
key (read from the platform's .env by variable name, never stored or shown), same wire model name, and the
model's max tokens, temperature, reasoning effort, thinking-mode switch and extra body, plus one function tool,
since every agent call carries tools (gpt-6* on /chat/completions, for one, rejects them). A request through the
proxy carries x-llm-proxy-no-record, so checks never show up among a trial's LLM calls.

Results live in <data>/.llm_model_checks.json keyed by model, each with a fingerprint of the settings it was made
with: editing a model makes it unchecked again. A good result is trusted for OK_TTL, a failure is retried after
FAIL_TTL (TRANSIENT_TTL when it looked like throttling or a timeout).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from dotenv import dotenv_values

PLATFORM_ENV = "virtual-agent-fulfillment-server-quarkus/.env"
AZURE_API_VERSION = "2025-03-01-preview"  # the platform's AzureOpenAIServiceVersion.getV2025_03_01_PREVIEW()
# application.properties defaults the checks need when the platform .env does not set them
DEFAULT_API_BASE = "https://qa-us-east-2.openai.azure.com/"
DEFAULT_MAX_TOKENS = 1000
DEFAULT_TIMEOUT_S = 10
NO_RECORD_HEADER = "x-llm-proxy-no-record"  # tools/llm_proxy.py forwards it like any call but writes no record

OK_TTL = 12 * 3600
FAIL_TTL = 3600
TRANSIENT_TTL = 300

# A fine-tuned model on Baseten: the one kind of model anyone may add from the public link. The key it names
# (BASETEN_KEY_ENV) can only go to Baseten, so a bad entry can't send a key anywhere else.
BASETEN_HOST = re.compile(r"model-[a-z0-9]+\.api\.baseten\.co")
BASETEN_KEY_ENV = "BASETEN_API_KEY"

_PROBE_TOOL = {"type": "function", "function": {
    "name": "report_status", "description": "Report that the model is reachable.",
    "parameters": {"type": "object", "properties": {"status": {"type": "string", "enum": ["ok"]}},
                   "required": ["status"], "additionalProperties": False}}}
_PROBE_MESSAGES = [
    {"role": "system", "content": "You are a connectivity check. Answer only by calling the report_status tool."},
    {"role": "user", "content": 'Call report_status with status "ok".'},
]


def is_baseten(body: dict[str, Any]) -> bool:
    """Whether a model request is a plain Baseten model: https on a model-<id>.api.baseten.co host, the
    OpenAI-compatible provider and BASETEN_KEY_ENV for its key."""
    u = urlsplit((body.get("base_url") or "").strip())
    return (u.scheme == "https" and bool(BASETEN_HOST.fullmatch(u.hostname or "")) and not u.port and not u.username
            and (body.get("provider_type") or "") == "openai_compatible" and (body.get("api_key_env") or "") == BASETEN_KEY_ENV)


def baseten_base_url(model_id: str) -> str:
    return f"https://model-{model_id}.api.baseten.co/environments/production/sync/v1"


def fingerprint(m: dict[str, Any]) -> str:
    keys = ("model_name", "base_url", "provider_type", "api_key", "api_key_env", "fold_system_messages", "extra_body",
            "max_completion_tokens", "temperature", "ignore_temperature", "reasoning_effort", "disable_thinking_mode")
    return hashlib.sha1(json.dumps({k: m.get(k) for k in keys}, sort_keys=True).encode()).hexdigest()[:12]


class ModelChecks:
    """platform_dir: the ai-agent-system checkout (its .env holds the keys); proxy: the recording proxy's base URL
    (a model's /via/ base URL is rebuilt on it); data_dir: where the results file lives."""

    def __init__(self, platform_dir: Path, proxy: str, data_dir: Path, via: Callable[[str, str], str]):
        self.platform_dir, self.proxy, self.via = platform_dir, proxy.rstrip("/"), via
        self.file = data_dir / ".llm_model_checks.json"
        self._lock = threading.Lock()
        self._running: set[str] = set()
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="llm-check")
        try:
            self._results: dict[str, dict[str, Any]] = json.loads(self.file.read_text())
        except (OSError, ValueError):
            self._results = {}

    # ---- the platform's settings ----

    def env(self) -> dict[str, str]:
        """The platform's .env over this process's environment (its key variables live in the .env)."""
        vals = {k: v for k, v in dotenv_values(self.platform_dir / PLATFORM_ENV).items() if v is not None}
        return {**os.environ, **vals}

    def request_for(self, m: dict[str, Any], env: dict[str, str] | None = None) -> tuple[str, dict[str, str], dict[str, Any], float]:
        """(url, headers, body, timeout) of the request the platform would send to model m (an overview model view,
        base_url already shown without the proxy's /via/ wrapping, plus its via_proxy flag)."""
        env = env if env is not None else self.env()
        own = (m.get("base_url") or "").strip()
        if own:
            base = self.via(self.proxy, own) if m.get("via_proxy") else own
        else:
            base = env.get("OPENAI_API_BASE") or DEFAULT_API_BASE
        provider = (m.get("provider_type") or env.get("LLM_PROVIDER_TYPE") or "azure").lower()
        key_env = m.get("api_key_env") or ((m.get("api_key") or "")[4:] if (m.get("api_key") or "").startswith("env:") else "")
        if key_env:
            key = env.get(key_env)
            if not key:
                raise ValueError(f"the platform has no {key_env} (not in its .env or environment)")
        elif m.get("api_key") == "own":
            raise ValueError("its key is set in application.properties; the viewer can't read it to check the model")
        else:
            key = env.get("OPENAI_KEY") or ""
            if not key:
                raise ValueError("the platform .env has no OPENAI_KEY")
        wire = m.get("model_name") or m["key"]
        base = base.rstrip("/")
        if provider == "azure":
            host = urlsplit(base).hostname or ""
            url = (f"{base}/openai/deployments/{wire}/chat/completions?api-version={AZURE_API_VERSION}"
                   if host.endswith(".openai.azure.com") else f"{base}/chat/completions")
            headers = {"api-key": key}
        else:
            url, headers = f"{base}/chat/completions", {"Authorization": f"Bearer {key}"}
        body: dict[str, Any] = {"model": wire, "messages": _PROBE_MESSAGES, "tools": [_PROBE_TOOL],
                                "max_completion_tokens": m.get("max_completion_tokens") or DEFAULT_MAX_TOKENS}
        if not m.get("ignore_temperature"):
            body["temperature"] = m["temperature"] if m.get("temperature") is not None else 0.0
        if m.get("reasoning_effort"):
            body["reasoning_effort"] = m["reasoning_effort"].lower()
        if m.get("disable_thinking_mode"):
            body["chat_template_kwargs"] = {"enable_thinking": False, "preserve_thinking": False}
        if m.get("extra_body"):
            extra = json.loads(m["extra_body"])
            if not isinstance(extra, dict):
                raise ValueError("extra_body must be a JSON object")
            body.update(extra)
        headers.update({"Content-Type": "application/json", NO_RECORD_HEADER: "1"})
        timeout = max(float(m.get("timeout_seconds") or DEFAULT_TIMEOUT_S), 30.0)
        return url, headers, body, timeout

    # ---- one check ----

    def probe(self, m: dict[str, Any]) -> dict[str, Any]:
        """Send model m one request; {ok, at, ms, status, error, transient, tool_call, answered_by, fp}."""
        out: dict[str, Any] = {"at": time.time(), "fp": fingerprint(m)}
        try:
            url, headers, body, timeout = self.request_for(m)
        except (ValueError, KeyError) as e:
            return {**out, "ok": False, "error": str(e), "transient": False}
        t0 = time.monotonic()
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        status, raw = None, b""
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status, raw = resp.status, resp.read(4 << 20)
        except urllib.error.HTTPError as e:
            status, raw = e.code, e.read(64 << 10)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            return {**out, "ok": False, "ms": round((time.monotonic() - t0) * 1000), "transient": True,
                    "error": f"no answer from {urlsplit(url).netloc}: {reason}"}
        out["ms"], out["status"] = round((time.monotonic() - t0) * 1000), status
        try:
            data = json.loads(raw) if raw else None
        except ValueError:
            data = None
        if status != 200:
            msg = _error_text(data) or raw.decode("utf-8", "replace")[:300] or f"HTTP {status}"
            if status == 404:
                msg = f"{body['model']!r} does not exist there ({msg})"
            return {**out, "ok": False, "error": f"HTTP {status}: {msg}", "transient": status in (408, 429, 502, 503, 504)}
        choice = ((data or {}).get("choices") or [None])[0] if isinstance(data, dict) else None
        msg = (choice or {}).get("message") or {}
        calls = msg.get("tool_calls") or []
        if not choice or (not calls and not (msg.get("content") or "").strip()):
            why = "the answer was cut off at max tokens (thinking mode?)" if (choice or {}).get("finish_reason") == "length" else "an empty answer"
            return {**out, "ok": False, "error": f"HTTP 200 but {why}", "transient": False}
        return {**out, "ok": True, "tool_call": bool(calls), "answered_by": (data or {}).get("model")}

    # ---- results ----

    def result(self, m: dict[str, Any]) -> dict[str, Any] | None:
        """The stored check of model m, or None when it has none for its current settings."""
        r = self._results.get(m["key"])
        return r if r and r.get("fp") == fingerprint(m) else None

    def view(self, m: dict[str, Any]) -> dict[str, Any]:
        """What the page shows: state ok / failed / checking / unchecked, with the stored result."""
        r = self.result(m)
        state = "checking" if m["key"] in self._running else ("ok" if r and r["ok"] else "failed" if r else "unchecked")
        return {"state": state, **({k: r.get(k) for k in ("at", "ms", "status", "error", "tool_call", "answered_by", "ok")} if r else {})}

    def stale(self, m: dict[str, Any], now: float) -> bool:
        r = self.result(m)
        if not r:
            return True
        ttl = OK_TTL if r["ok"] else TRANSIENT_TTL if r.get("transient") else FAIL_TTL
        return now - r["at"] > ttl

    def check(self, m: dict[str, Any]) -> dict[str, Any]:
        """Check model m now (blocking) and store the result."""
        with self._lock:
            self._running.add(m["key"])
        try:
            r = self.probe(m)
            with self._lock:
                self._results[m["key"]] = r
                self._save()
            return r
        finally:
            with self._lock:
                self._running.discard(m["key"])

    def schedule(self, models: list[dict[str, Any]], force: bool = False) -> int:
        """Check, in the background, every model with no fresh result (every one with force); how many started."""
        now, started = time.time(), 0
        with self._lock:
            todo = [m for m in models if m["key"] not in self._running and (force or self.stale(m, now))]
            for m in todo:
                self._running.add(m["key"])
        for m in todo:
            self._pool.submit(self._run, dict(m))
            started += 1
        return started

    def _run(self, m: dict[str, Any]) -> None:
        try:
            r = self.probe(m)
        except Exception as e:  # noqa: BLE001 - a check must never leave the model stuck in "checking"
            r = {"at": time.time(), "fp": fingerprint(m), "ok": False, "error": f"check failed: {e}", "transient": True}
        with self._lock:
            self._results[m["key"]] = r
            self._running.discard(m["key"])
            self._save()

    def forget(self, key: str) -> None:
        with self._lock:
            if self._results.pop(key, None) is not None:
                self._save()

    def _save(self) -> None:
        tmp = self.file.with_name(self.file.name + ".tmp")
        try:
            tmp.write_text(json.dumps(self._results, indent=1, ensure_ascii=False))
            os.replace(tmp, self.file)
        except OSError:
            pass

    # ---- the add-model form's "Find models" ----

    def list_models(self, m: dict[str, Any]) -> list[str]:
        """The model ids an OpenAI-compatible endpoint serves (GET <base>/models), for the add-model form."""
        url, headers, _, _ = self.request_for({**m, "key": m.get("key") or "probe"})
        url = url.rsplit("/chat/completions", 1)[0] + "/models"
        headers.pop("Content-Type", None)
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read(4 << 20))
        except urllib.error.HTTPError as e:
            raise ValueError(f"{urlsplit(url).netloc} answered {e.code}: {_error_text(_json(e.read(64 << 10))) or e.reason}")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            raise ValueError(f"no model list from {urlsplit(url).netloc}: {getattr(e, 'reason', e)}")
        items = data.get("data") if isinstance(data, dict) else data
        return [x["id"] for x in items or [] if isinstance(x, dict) and x.get("id")]


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return None


def _error_text(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    err = data.get("error")
    if isinstance(err, dict):
        return str(err.get("message") or err.get("code") or err)[:400]
    return str(err or data.get("message") or data.get("detail") or "")[:400] or None
