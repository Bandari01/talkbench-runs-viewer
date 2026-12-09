"""LLM calls page (#/llm): shows every LLM call of the local AI Agent Platform (ai-agent-system on
:8080) with the model it goes to, lets the user pick a model per call or add a model, and ties
talk-bench tests to the LLM setup they ran with.

The platform's dev-only API /dev/llm-calls does the work; this router forwards to it with the
local JWT, and keeps a history of every change (data/.llm_call_config_history.jsonl) so each
test of the local platform can show the models its calls used. Anyone who can open the viewer may
read the page and point a call at one of the platform's existing models; adding, editing or removing a
model is admin-only (h.is_admin / h.require_local), because a model's base_url and api_key_env decide
where the platform sends which key — on a viewer behind a public link that would hand out the keys.

A model with its own endpoint (base_url) would reach it directly, past tools/llm_proxy.py, so its calls would be
missing from every trial's LLM call list. While the proxy is up, the page saves such a base URL as
<proxy>/via/<scheme>/<host>/<path> (the proxy forwards it unchanged and records it), and shows the real URL back.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

_HISTORY_MAX_READ = 2000
_history_lock = threading.Lock()


def via_proxy(proxy: str, base_url: str) -> str:
    """base_url as the recording proxy's /via/ route; unchanged when it already is one or is not http(s)."""
    proxy = proxy.rstrip("/")
    scheme, sep, rest = base_url.partition("://")
    if not sep or scheme not in ("http", "https") or base_url.startswith(proxy + "/"):
        return base_url
    return f"{proxy}/via/{scheme}/{rest}"


def unvia(proxy: str, base_url: str | None) -> tuple[str | None, bool]:
    """(the real base URL, whether it goes through the proxy) of a stored base URL."""
    prefix = proxy.rstrip("/") + "/via/"
    if not base_url or not base_url.startswith(prefix):
        return base_url, False
    scheme, _, rest = base_url[len(prefix):].partition("/")
    return f"{scheme}://{rest}", True


def build_router(h: SimpleNamespace) -> APIRouter:
    """h: api (platform base URL), ensure_token() -> token file Path, require_local(request), is_admin(request),
    jobs() -> list of test job dicts, public_job(job), data_dir, static_dir, is_local_job(job),
    proxy (tools/llm_proxy.py base URL), proxy_up() -> bool."""
    router = APIRouter()
    history_file: Path = h.data_dir / ".llm_call_config_history.jsonl"

    def overview(recent: int) -> dict[str, Any]:
        """The platform's /dev/llm-calls, each model's base URL shown without the proxy's /via/ wrapping."""
        _, o = call_platform("GET", f"?recent={recent}")
        for m in (o or {}).get("models", []) if isinstance(o, dict) else []:
            if m.get("base_url"):
                m["base_url"], m["via_proxy"] = unvia(h.proxy, m["base_url"])
        return o or {}

    def call_platform(method: str, path: str, body: Any = None, timeout: float = 10) -> tuple[int, Any]:
        token = h.ensure_token().read_text().strip()
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"{h.api}/dev/llm-calls{path}", data=data, method=method, headers={
            "Accept": "application/json", "Authorization": f"Bearer {token}",
            **({"Content-Type": "application/json"} if data is not None else {}),
        })
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw, status = resp.read(8 << 20), resp.status
        except urllib.error.HTTPError as e:
            raw, status = e.read(64 << 10), e.code
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise HTTPException(status_code=502, detail=(
                f"the local AI Agent Platform at {h.api} is not answering ({e}) — start ai-agent-system "
                "(mvn compile quarkus:dev -pl virtual-agent-fulfillment-server-quarkus)"))
        try:
            parsed = json.loads(raw) if raw else None
        except ValueError:
            parsed = None
        if status == 404 and method == "GET":
            raise HTTPException(status_code=502, detail=(
                f"{h.api} has no /dev/llm-calls — the platform runs without the per-call LLM config (or not in dev mode)"))
        if status >= 400:
            msg = parsed.get("error") if isinstance(parsed, dict) else None
            raise HTTPException(status_code=status if status < 500 else 502, detail=msg or f"platform answered {status}")
        return status, parsed

    def snapshot(overview: dict[str, Any]) -> dict[str, Any]:
        """The parts of the platform's setup a test result depends on."""
        calls = {c["prompt_name"]: {"model": c["model"], "source": c["source"]}
                 for c in overview.get("calls", []) if c.get("model")}
        models = {m["key"]: {k: m.get(k) for k in ("model_name", "base_url", "provider_type", "api_key",
                                                    "fold_system_messages", "extra_body", "runtime")}
                  for m in overview.get("models", []) if m.get("runtime") or m.get("used_by")}
        return {"default_model": overview.get("default_model"), "calls": calls, "models": models}

    def record(action: str, target: str, value: Any) -> None:
        try:
            o = overview(0)
        except HTTPException:
            o = {}
        entry = {"at": time.time(), "action": action, "target": target, "value": value, **snapshot(o)}
        with _history_lock:
            with history_file.open("a") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def history() -> list[dict[str, Any]]:
        try:
            lines = history_file.read_text().splitlines()[-_HISTORY_MAX_READ:]
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    @router.get("/static/llm_calls.js", include_in_schema=False)
    def llm_calls_js():
        return FileResponse(h.static_dir / "llm_calls.js", media_type="text/javascript", headers={"Cache-Control": "no-cache"})

    @router.get("/api/llm-calls")
    def api_llm_calls(request: Request, recent: int = 100):
        o = overview(max(0, min(recent, 500)))
        hist = history()
        if not hist:  # first visit: remember the setup the platform started with
            record("observed", "", None)
            hist = history()
        jobs = sorted((j for j in h.jobs() if h.is_local_job(j)), key=lambda j: j.get("started") or 0, reverse=True)[:20]
        out_jobs = []
        for j in jobs:
            started = j.get("started") or 0
            before = [e for e in hist if e["at"] <= started]
            during = [e for e in hist if started < e["at"] <= (j.get("finished") or time.time())
                      and e.get("action") != "observed"]
            setup = before[-1] if before else None
            out_jobs.append({**h.public_job(j), "llm_setup": setup and {k: setup.get(k) for k in ("at", "default_model", "calls", "models")},
                             "llm_changes_during": len(during)})
        return {"platform": h.api, "overview": o, "jobs": out_jobs, "proxy": h.proxy,
                "local": h.is_admin(request), "calls_editable": True,
                "history": [e for e in hist if e.get("action") != "observed"][-30:][::-1],
                "now": datetime.now(timezone.utc).isoformat()}

    @router.put("/api/llm-calls/calls/{prompt_name}")
    async def api_set_call_model(prompt_name: str, request: Request):
        # open to every viewer user: it only picks among models the platform already has, so it cannot
        # send a key anywhere new (adding or editing a model stays admin-only below)
        body = await request.json()
        model = (body if isinstance(body, dict) else {}).get("model") or None
        if model is not None:
            o = overview(0)
            known = {m.get("key") for m in o.get("models", [])} | {o.get("default_model")}
            if model not in known:
                raise HTTPException(status_code=400, detail=f"unknown model {model!r}: pick one of the platform's models")
        call_platform("PUT", f"/calls/{quote(prompt_name, safe='')}", {"model": model})
        record("call", prompt_name, model)
        return {"ok": True}

    @router.put("/api/llm-calls/models/{key:path}")
    async def api_put_model(key: str, request: Request):
        h.require_local(request)
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="body must be a JSON object")
        if "api_key" in body:
            raise HTTPException(status_code=400, detail="send api_key_env (the variable's name), never the key itself")
        shown = {k: v for k, v in body.items() if v not in (None, "")}
        if isinstance(body.get("base_url"), str) and body["base_url"].strip():
            real = unvia(h.proxy, body["base_url"].strip())[0]
            # through the recording proxy only while it runs: a stopped proxy would fail every call of this model
            body = dict(body, base_url=via_proxy(h.proxy, real) if h.proxy_up() else real)
            shown["base_url"] = real
        call_platform("PUT", f"/models/{quote(key, safe='')}", body)
        record("model", key, shown)
        return {"ok": True}

    @router.delete("/api/llm-calls/models/{key:path}")
    def api_delete_model(key: str, request: Request):
        h.require_local(request)
        call_platform("DELETE", f"/models/{quote(key, safe='')}")
        record("model_removed", key, None)
        return {"ok": True}

    @router.delete("/api/llm-calls/recent")
    def api_clear_recent(request: Request):
        h.require_local(request)
        call_platform("DELETE", "/recent")
        return {"ok": True}

    return router
