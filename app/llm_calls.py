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

Only models that answered a real request (app/llm_model_check.py) are offered in the call pickers: the platform's
config lists models its local Azure resource doesn't have. A new model is checked before it is saved. Anyone may add
a fine-tuned model on Baseten (its key can only go to Baseten); any other endpoint (a local vLLM / llama.cpp /
Ollama server, ...) stays admin-only, since its base_url decides where a key goes.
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

from app.llm_model_check import BASETEN_KEY_ENV, ModelChecks, baseten_base_url, is_baseten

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
    proxy (tools/llm_proxy.py base URL), proxy_up() -> bool, platform_dir (the ai-agent-system checkout)."""
    router = APIRouter()
    history_file: Path = h.data_dir / ".llm_call_config_history.jsonl"
    checks = ModelChecks(h.platform_dir, h.proxy, h.data_dir, via_proxy)

    def overview(recent: int, check: bool = True) -> dict[str, Any]:
        """The platform's /dev/llm-calls, each model's base URL shown without the proxy's /via/ wrapping and with
        its check; models with no fresh check get one in the background."""
        _, o = call_platform("GET", f"?recent={recent}")
        models = (o or {}).get("models", []) if isinstance(o, dict) else []
        for m in models:
            if m.get("base_url"):
                m["base_url"], m["via_proxy"] = unvia(h.proxy, m["base_url"])
        if check:
            checks.schedule(models)
            for m in models:
                m["check"] = checks.view(m)
        return o or {}

    def candidate(key: str, body: dict[str, Any]) -> dict[str, Any]:
        """A model request as the overview would show it once saved, for checking it first."""
        real = unvia(h.proxy, (body.get("base_url") or "").strip())[0] or None
        env = (body.get("api_key_env") or "").strip() or None
        return {**body, "key": key, "base_url": real, "via_proxy": bool(real) and h.proxy_up(),
                "api_key_env": env, "api_key": f"env:{env}" if env else "shared"}

    def require_may_add(request: Request, body: dict[str, Any], key: str | None = None, models: list | None = None) -> None:
        """Admins may add any model; anyone else only a Baseten one, and may replace only a Baseten one."""
        if h.is_admin(request):
            return
        if not is_baseten(body):
            raise HTTPException(status_code=403, detail=(
                f"from this link only a Baseten model can be added (https://model-<id>.api.baseten.co/..., "
                f"openai_compatible, key {BASETEN_KEY_ENV}); other endpoints only in the viewer opened at localhost"))
        old = next((m for m in models or [] if m.get("key") == key), None)
        if old is not None and not (old.get("runtime") and is_baseten({**old, "api_key_env": old.get("api_key_env")})):
            raise HTTPException(status_code=403, detail=f"{key!r} is not a Baseten model added here; pick another key")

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
                "local": h.is_admin(request), "calls_editable": True, "baseten_key_env": BASETEN_KEY_ENV,
                "history": [e for e in hist if e.get("action") != "observed"][-30:][::-1],
                "now": datetime.now(timezone.utc).isoformat()}

    @router.put("/api/llm-calls/calls/{prompt_name}")
    async def api_set_call_model(prompt_name: str, request: Request):
        # open to every viewer user: it only picks among models the platform already has, so it cannot
        # send a key anywhere new (adding or editing a model stays admin-only below)
        body = await request.json()
        model = (body if isinstance(body, dict) else {}).get("model") or None
        if model is not None:
            o = overview(0, check=False)
            m = next((x for x in o.get("models", []) if x.get("key") == model), None)
            if m is None:
                raise HTTPException(status_code=400, detail=f"unknown model {model!r}: pick one of the platform's models")
            r = checks.result(m)
            if r is None or (not r["ok"] and checks.stale(m, time.time())):
                r = checks.check(m)
            if not r["ok"]:
                raise HTTPException(status_code=400, detail=f"{model} did not answer its check, so no call can use it: {r.get('error')}")
        call_platform("PUT", f"/calls/{quote(prompt_name, safe='')}", {"model": model})
        record("call", prompt_name, model)
        return {"ok": True}

    async def model_body(request: Request) -> dict[str, Any]:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="body must be a JSON object")
        if "api_key" in body:
            raise HTTPException(status_code=400, detail="send api_key_env (the variable's name), never the key itself")
        if body.get("extra_body"):
            try:
                if not isinstance(json.loads(body["extra_body"]), dict):
                    raise ValueError
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail="extra_body must be a JSON object")
        return body

    @router.post("/api/llm-calls/check")
    async def api_check_models(request: Request):
        """Check models again now (every one, or body {"key": ...}); results arrive with the next GET."""
        body = await request.json() if (await request.body()) else {}
        models = overview(0, check=False).get("models", [])
        key = (body or {}).get("key")
        return {"started": checks.schedule([m for m in models if not key or m.get("key") == key], force=True)}

    @router.post("/api/llm-calls/models/test")
    async def api_test_model(request: Request):
        """Check a model before saving it: body {key, ...the model request}."""
        body = await model_body(request)
        key = (body.pop("key", None) or "").strip() or "new-model"
        require_may_add(request, body)
        return checks.probe(candidate(key, body))

    @router.post("/api/llm-calls/models/discover")
    async def api_discover_models(request: Request):
        """The model ids an OpenAI-compatible endpoint serves, for the add form: body {base_url, provider_type,
        api_key_env} or {baseten_id}."""
        body = await model_body(request)
        if body.get("baseten_id"):
            body = {"base_url": baseten_base_url(str(body["baseten_id"]).strip()), "provider_type": "openai_compatible",
                    "api_key_env": BASETEN_KEY_ENV}
        if not (body.get("base_url") or "").strip():
            raise HTTPException(status_code=400, detail="base_url is required")
        require_may_add(request, body)
        try:
            return {"base_url": body["base_url"], "models": checks.list_models(candidate("probe", body))}
        except ValueError as e:
            raise HTTPException(status_code=502, detail=str(e))

    @router.put("/api/llm-calls/models/{key:path}")
    async def api_put_model(key: str, request: Request):
        body = await model_body(request)
        o = overview(0, check=False)
        require_may_add(request, body, key, o.get("models", []))
        if key in {m.get("key") for m in o.get("models", []) if not m.get("runtime")} | {o.get("default_model")}:
            raise HTTPException(status_code=400, detail=f"{key!r} is a model from application.properties; pick another key")
        # only a model that answers goes in: a broken one would fail every call that picks it
        r = checks.probe(candidate(key, body))
        if not r["ok"]:
            raise HTTPException(status_code=400, detail=f"not saved: {key} did not answer its check: {r.get('error')}")
        shown = {k: v for k, v in body.items() if v not in (None, "")}
        if isinstance(body.get("base_url"), str) and body["base_url"].strip():
            real = unvia(h.proxy, body["base_url"].strip())[0]
            # through the recording proxy only while it runs: a stopped proxy would fail every call of this model
            body = dict(body, base_url=via_proxy(h.proxy, real) if h.proxy_up() else real)
            shown["base_url"] = real
        call_platform("PUT", f"/models/{quote(key, safe='')}", body)
        record("model", key, shown)
        checks.schedule([m for m in overview(0, check=False).get("models", []) if m.get("key") == key], force=True)
        return {"ok": True, "check": r}

    @router.delete("/api/llm-calls/models/{key:path}")
    def api_delete_model(key: str, request: Request):
        h.require_local(request)
        call_platform("DELETE", f"/models/{quote(key, safe='')}")
        record("model_removed", key, None)
        checks.forget(key)
        return {"ok": True}

    @router.delete("/api/llm-calls/recent")
    def api_clear_recent(request: Request):
        h.require_local(request)
        call_platform("DELETE", "/recent")
        return {"ok": True}

    return router
