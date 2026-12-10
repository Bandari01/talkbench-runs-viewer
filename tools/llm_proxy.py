# /// script
# requires-python = ">=3.11"
# dependencies = ["aiohttp>=3.9,<4"]
# ///
"""Recording proxy for the LLM calls a local agent platform makes to Azure OpenAI.

Point the platform's OpenAI base URL at this proxy (for ai-agent-system: OPENAI_API_BASE in the
Quarkus module's .env). Every request is forwarded to --upstream unchanged in content, streamed
back as it arrives, and written as one JSON file per call to
<out>/<YYYYMMDD>/<HHMMSS.mmm>-<id>.json with the request body (the prompt), the response (for a
streamed call, the content, tool calls, finish reason and usage rebuilt from the SSE chunks),
time to first byte and total latency. ai-agent-system names each call's conversation in x-va-interaction-id /
x-va-session-id headers (recorded as interaction_id / session_id, not passed on), which the viewer files calls under
their trial by; calls without them are matched to a trial by time.

The API key passes through from the caller's request (api-key or Authorization: Bearer) and is
never written. A path that is not already Azure-shaped (/openai/...) — what the OpenAI Java SDK
sends to a non-Azure host — is mapped to /openai/deployments/<body.model>/<path>?api-version=...

A model with its own OpenAI-compatible endpoint (Baseten, vLLM, ...) is recorded too when its base URL points
here as /via/<scheme>/<host>/<path>: the call goes to <scheme>://<host>/<path> unchanged, Authorization header
included, and its record says "upstream": "<host>". The viewer's LLM calls page sets those base URLs.

    uv run --script tools/llm_proxy.py --upstream https://<resource>.openai.azure.com --port 8399
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import (ClientOSError, ClientSession, ClientTimeout, ServerDisconnectedError, TCPConnector,
                     TraceConfig, web)

PASS_HEADERS = ("content-type", "accept", "user-agent", "openai-beta")
# ai-agent-system names the conversation a call belongs to (OfficialOpenAiInvokerImpl.tagConversation): recorded, so the
# viewer files each call under its trial when several conversations run at once; never passed on
CONVERSATION_HEADERS = {"x-va-interaction-id": "interaction_id", "x-va-session-id": "session_id"}
# sent by the viewer's LLM calls page when it checks that a model answers: forwarded like any call, never recorded
NO_RECORD_HEADER = "x-llm-proxy-no-record"


VIA_PREFIX = "/via/"


def _via(path_qs: str) -> tuple[str, str] | None:
    """(target URL, host) of a /via/<scheme>/<host>/<path> call, else None."""
    if not path_qs.startswith(VIA_PREFIX):
        return None
    scheme, _, rest = path_qs[len(VIA_PREFIX):].partition("/")
    host = rest.split("/", 1)[0].split("?", 1)[0]
    if scheme not in ("http", "https") or not host:
        return None
    return f"{scheme}://{rest}", host


def _target(upstream: str, path_qs: str, path: str, query: dict, body: dict | None, api_version: str) -> str:
    if path.startswith("/openai/"):
        return upstream + path_qs
    model = (body or {}).get("model")
    if not model:
        return upstream + "/openai" + path_qs
    q = dict(query)
    q.setdefault("api-version", api_version)
    qs = "&".join(f"{k}={v}" for k, v in q.items())
    return f"{upstream}/openai/deployments/{model}{path}?{qs}"


def _rebuild_stream(raw: bytes) -> dict:
    """Merge chat.completion.chunk events into one message: content, tool calls, finish reason, usage."""
    content, tool_calls, finish, usage, model, chunks = [], {}, None, None, None, 0
    for line in raw.decode("utf-8", "replace").splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            ev = json.loads(data)
        except ValueError:
            continue
        chunks += 1
        model = ev.get("model") or model
        usage = ev.get("usage") or usage
        for ch in ev.get("choices") or []:
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                slot = tool_calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
            finish = ch.get("finish_reason") or finish
    return {"content": "".join(content) or None, "tool_calls": [tool_calls[i] for i in sorted(tool_calls)],
            "finish_reason": finish, "usage": usage, "model": model, "chunks": chunks}


def _summarize_json(resp: dict) -> dict:
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    return {"content": msg.get("content"),
            "tool_calls": [{"id": tc.get("id"), "name": (tc.get("function") or {}).get("name"),
                            "arguments": (tc.get("function") or {}).get("arguments")}
                           for tc in msg.get("tool_calls") or []],
            "finish_reason": choice.get("finish_reason"), "usage": resp.get("usage"), "model": resp.get("model")}


def _retry_after(headers, n: int) -> float:
    """Seconds to wait after a 429: Azure's retry-after-ms / retry-after when given, else 1, 2, 4, 8 s."""
    for h, scale in (("retry-after-ms", 0.001), ("x-ms-retry-after-ms", 0.001), ("retry-after", 1.0)):
        try:
            v = float(headers.get(h, "")) * scale
        except ValueError:
            continue
        if v > 0:
            return min(v + 0.25, 20.0)
    return float(min(2 ** n, 8))


def _trace_config() -> TraceConfig:
    """Note per call whether it reused a pooled connection to Azure or paid for a new TCP + TLS handshake."""
    tc = TraceConfig()

    async def create_start(session, ctx, params):
        if isinstance(ctx.trace_request_ctx, dict):
            ctx.trace_request_ctx["connect_started"] = time.time()

    async def create_end(session, ctx, params):
        if isinstance(ctx.trace_request_ctx, dict):
            rc = ctx.trace_request_ctx
            rc["conn_reused"] = False
            rc["connect_ms"] = round((time.time() - rc.get("connect_started", time.time())) * 1000, 1)

    async def reuse(session, ctx, params):
        if isinstance(ctx.trace_request_ctx, dict):
            ctx.trace_request_ctx["conn_reused"] = True

    tc.on_connection_create_start.append(create_start)
    tc.on_connection_create_end.append(create_end)
    tc.on_connection_reuseconn.append(reuse)
    return tc


def _limit_headers(headers) -> dict:
    """Azure's rate-limit view of a response: x-ratelimit-* (limit, remaining, reset) and retry-after*."""
    return {k.lower(): v for k, v in headers.items() if k.lower().startswith(("x-ratelimit-", "retry-after", "x-ms-retry-after"))}


def _check_caller(request, record: dict) -> None:
    """Stop retrying a call whose caller already gave up (ai-agent-system times out after ~20 s and sends a fresh
    request): retrying the abandoned one only spends quota the new one needs and feeds a 429 storm."""
    if request.transport is None or request.transport.is_closing():
        record["abandoned_after_429"] = True
        raise ConnectionResetError("caller disconnected while waiting out a 429")


async def _while_caller_waits(request, aw, record: dict, stage: str):
    """Await aw, but give up as soon as the caller hangs up.

    aiohttp (>= 3.9) keeps running a handler after its client disconnects, so without this a call the
    platform already abandoned (its own timeout is 35 s) would keep its --max-inflight slot until the
    upstream answers or the 600 s session timeout hits. On 2026-12-10 two hung Baseten calls held both
    slots that way for 10 minutes and every gpt-5.6-luna call queued behind them, so no voice session
    got a greeting."""
    task = asyncio.ensure_future(aw)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=0.5)
            if done:
                return task.result()
            if request.transport is None or request.transport.is_closing():
                record["abandoned"] = stage
                raise ConnectionResetError(f"caller disconnected while {stage}")
    finally:
        if not task.done():
            task.cancel()


def make_app(upstream: str, out: Path, api_version: str, keepalive_s: float = 120.0,
             rate_limit_wait_s: float = 30.0, max_inflight: int = 0) -> web.Application:
    upstream = upstream.rstrip("/")
    # At most this many calls sent to Azure and not yet accepted (waiting out 429s count); the rest queue here.
    gate = asyncio.Semaphore(max_inflight) if max_inflight > 0 else None

    async def on_startup(app: web.Application) -> None:
        # One session for the proxy's lifetime, so calls share pooled keep-alive connections. aiohttp's default
        # closes a connection after 15 s idle, shorter than the pause between a caller's turns, and every reconnect
        # costs a TCP + TLS handshake (~0.9 s at 300 ms RTT to East US 2).
        connector = TCPConnector(keepalive_timeout=keepalive_s, limit=32, enable_cleanup_closed=True)
        app["http"] = ClientSession(connector=connector, timeout=ClientTimeout(total=600, sock_connect=15),
                                    auto_decompress=True, trace_configs=[_trace_config()])

    async def on_cleanup(app: web.Application) -> None:
        await app["http"].close()

    async def handle(request: web.Request) -> web.StreamResponse:
        started = time.time()
        raw_body = await request.read()
        try:
            body = json.loads(raw_body) if raw_body else None
        except ValueError:
            body = None
        via = _via(request.raw_path)
        headers = {k: v for k, v in request.headers.items() if k.lower() in PASS_HEADERS}
        if via:  # a model's own endpoint: its auth header goes through as the caller sent it
            url = via[0]
            headers.update({k: v for k, v in request.headers.items() if k.lower() in ("authorization", "api-key")})
        else:
            url = _target(upstream, request.path_qs, request.path, request.query, body if isinstance(body, dict) else None, api_version)
            key = request.headers.get("api-key") or request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if key:
                headers["api-key"] = key
        record = {"id": uuid.uuid4().hex[:12], "started_at": started, "method": request.method,
                  "path": urlsplit(via[0]).path if via else request.path,
                  **({"upstream": via[1]} if via else {}),
                  **{key: request.headers[h] for h, key in CONVERSATION_HEADERS.items() if request.headers.get(h)},
                  "deployment": (body or {}).get("model") if isinstance(body, dict) else None,
                  "stream": bool(isinstance(body, dict) and body.get("stream")),
                  "request": body if body is not None else raw_body.decode("utf-8", "replace")[:20000]}
        first_byte, collected, resp_out = None, bytearray(), None
        trace: dict = {}
        try:
            # The wait budget runs from the call's arrival, queue time included: the caller's own timeout (20 s for
            # gpt-5.6-luna in ai-agent-system) counts from when it sent the call, and a call held past it is abandoned
            # and sent again. Better to hand the caller a 429 in time, which its client retries after retry-after.
            deadline = started + rate_limit_wait_s
            # The gate guards the Azure deployment's quota only: a model on its own endpoint (/via/) neither shares
            # that quota nor may hold Azure calls hostage when it hangs.
            held = gate if gate is not None and not via else None
            if held is not None:
                # released once Azure accepts the call (any status but 429)
                await _while_caller_waits(request, held.acquire(), record, "queued for an Azure slot")
                queued = time.time() - started
                if queued >= 0.05:
                    record["queued_ms"] = round(queued * 1000, 1)
            try:
                while True:
                    _check_caller(request, record)
                    for attempt in (1, 2):
                        trace.clear()
                        try:
                            up = await _while_caller_waits(
                                request,
                                request.app["http"].request(request.method, url, data=raw_body or None,
                                                            headers=headers, trace_request_ctx=trace),
                                record, "waiting for the upstream to answer")
                            break
                        except (ServerDisconnectedError, ClientOSError) as e:
                            # Azure closed a pooled connection we thought was alive; nothing was answered, so send it once more.
                            if attempt == 2:
                                raise
                            record["retried_after"] = f"{type(e).__name__}: {e}"
                    # Over the deployment's tokens-per-minute quota: wait it out here instead of handing the caller a 429
                    # (ai-agent-system ends the whole voice session on one). Only while nothing was sent back yet.
                    remaining = deadline - time.time()
                    if up.status != 429 or remaining < 0.5:
                        break
                    try:
                        err = json.loads(await up.read()).get("error") or {}
                        message = err.get("message") if isinstance(err, dict) else str(err)
                    except Exception:
                        message = None
                    up.release()
                    _check_caller(request, record)
                    pause = min(_retry_after(up.headers, len(record.get("rate_limited", []))), remaining)
                    record.setdefault("rate_limited", []).append(round(pause, 2))
                    record.setdefault("rate_limit_details", []).append(
                        {"at_s": round(time.time() - started, 2), "message": message, "headers": _limit_headers(up.headers)})
                    print(f"{datetime.now():%H:%M:%S} 429 {record['deployment']}: retrying in {pause:.1f}s ({message})", flush=True)
                    await asyncio.sleep(pause)
            finally:
                if held is not None:
                    held.release()
            record["conn_reused"], record["connect_ms"] = trace.get("conn_reused"), trace.get("connect_ms")
            async with up:  # releases the connection back to the pool
                record["status"] = up.status
                resp_out = web.StreamResponse(status=up.status)
                ctype = up.headers.get("Content-Type", "application/json")
                resp_out.content_type = ctype.split(";")[0]
                for h in ("x-request-id", "apim-request-id", "x-ms-region"):
                    if h in up.headers:
                        resp_out.headers[h] = up.headers[h]
                        record.setdefault("upstream_headers", {})[h] = up.headers[h]
                # rate-limit headers go back too, so a 429 handed on carries retry-after for the caller's own retry
                for h, v in _limit_headers(up.headers).items():
                    resp_out.headers[h] = v
                    record.setdefault("upstream_headers", {})[h] = v
                await resp_out.prepare(request)
                async for chunk in up.content.iter_any():
                    if first_byte is None:
                        first_byte = time.time()
                    collected += chunk
                    await resp_out.write(chunk)
                await resp_out.write_eof()
                is_sse = "event-stream" in ctype
        except Exception as e:  # upstream unreachable, client went away, ...
            record["error"] = f"{type(e).__name__}: {e}"
            is_sse = False
            if resp_out is None:
                resp_out = web.json_response({"error": {"message": record["error"], "type": "proxy_error"}}, status=502)
        ended = time.time()
        if request.method != "POST" or request.headers.get(NO_RECORD_HEADER):
            # health checks, port probes (GET /) and the viewer's model checks are not the platform's LLM calls
            return resp_out
        record.update(first_byte_at=first_byte, ended_at=ended, latency_ms=round((ended - started) * 1000, 1),
                      ttfb_ms=round((first_byte - started) * 1000, 1) if first_byte else None)
        if collected:
            if is_sse:
                record["response"] = _rebuild_stream(bytes(collected))
            else:
                try:
                    parsed = json.loads(collected)
                    record["response"] = _summarize_json(parsed) if isinstance(parsed, dict) and "choices" in parsed else parsed
                except ValueError:
                    record["response"] = bytes(collected).decode("utf-8", "replace")[:20000]
        stamp = datetime.fromtimestamp(started)
        day = out / stamp.strftime("%Y%m%d")
        day.mkdir(parents=True, exist_ok=True)
        tmp = day / f".{record['id']}.tmp"
        tmp.write_text(json.dumps(record, ensure_ascii=False))
        os.replace(tmp, day / f"{stamp.strftime('%H%M%S.%f')[:10]}-{record['id']}.json")
        usage = (record.get("response") or {}).get("usage") if isinstance(record.get("response"), dict) else None
        print(f"{stamp:%H:%M:%S} {record.get('status', 'ERR')} {record['deployment']}{' @ ' + record['upstream'] if 'upstream' in record else ''} "
              f"ttfb={record['ttfb_ms']}ms total={record['latency_ms']}ms "
              f"tokens={usage and usage.get('prompt_tokens')}/{usage and usage.get('completion_tokens')}", flush=True)
        return resp_out

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", handle)
    return app


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--upstream", required=True, help="Azure OpenAI resource URL, e.g. https://<resource>.openai.azure.com")
    p.add_argument("--port", type=int, default=8399)
    p.add_argument("--host", default="127.0.0.1",
                   help="address to listen on; keep loopback unless the platform runs in another container/host")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "data" / ".llm-calls",
                   help="where call records go; the viewer reads <VIEWER_DATA_DIR>/.llm-calls")
    p.add_argument("--keepalive", type=float, default=120.0,
                   help="seconds an idle pooled connection to Azure stays open (aiohttp's default is 15)")
    p.add_argument("--api-version", default="2025-03-01-preview",
                   help="added to calls that arrive without Azure paths (the OpenAI Java SDK's Azure default)")
    p.add_argument("--rate-limit-wait", type=float, default=30.0,
                   help="seconds after a call arrives (queue time included) during which the proxy retries Azure 429s; "
                        "after that the 429 is passed on (0 = never retry). Keep it well under the caller's timeout")
    p.add_argument("--max-inflight", type=int, default=0,
                   help="at most this many calls waiting on Azure to accept them (0 = no limit); the rest queue in the proxy")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"LLM proxy on {a.host}:{a.port} -> {a.upstream}, recording to {a.out}", flush=True)
    web.run_app(make_app(a.upstream, a.out, a.api_version, a.keepalive, a.rate_limit_wait, a.max_inflight),
                host=a.host, port=a.port, print=None)


if __name__ == "__main__":
    main()
