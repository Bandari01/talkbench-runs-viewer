"""FastAPI backend for browsing archived talk-bench run data.

Data layout:
    data/<run-dir>/
        results.json                        (may be missing for errored runs)
        talk_bench_evaluation_result.json   (may be missing)
        <scenario-id>/
            scenario.json, conversation.json, run_meta.json, tool_log.json,
            records.json (Talkdesk Autopilot), conversation.wav, user.wav, agent.wav, *.ndjson, ...
"""

from __future__ import annotations

import ast
import contextlib
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from datetime import date, datetime, timezone
from difflib import SequenceMatcher
from functools import cache, lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from urllib.parse import urlsplit

import yaml
from dotenv import dotenv_values, load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.background import BackgroundTask

from app import admin_auth as _admin_auth_mod
from app import remote_upload as _remote_upload
from app import scorecard as _scorecard

BASE_DIR = Path(__file__).resolve().parent.parent
# Settings, LLM credentials and model come from this project's own .env (see .env.example).
# Tests launched from the Run test page get the pre-.env environment, so the
# checkout's own .env decides their credentials (see _child_env).
_BASE_ENV = dict(os.environ)
load_dotenv(BASE_DIR / ".env")
# VIEWER_DATA_DIR is where runs are stored (a relative path is taken from this repo); tests started
# from the Run test page write their run straight into it (talk-bench --output-dir), so nothing is
# copied. Run one viewer per data dir: the run index, run cache and upload staging are per-process.
DATA_DIR = BASE_DIR / Path(os.environ.get("VIEWER_DATA_DIR") or "data").expanduser()
DATA_DIR.mkdir(parents=True, exist_ok=True)  # fresh clone, or a new VIEWER_DATA_DIR
STATIC_DIR = Path(__file__).resolve().parent / "static"
LLM_MODEL = os.environ.get("VIEWER_LLM_MODEL", "azure/gpt-4.1")

TS_RE = re.compile(r"(\d{8}T\d{6}Z)")

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # scheduled tests start with the server, not on import (scripts may import this module)
    _reattach_jobs()
    threading.Thread(target=_scheduler_loop, name="test-scheduler", daemon=True).start()
    threading.Thread(target=_dispatcher_loop, name="test-queue", daemon=True).start()
    threading.Thread(target=_group_reports_loop, name="group-reports", daemon=True).start()
    yield


app = FastAPI(title="talk-bench runs viewer", lifespan=_lifespan)


# Starlette's GZip skips 206 (Range) and audio/* responses, so wav seeking is unaffected
app.add_middleware(GZipMiddleware, minimum_size=1024)

# agent config recorded in each archived run's results.json, keyed by run
# name — feeds the "from archived run" picker on the Run test page
_archived_run_context: dict[str, dict[str, Any]] = {}


class PublicDataFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        if any(part.startswith(".") for part in Path(path).parts):
            raise HTTPException(status_code=404, detail="file not found")
        return await super().get_response(path, scope)


def _load_json(path: Path) -> Any | None:
    try:
        with path.open() as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: Path, data: Any, indent: int = 1) -> None:
    """Write via a temp file + replace: a torn write would fail to parse and read back as empty."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=indent))
    tmp.replace(path)


def _data_dir_at_depth(rel: str, depth: int, label: str) -> Path:
    parts = Path(rel).parts
    if len(parts) != depth or any(part.startswith(".") for part in parts):
        raise HTTPException(status_code=400, detail=f"invalid {label} path")
    p = (DATA_DIR / rel).resolve()
    if not p.is_relative_to(DATA_DIR.resolve()):
        raise HTTPException(status_code=400, detail="path escapes data dir")
    if not p.is_dir():
        raise HTTPException(status_code=404, detail=f"{label} not found")
    return p


def _natural_key(name: str) -> list:
    # "airline-tau2-10" -> ["airline-tau", 2, "-", 10]: numbers compare numerically
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def _scenario_dirs(run_dir: Path) -> list[Path]:
    out = []
    for child in sorted(run_dir.iterdir(), key=lambda p: _natural_key(p.name)):
        if child.is_dir() and ((child / "scenario.json").exists() or (child / "conversation.json").exists()):
            out.append(child)
    return out


def _parse_timestamp(run_name: str) -> str | None:
    m = TS_RE.search(run_name)
    if not m:
        return None
    t = m.group(1)  # 20260819T061543Z
    return f"{t[0:4]}-{t[4:6]}-{t[6:8]} {t[9:11]}:{t[11:13]}:{t[13:15]}Z"


def _is_text_module(module: str) -> bool:
    # text_bridge drives a voice agent class over text, so it is a text run despite the package name
    return any(k in module for k in ("text_agent", "TextAgent", "text_bridge", "TextBridge"))


def _run_modality(results: dict[str, Any] | None, scenarios: list[Path]) -> str | None:
    """"text" or "voice" (None when a run has no scenarios to judge by).

    The agent module is authoritative; runs from older harnesses carry no
    run_context, so fall back to whether the first scenarios recorded audio.
    """
    module = (((results or {}).get("run_context") or {}).get("agent_config") or {}).get("module") or ""
    if _is_text_module(module):
        return "text"
    if "voice_agent" in module or "TalkdeskAgent" in module:
        return "voice"
    for sdir in scenarios[:3]:
        if any((sdir / f"{name}.wav").exists() for name in ("conversation", "user", "agent")):
            return "voice"
    return "text" if scenarios else None


def _run_user_simulator(run_dir: Path) -> dict[str, Any] | None:
    """user_simulator.json, written by tau2_user_sim/launch.py into runs whose voice
    scenarios used tau2-bench's native user simulator (absent = talk-bench's own)."""
    marker = _load_json(run_dir / "user_simulator.json")
    return marker if isinstance(marker, dict) and marker.get("engine") else None


@cache
def build_index() -> list[dict[str, Any]]:
    global _archived_run_context
    runs = []
    contexts: dict[str, dict[str, Any]] = {}
    if not DATA_DIR.exists():
        return runs
    for run_dir in sorted(DATA_DIR.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith("."):
            continue
        results = _load_json(run_dir / "results.json")
        eval_res = _load_json(run_dir / "talk_bench_evaluation_result.json")
        scenarios = _scenario_dirs(run_dir)
        entry: dict[str, Any] = {
            "path": run_dir.name,
            "run_name": run_dir.name,
            "timestamp": _parse_timestamp(run_dir.name),
            "scenario_count": len(scenarios),
            "has_results": results is not None,
            "modality": _run_modality(results, scenarios),
            "user_simulator": (_run_user_simulator(run_dir) or {}).get("engine"),
            "group": _run_group(run_dir),
        }
        if not entry["group"] and not (run_dir / RUN_CONDITIONS_FILE).is_file():
            entry["legacy"] = True  # from before evaluation groups (or a terminal): "old protocol" in the list
        if results:
            entry.update(
                scored=bool(results.get("talk_bench_evaluation_complete")),
                agent_name=results.get("agent_name"),
                primary_score=results.get("primary_score"),
                scenarios_passed=results.get("scenarios_passed"),
                scenarios_total=results.get("scenarios_total"),
                scenarios_errored=results.get("scenarios_errored"),
                domains=sorted((results.get("per_domain") or {}).keys()),
            )
            run_context = results.get("run_context")
            if isinstance(run_context, dict) and isinstance(run_context.get("agent_config"), dict):
                contexts[run_dir.name] = {
                    "agent": run_context["agent_config"],
                    "domain": run_context.get("domain"),
                    "split": run_context.get("split"),
                    # tau2-sourced scenarios are named <domain>-tau2-<n>
                    "source": "tau2" if any("-tau2-" in s.name for s in scenarios[:5]) else "talk_bench",
                }
        else:
            # fall back to parsing the agent name out of the directory name
            entry["agent_name"] = run_dir.name.split("-1trials-")[0]
        if eval_res:
            entry["eval_final"] = eval_res.get("final")
        if results:
            entry["verdict"] = _run_verdict_rate(run_dir)
        if sid := _run_agent_system_id(run_dir, results):
            entry["agent_system_id"] = sid
        runs.append(entry)
    runs.sort(key=lambda r: r.get("timestamp") or "", reverse=True)
    _archived_run_context = contexts
    return runs


STARS_FILE = DATA_DIR / ".stars.json"
_stars_lock = threading.Lock()
RUN_NOTES_FILE = DATA_DIR / ".run_notes.json"
MAX_RUN_NOTE_LENGTH = 2000
_run_notes_lock = threading.Lock()


def _load_stars() -> set[str]:
    stars = _load_json(STARS_FILE)
    return set(stars) if isinstance(stars, list) else set()


def _load_run_notes() -> dict[str, str]:
    notes = _load_json(RUN_NOTES_FILE)
    if not isinstance(notes, dict):
        return {}
    return {
        path: note
        for path, note in notes.items()
        if isinstance(path, str) and isinstance(note, str) and note
    }


_index_signature_seen: tuple | None = None


def _index_signature() -> tuple:
    """What the cached index depends on that a run written from a terminal (talk-bench
    --output-dir <data dir>) changes: the data dir itself (a run added or removed) and every
    unfinished run (a scenario added, results.json written). Finished runs are not stat'ed."""
    if not DATA_DIR.exists():
        return ()
    sig: list = [DATA_DIR.stat().st_mtime_ns]
    for run_dir in DATA_DIR.iterdir():
        if run_dir.is_dir() and not run_dir.name.startswith(".") and not (run_dir / "results.json").exists():
            sig.append((run_dir.name, run_dir.stat().st_mtime_ns))
    return tuple(sorted(sig, key=str))


@app.get("/api/runs")
def api_runs():
    runs = _index()
    names = _agent_system_names({r["agent_system_id"] for r in runs if r.get("agent_system_id")})
    groups = _groups()
    joined = _joined_ids(groups)
    return {
        "runs": [{**r, **({"agent_system_name": names[r["agent_system_id"]]} if names.get(r.get("agent_system_id")) else {}),
                  **({"group": _in_joined_group(r["group"], joined)} if r.get("group") else {})} for r in runs],
        "groups": _group_summaries(groups),
        "live": sorted(_live_runs()),
        "stars": sorted({_joined_mark(p, joined) for p in _load_stars()}),
        "notes": _joined_notes(_load_run_notes(), joined),
        "llm_model": LLM_MODEL,
    }


def _check_markable(path: str) -> list[str]:
    """Stars and notes go on a run, or on an evaluation group as "group:<id>". Returns the keys the mark may
    be stored under, the one to write first: a joined group also has those of the groups it is made of."""
    if path.startswith("group:"):
        gid, slots = _find_group(path.removeprefix("group:"))
        return [f"group:{i}" for i in dict.fromkeys([gid, *(s["group"]["group_id"] for s in slots)])]
    _data_dir_at_depth(path, 1, "run")
    return [path]


def _joined_mark(path: str, joined: dict[str, str]) -> str:
    gid = path.removeprefix("group:")
    return f"group:{joined.get(gid, gid)}" if path.startswith("group:") else path


def _joined_notes(notes: dict[str, str], joined: dict[str, str]) -> dict[str, str]:
    """The notes by the keys the page uses; those of groups that were joined follow each other."""
    out: dict[str, str] = {}
    for path, note in notes.items():
        key = _joined_mark(path, joined)
        out[key] = f"{out[key]}\n{note}" if key in out else note
    return out


@app.post("/api/star")
def api_star(path: str = Form(...), starred: bool = Form(...)):
    keys = _check_markable(path)
    with _stars_lock:
        stars = _load_stars() - set(keys)
        if starred:
            stars.add(keys[0])
        _write_json(STARS_FILE, sorted(stars))
    return {"path": path, "starred": starred}


@app.post("/api/note")
def api_note(path: str = Form(...), note: str = Form("")):
    keys = _check_markable(path)
    note = note.strip()
    if len(note) > MAX_RUN_NOTE_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"note must be at most {MAX_RUN_NOTE_LENGTH} characters",
        )
    with _run_notes_lock:
        notes = {k: v for k, v in _load_run_notes().items() if k not in keys}
        if note:
            notes[keys[0]] = note
        _write_json(RUN_NOTES_FILE, dict(sorted(notes.items())), indent=2)
    return {"path": path, "note": note}


# ---- live view of runs a talk-bench process is still writing ----
# A trial's files land in its directory only when the trial ends, so an unfinished run is followed
# through what is already out: the process's stdout log (the orchestrator's
# "HH:MM:SS.fff [scenario] +12.3s ROLE: …" lines, texts cut at 120 characters) and the tool server's
# per-conversation GET /tool_log. Only processes started with --output-dir <this data dir> count.
_LIVE_TURN_RE = re.compile(r"^(\d\d):(\d\d):(\d\d)\.(\d+) \[([^\]]+)\] \+([\d.]+)s ([A-Z_]+): (.*)$")
_LIVE_KIND_RE = re.compile(r'^([a-z_]+)(?: \(([\d.]+)s\))?: "(.*)"$')
_LIVE_START_RE = re.compile(r"^\[(.+)__trial_(\d+)\] _execute_scenario start")
_LIVE_CONV_RE = re.compile(r"^\[(.+)__trial_(\d+)\] MCP reset starting \(conversation_id=(\w+)\)")
_LIVE_DELETE_RE = re.compile(r"^\[(.+)__trial_(\d+)\] MCP context delete starting")
_LIVE_RETRY_RE = re.compile(r"^scenario (\S+) trial (\d+) attempt (\d+)/(\d+) ended with EndReason\.(\w+)")
_LIVE_DONE_RE = re.compile(r"^\[\d+/\d+\] (\S+) \(trial (\d+)/\d+\): EndReason\.(\w+) \[([\d.]+)s\]")
_LIVE_TEXT_CAP = 120  # orchestrator._log cuts utterances at item.text[:120]
_live_log_cache: dict[str, tuple[tuple, dict]] = {}
_live_tool_cache: dict[str, list] = {}  # conversation id -> last tool log fetched (the server drops it at trial end)


# `ps` listing every process with the given -o fields: BSD flags on macOS, -A for procps (Linux)
_PS_ALL = ["-axo"] if sys.platform == "darwin" else ["-A", "-o"]


def _live_processes() -> list[dict]:
    """talk-bench run processes writing into DATA_DIR: pid, argv, cwd, stdout path (one per log)."""
    try:
        out = subprocess.run(["ps", *_PS_ALL, "pid=,command="], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    procs: dict[str, dict] = {}
    data_dir = DATA_DIR.resolve()
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if "talk-bench" not in cmd or " run " not in cmd + " ":
            continue
        try:
            argv = shlex.split(cmd)
        except ValueError:
            continue
        if not any(Path(a).name == "talk-bench" for a in argv) or "run" not in argv or "--output-dir" not in argv[:-1]:
            continue
        files = _lsof_cwd_stdout(pid)
        cwd, stdout = files.get("cwd"), files.get("1")
        out_dir = Path(argv[argv.index("--output-dir") + 1]).expanduser()
        if not out_dir.is_absolute():
            if not cwd:
                continue
            out_dir = Path(cwd) / out_dir
        if out_dir.resolve() != data_dir or not stdout or not Path(stdout).is_file():
            continue
        def opt(name: str) -> str | None:
            return argv[argv.index(name) + 1] if name in argv[:-1] else None
        config = opt("--config")
        if config and not Path(config).is_absolute() and cwd:
            config = str(Path(cwd) / config)
        # `uv run talk-bench …` and the python it starts share the log; keep the inner (last) pid
        procs[stdout] = {"pid": int(pid), "log": stdout, "config": config, "domain": opt("--domain")}
    return list(procs.values())


def _lsof_cwd_stdout(pid: str) -> dict[str, str]:
    """{"cwd": dir, "1": stdout path} of a process: from /proc on Linux, from lsof elsewhere (macOS)."""
    proc = Path("/proc") / pid
    if proc.is_dir():
        files = {}
        for key, link in (("cwd", proc / "cwd"), ("1", proc / "fd" / "1")):
            try:
                files[key] = os.readlink(link)
            except OSError:
                pass
        return files
    try:
        out = subprocess.run(["lsof", "-a", "-p", pid, "-d", "cwd,1", "-Fn"],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    files, fd = {}, None
    for line in out.splitlines():
        if line.startswith("f"):
            fd = line[1:]
        elif line.startswith("n") and fd:
            files[fd] = line[1:]
    return files


def _live_run_dir(proc: dict) -> Path | None:
    """The newest unfinished run in DATA_DIR whose run_config.json names this process's --config."""
    best = None
    for run_dir in DATA_DIR.iterdir():
        if not run_dir.is_dir() or run_dir.name.startswith(".") or (run_dir / "results.json").exists():
            continue
        cfg = (_load_json(run_dir / "run_config.json") or {}).get("run_config") or {}
        if proc["config"] and cfg.get("agent_config_path") != proc["config"]:
            continue
        ts = TS_RE.search(run_dir.name)
        key = (ts.group(1) if ts else "", run_dir.stat().st_mtime)
        if best is None or key > best[0]:
            best = (key, run_dir)
    return best[1] if best else None


def _live_runs() -> dict[str, dict]:
    """run path -> process, for every run a live talk-bench process is writing."""
    runs = {}
    for proc in _live_processes():
        run_dir = _live_run_dir(proc)
        if run_dir is not None:
            runs[run_dir.name] = proc
    return runs


def _live_clock(anchor: float) -> Callable[[int, int, int, int], float]:
    """Log lines carry a local wall clock only; place each on the day that keeps them after the run start."""
    base = time.mktime(datetime.fromtimestamp(anchor).replace(hour=0, minute=0, second=0, microsecond=0).timetuple())
    def at(h: int, m: int, s: int, frac: int) -> float:
        t = base + h * 3600 + m * 60 + s + frac / 1000
        while t < anchor - 3600:
            t += 86400
        return t
    return at


def _parse_live_log(log: Path, anchor: float) -> dict:
    st = log.stat()
    key = (st.st_size, st.st_mtime_ns, anchor)
    cached = _live_log_cache.get(str(log))
    if cached and cached[0] == key:
        return cached[1]
    clock = _live_clock(anchor)
    attempts: list[dict] = []
    active: dict[str, list[dict]] = {}  # scenario -> attempts started, not yet ended
    stage = "running"
    notes: list[str] = []

    def find(sid: str, trial: int) -> dict | None:
        return next((a for a in reversed(active.get(sid, [])) if a["trial"] == trial), None)

    def close(sid: str, trial: int, reason: str) -> None:
        a = find(sid, trial)
        if a:
            a["status"], a["end_reason"] = "ended", reason
            active[sid].remove(a)

    with log.open(errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if m := _LIVE_TURN_RE.match(line):
                h, mi, s, frac, sid, rel, role, msg = m.groups()
                live = active.get(sid) or []
                if not live:
                    continue
                a = live[-1]
                if len(live) > 1:
                    a["ambiguous"] = True
                ev = {"t": clock(int(h), int(mi), int(s), int(frac[:3].ljust(3, "0"))), "rel": float(rel), "role": role}
                if k := _LIVE_KIND_RE.match(msg):
                    ev.update(kind=k.group(1), text=k.group(3), truncated=len(k.group(3)) >= _LIVE_TEXT_CAP)
                    if k.group(2):
                        ev["duration_s"] = float(k.group(2))
                else:
                    ev["text"] = msg
                a["events"].append(ev)
            elif m := _LIVE_START_RE.match(line):
                sid, trial = m.group(1), int(m.group(2))
                prev = sum(1 for a in attempts if a["scenario"] == sid and a["trial"] == trial)
                a = {"scenario": sid, "trial": trial, "attempt": prev + 1, "status": "running",
                     "end_reason": None, "conversation_id": None, "events": [], "ambiguous": False}
                attempts.append(a)
                active.setdefault(sid, []).append(a)
            elif m := _LIVE_CONV_RE.match(line):
                if a := find(m.group(1), int(m.group(2))):
                    a["conversation_id"] = m.group(3)
            elif m := _LIVE_DELETE_RE.match(line):
                if a := find(m.group(1), int(m.group(2))):
                    a["finalizing"] = True
            elif m := _LIVE_RETRY_RE.match(line):
                close(m.group(1), int(m.group(2)), m.group(5))
            elif m := _LIVE_DONE_RE.match(line):
                close(m.group(1), int(m.group(2)) - 1, m.group(3))  # "(trial 2/3)" is 1-based
            elif line.startswith("Done: "):
                stage = "scoring"
                notes.append(line)
            elif line.startswith(("Score: ", "Results: ")):
                notes.append(line)
    parsed = {"attempts": attempts, "stage": stage, "notes": notes}
    _live_log_cache[str(log)] = (key, parsed)
    return parsed


def _live_tool_log(server_url: str | None, conversation_id: str | None) -> list | None:
    if not server_url or not conversation_id or urlsplit(server_url).scheme not in ("http", "https"):
        return _live_tool_cache.get(conversation_id or "")
    req = urllib.request.Request(server_url.rstrip("/") + "/tool_log", headers={"X-Ext-Request-Id": conversation_id})
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            calls = json.load(resp)
        if isinstance(calls, list):
            _live_tool_cache[conversation_id] = calls
    except (OSError, ValueError):
        pass  # the conversation was finalized (404) or the server is down: keep the last snapshot
    return _live_tool_cache.get(conversation_id)


@app.get("/api/live")
def api_live(path: str = Query(...)):
    run_dir = _data_dir_at_depth(path, 1, "run")
    proc = _live_runs().get(run_dir.name)
    if proc is None:
        return {"live": False, "finished": (run_dir / "results.json").exists()}
    ts = TS_RE.search(run_dir.name)
    anchor = (datetime.strptime(ts.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp()
              if ts else run_dir.stat().st_ctime)
    parsed = _parse_live_log(Path(proc["log"]), anchor)
    mcp_url = ((((_load_json(run_dir / "run_config.json") or {}).get("run_config") or {})
               .get("agent_config") or {}).get("mcp") or {}).get("server_url")
    attempts = []
    for a in parsed["attempts"]:
        # tool calls: the tool server is asked only while the conversation is open; afterwards the
        # last snapshot is reused (its context is deleted when the trial ends)
        open_conv = a["status"] == "running" and not a.get("finalizing")
        calls = (_live_tool_log(mcp_url, a["conversation_id"]) if open_conv
                 else _live_tool_cache.get(a["conversation_id"] or ""))
        sdir = run_dir / f"{a['scenario']}__trial_{a['trial']}"
        latest = a is max((b for b in parsed["attempts"] if (b["scenario"], b["trial"]) == (a["scenario"], a["trial"])),
                          key=lambda b: b["attempt"])
        if calls is None and not open_conv and latest:  # the trial's own files, once written
            saved = _load_json(sdir / "tool_log.json")
            calls = saved if isinstance(saved, list) else None
        starts = [e["t"] - e["rel"] for e in a["events"] if e.get("rel") is not None]
        window_end = time.time() if a["status"] == "running" else (a["events"][-1]["t"] + 5 if a["events"] else None)
        llm = _llm_calls_between(min(starts) - 2, window_end) if starts and window_end else []
        if a["conversation_id"]:  # calls the platform tagged with another conversation belong to a parallel trial
            llm = [c for c in llm if c.get("interaction_id") in (None, a["conversation_id"])]
        attempts.append({**a, "tool_calls": calls or [], "llm_calls": llm, "tool_log_source": "mcp" if calls is not None else None,
                         "has_files": (sdir / "conversation.json").exists()})
    return {"live": True, "pid": proc["pid"], "log": proc["log"], "stage": parsed["stage"],
            "notes": parsed["notes"], "mcp_server_url": mcp_url, "attempts": attempts, "now": time.time()}


@app.get("/api/run")
def api_run(path: str = Query(...)):
    run_dir = _data_dir_at_depth(path, 1, "run")
    payload = _run_payload(path, run_dir)
    sid = _run_agent_system_id(run_dir, payload.get("results"))
    name = _agent_system_names({sid}).get(sid) if sid else None
    return {**payload, "agent_system_id": sid, "agent_system_name": name} if sid else payload


# ---- Talkdesk agent system names ----
# A Talkdesk run records only its agent_system_id; the name (cedarway-optimized-multi-agent-local)
# lives on the platform. Every name the viewer sees (the local platform's list, a provision job)
# goes into .agent_system_names.json, so runs keep their names after a system is deleted.
AGENT_SYSTEM_NAMES_FILE = DATA_DIR / ".agent_system_names.json"
_agent_system_names_lock = threading.Lock()
_agent_system_names_lookup = {"at": 0.0}
AGENT_SYSTEM_NAMES_RETRY_S = 300


def _agent_system_id_of(agent_config: Any) -> str | None:
    """The agent_system_id of a Talkdesk agent config, or of the Talkdesk backend a voice front fronts."""
    params = agent_config.get("params") if isinstance(agent_config, dict) else None
    if not isinstance(params, dict):
        return None
    sid = params.get("agent_system_id")
    if not sid and isinstance(params.get("backend"), dict):
        sid = (params["backend"].get("params") or {}).get("agent_system_id")
    return sid.strip() if isinstance(sid, str) and sid.strip() and not sid.strip().startswith("<") else None


def _run_agent_system_id(run_dir: Path, results: Any) -> str | None:
    """From results.json, or from run_config.json while the run is still going."""
    rc = (results or {}).get("run_context") if isinstance(results, dict) else None
    if isinstance(rc, dict) and isinstance(rc.get("agent_config"), dict):
        return _agent_system_id_of(rc["agent_config"])
    cfg = ((_load_json(run_dir / "run_config.json") or {}).get("run_config") or {})
    return _agent_system_id_of(cfg.get("agent_config")) if isinstance(cfg, dict) else None


def _load_agent_system_names() -> dict[str, str]:
    names = _load_json(AGENT_SYSTEM_NAMES_FILE)
    return {k: v for k, v in names.items() if isinstance(k, str) and isinstance(v, str) and v} if isinstance(names, dict) else {}


def _remember_agent_system_names(pairs: dict[str, Any]) -> None:
    pairs = {k: v.strip() for k, v in pairs.items() if k and isinstance(v, str) and v.strip()}
    if not pairs:
        return
    with _agent_system_names_lock:
        names = _load_agent_system_names()
        if any(names.get(k) != v for k, v in pairs.items()):
            _write_json(AGENT_SYSTEM_NAMES_FILE, {**names, **pairs})


def _agent_system_names(ids: set[str]) -> dict[str, str]:
    """Known names for these ids; an unknown id asks the local platform (at most every 5 min)."""
    names = _load_agent_system_names()
    if ids - names.keys() and time.time() - _agent_system_names_lookup["at"] > AGENT_SYSTEM_NAMES_RETRY_S:
        _agent_system_names_lookup["at"] = time.time()
        try:
            token = LOCAL_AGENT_TOKEN_FILE.read_text().strip()
        except OSError:
            token = ""
        if token:
            status, body, _ = _local_get(
                f"{LOCAL_AGENT_API}/multi-agent/manage/agent-systems/summaries?per_page=100", 3, token)
            if status == 200 and isinstance(body, dict):
                _remember_agent_system_names({s.get("agent_system_id"): s.get("agent_system_name")
                                              for s in body.get("items") or [] if isinstance(s, dict)})
                names = _load_agent_system_names()
    return names


# run detail payloads are costly to build; keep a few, cleared on data changes (_invalidate_index)
@lru_cache(maxsize=16)
def _run_payload(path: str, run_dir: Path) -> dict[str, Any]:
    results = _load_json(run_dir / "results.json")
    eval_res = _load_json(run_dir / "talk_bench_evaluation_result.json")

    per_scenario = {s.get("scenario_id"): s for s in (results or {}).get("per_scenario") or []}
    scenarios = []
    for sdir in _scenario_dirs(run_dir):
        summary = per_scenario.get(sdir.name) or {}
        end_reason = summary.get("end_reason")
        duration_ms = summary.get("total_duration_ms")
        if end_reason is None or duration_ms is None:
            # run_meta.json embeds the full db_state and is often several MB, so
            # only fall back to it for scenarios results.json doesn't cover
            meta = _run_meta(sdir)
            end_reason = end_reason or meta.get("end_reason")
            duration_ms = duration_ms or meta.get("total_duration_ms")
        scenarios.append({
            "id": sdir.name,
            "passed": summary.get("passed"),
            "goal_score": summary.get("goal_score"),
            "tau2_breakdown": summary.get("tau2_reward_breakdown"),
            "end_reason": end_reason,
            "turn_count": summary.get("turn_count"),
            "duration_ms": duration_ms,
        })

    attack = _run_attack(run_dir, {s["id"]: s["end_reason"] for s in scenarios})
    if attack:
        try:  # which dataset, so Run test can start the same task set again
            attack["dataset"] = _run_attack_dataset(
                _test_project_root(), run_dir, ((results or {}).get("run_context") or {}).get("domain"))
        except HTTPException:
            attack["dataset"] = None
        for s in scenarios:
            s["attack"] = attack["per_scenario"].get(s["id"])

    # task-verdict scorecard per trial, then each metric's distribution over the run's tasks
    sessions = {r.get("session_id"): r for r in (eval_res or {}).get("session_results") or [] if isinstance(r, dict)}
    scoring = _load_json(run_dir / "attack_scoring.json")
    by_task: dict[str, list[dict[str, Any]]] = {}
    for s in scenarios:
        sdir = run_dir / s["id"]
        card = _trial_scorecard(sdir, per_scenario.get(s["id"]), sessions.get(s["id"]), results,
                                scoring if isinstance(scoring, list) else [])
        s["verdict"] = {k: card[k] for k in ("mode", "outcome", "fail_reasons", "invalid_reasons", "void")}
        by_task.setdefault(_trial_key(sdir)[0], []).append(card)
    summary = _scorecard.run_summary(by_task) if by_task else None
    if summary:
        summary["specs"] = _scorecard.specs()
    process_audit = _run_process_audit_view(run_dir, scenarios, results)
    return {
        "path": path, "results": results, "evaluation": eval_res, "scenarios": scenarios,
        "user_simulator": _run_user_simulator(run_dir),
        "attack": {k: v for k, v in attack.items() if k != "per_scenario"} if attack else None,
        "scorecard": summary,
        "process_audit": process_audit,
    }


def _run_process_audit_view(run_dir: Path, scenarios: list[dict[str, Any]], results: Any) -> dict[str, Any] | None:
    """The run's process audit: each trial's summary (s["process"]) and the compliance rate over the
    decided trials, as process_audit's rollup counts it (compliant / (compliant + non_compliant))."""
    on = _run_process_audit_on(run_dir)
    statuses: Counter = Counter()
    for s in scenarios:
        rep = _load_json(run_dir / s["id"] / PROCESS_AUDIT_FILE)
        s["process"] = _process_summary_from_report(rep)
        if s["process"]:
            statuses[s["process"]["status"] or "unknown"] += 1
        elif on and s.get("end_reason"):
            statuses["pending"] += 1
    if not on and not statuses:
        return None
    decided = statuses["compliant"] + statuses["non_compliant"]
    r = results if isinstance(results, dict) else {}
    return {"on": on, "statuses": dict(statuses), "rate": statuses["compliant"] / decided if decided else None,
            "error": r.get("process_compliance_error")}


def _trial_verdict(sdir: Path, summary: dict[str, Any] | None, results: Any, attack_entries: list[Any],
                   mode: str | None = None) -> dict[str, Any]:
    """One trial's PASS / FAIL / INVALID verdict (app/scorecard.py). mode: "normal" / "attack" when the
    run's group says so; else attack mode = the trial left attack snapshots or has an attack_scoring entry."""
    entry = _attack_entry_for(attack_entries, sdir)
    process = _load_json(sdir / PROCESS_AUDIT_FILE)
    if isinstance(summary, dict) and not isinstance(summary.get("process_compliance"), dict) and isinstance(process, dict):
        # audited by the viewer as the trial ended; talk-bench adds it to results.json only after the run
        summary = {**summary, "process_compliance": _process_summary_from_report(process)}
    if mode == "attack" or mode is None and (entry is not None or (sdir / "attack_inputs.json").is_file()):
        return _scorecard.attack_verdict(entry, summary, _load_json(sdir / "runtime_validity.json"), process)
    return _scorecard.normal_verdict(summary, process, _scorecard.evaluation_ok(results))


def _run_verdict_rate(run_dir: Path) -> dict[str, Any] | None:
    """The run list's Verdict column: PASS / valid trials, by the same verdicts as the run page. None
    when no trial has a process audit: without one no trial can PASS, so a rate would say nothing."""
    stamps = []
    for name in ("results.json", "attack_scoring.json", "process_compliance_summary.json"):
        try:
            stamps.append((run_dir / name).stat().st_mtime_ns)
        except OSError:
            stamps.append(0)
    return _verdict_rate(run_dir, tuple(stamps))


@lru_cache(maxsize=None)  # the index is rebuilt whenever a live run gains a trial; finished runs stay as they are
def _verdict_rate(run_dir: Path, _stamps: tuple[int, ...]) -> dict[str, Any] | None:
    results = _load_json(run_dir / "results.json")
    rows = {r.get("scenario_id"): r for r in (results or {}).get("per_scenario") or [] if isinstance(r, dict)}
    dirs = _scenario_dirs(run_dir)
    if not any(isinstance(r.get("process_compliance"), dict) for r in rows.values()) \
            and not any((d / PROCESS_AUDIT_FILE).is_file() for d in dirs):
        return None
    scoring = _load_json(run_dir / "attack_scoring.json")
    verdicts = [_trial_verdict(d, rows.get(d.name), results, scoring if isinstance(scoring, list) else []) for d in dirs]
    rate = _scorecard.pass_rate(verdicts)
    audit = Counter(v["evidence"].get("process_status") for v in verdicts)
    return {**{k: rate[k] for k in ("pass", "valid", "total", "rate")},
            "attack": any(v["mode"] == "attack" for v in verdicts),
            "compliant": audit["compliant"], "audited": audit["compliant"] + audit["non_compliant"]}


def _trial_scorecard(sdir: Path, summary: dict[str, Any] | None, session: dict[str, Any] | None,
                     results: Any, attack_entries: list[Any], mode: str | None = None) -> dict[str, Any]:
    """One trial's task-verdict scorecard (app/scorecard.py): its verdict plus the metric dimensions."""
    verdict = _trial_verdict(sdir, summary, results, attack_entries, mode)
    return _scorecard.build_scorecard(verdict, session, _load_json(sdir / _scorecard.EXTRA_METRICS_FILE),
                                      _scorecard.evaluation_ok(results))


EVAL_METRICS = (
    "final", "resolution", "experience", "responsiveness",
    "customer_effort", "conversation_quality", "voice_consistency",
)


def _compare_side(path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Headline numbers for one side of a comparison, plus its per-scenario map."""
    run_dir = _data_dir_at_depth(path, 1, "run")
    results = _load_json(run_dir / "results.json") or {}
    eval_res = _load_json(run_dir / "talk_bench_evaluation_result.json") or {}
    scenarios = _scenario_dirs(run_dir)
    side = {
        "path": path,
        "agent_name": results.get("agent_name"),
        "modality": _run_modality(results, scenarios),
        "domains": sorted((results.get("per_domain") or {}).keys()),
        "evaluation": {k: eval_res.get(k) for k in EVAL_METRICS} if eval_res else None,
    }
    per = {
        s.get("scenario_id"): s
        for s in results.get("per_scenario") or []
        if s.get("scenario_id")
    }
    if not per:  # no results.json — still let the scenario dirs line up
        per = {sdir.name: {} for sdir in scenarios}
    return side, per


def _mean(values) -> float | None:
    nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(nums) / len(nums) if nums else None


def _compare_stats(per: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    """Averages over the *shared* scenarios only, so both sides cover the same tasks."""
    rows = [per[i] for i in ids]
    tools = [(r.get("tool_metrics") or {}) for r in rows]
    return {
        "passed": sum(1 for r in rows if r.get("passed")),
        "total": len(rows),
        "goal_score": _mean(r.get("goal_score") for r in rows),
        "turn_count": _mean(r.get("turn_count") for r in rows),
        "duration_ms": _mean(r.get("total_duration_ms") for r in rows),
        "tool_recall": _mean(t.get("recall") for t in tools),
        "tool_precision": _mean(t.get("precision") for t in tools),
        "tool_calls": _mean(t.get("total_calls") for t in tools),
        "end_reasons": dict(Counter(r.get("end_reason") for r in rows if r.get("end_reason")).most_common()),
    }


def _compare_cell(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "passed": s.get("passed"), "goal_score": s.get("goal_score"),
        "end_reason": s.get("end_reason"), "turn_count": s.get("turn_count"),
        "duration_ms": s.get("total_duration_ms"),
    }


@app.get("/api/compare")
def api_compare(a: str = Query(...), b: str = Query(...)):
    """Align two runs by scenario id — the point of comparison for text vs voice."""
    if a == b:
        raise HTTPException(status_code=400, detail="pick two different runs")
    side_a, per_a = _compare_side(a)
    side_b, per_b = _compare_side(b)
    shared = sorted(set(per_a) & set(per_b), key=_natural_key)
    scenarios = [{"id": sid, "a": _compare_cell(per_a[sid]), "b": _compare_cell(per_b[sid])} for sid in shared]
    counts = dict.fromkeys(("both_pass", "a_only", "b_only", "both_fail"), 0)
    for row in scenarios:
        pa, pb = bool(row["a"]["passed"]), bool(row["b"]["passed"])
        counts["both_pass" if pa and pb else "a_only" if pa else "b_only" if pb else "both_fail"] += 1
    side_a["stats"] = _compare_stats(per_a, shared)
    side_b["stats"] = _compare_stats(per_b, shared)
    return {
        "a": side_a,
        "b": side_b,
        "scenarios": scenarios,
        "counts": counts,
        "only_in_a": sorted(set(per_a) - set(per_b), key=_natural_key),
        "only_in_b": sorted(set(per_b) - set(per_a), key=_natural_key),
    }


# ---- transcript from records.json ----
# A Talkdesk Autopilot scenario saves the platform's own log of the call as records.json: every
# message between the caller (USER) and the agent's parts (DISPATCH, COORDINATOR, ACTION_AGENT,
# RESPOND, …) and every tool call and execution, in order. conversation.json merges speech by the
# voice pipeline's turn-taking instead, so several messages can land in one turn there; the
# scenario page lays the transcript out from records.json when a scenario has one.

def _utc_seconds(stamp: Any) -> float | None:
    """A records.json created_utc ("2026-10-12T03:47:15.318537923": UTC, to the ns) as epoch s."""
    m = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?Z?", stamp) if isinstance(stamp, str) else None
    if not m:
        return None
    return datetime.strptime(m[1], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp() + float(m[2] or 0)


def _maybe_json(value: Any) -> Any:
    """Tool arguments and results arrive as JSON text: parsed when they parse."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def _record_tool(name: Any, arguments: Any, execution: dict | None, by: Any, ts: float | None) -> dict:
    ex = execution or {}
    return {
        "kind": "tool",
        "tool_name": name,
        "arguments": _maybe_json(arguments),
        "result": _maybe_json(ex.get("result")),
        "success": ex.get("success"),
        "duration_ms": ex.get("duration_millis"),
        "by": _as_dict(by).get("name"),
        "timestamp": ts,
    }


def _records_transcript(records: Any, tool_log: Any) -> list[dict] | None:
    """records.json as transcript items, in its order: a "turn" per message from or to the caller,
    a "note" per message between the agent's parts, a "tool" per call with its execution. Calls in
    tool_log.json that records.json lacks (it can miss some) are slotted in by time. None when
    records.json holds no message from or to the caller."""
    if not isinstance(records, list):
        return None
    records = [r for r in records if isinstance(r, dict)]
    executions = {
        ex["tool_call_ref_id"]: ex for r in records
        if isinstance(ex := r.get("tool_execution"), dict) and ex.get("tool_call_ref_id")
    }
    paired: set[str] = set()
    items: list[dict] = []
    for r in records:
        ts = _utc_seconds(r.get("created_utc"))
        msg, call, ex = r.get("message"), r.get("tool_call"), r.get("tool_execution")
        if isinstance(msg, dict):
            src, dst = str(msg.get("from") or ""), str(msg.get("to") or "")
            item: dict[str, Any] = {"text": str(msg.get("msg") or ""), "timestamp": ts, "action": r.get("llm_action")}
            if src == "USER" or dst == "USER":
                item.update(kind="turn", speaker="user" if src == "USER" else "agent")
                if src not in ("USER", "RESPOND", "COORDINATOR"):
                    item["by"] = src  # e.g. OUTPUT_GUARDRAIL
            else:
                # agent names read better than roles (COORDINATOR is "Meridian Text Supervisor")
                item.update(kind="note", src=_as_dict(msg.get("from_agent")).get("name") or src,
                            dst=_as_dict(msg.get("to_agent")).get("name") or dst)
            exit_ = r.get("exit")
            if isinstance(exit_, dict) and exit_.get("type") not in (None, "ok"):
                item["exit"] = {"type": exit_.get("type"), "message": exit_.get("error_message") or ""}
            items.append(item)
        elif isinstance(call, dict):
            ref = call.get("tool_call_ref_id")
            if ref in executions:
                paired.add(ref)
            items.append(_record_tool(call.get("tool_name"), call.get("arguments"), executions.get(ref),
                                      call.get("to_be_executed_by"), ts))
        elif isinstance(ex, dict) and ex.get("tool_call_ref_id") not in paired:
            items.append(_record_tool(_as_dict(ex.get("tool")).get("tool_name"), None, ex, ex.get("executed_by"), ts))
    if not any(it["kind"] == "turn" for it in items):
        return None

    # match tool_log.json's calls to records.json's in order (same tool, within 15 s): a match adds
    # db_changed and the call's place in tool_log.json, the rest go in before the first record logged after them
    unmatched = [it for it in items if it["kind"] == "tool"]
    extra = []
    for log_index, call in enumerate(tool_log if isinstance(tool_log, list) else []):
        if not isinstance(call, dict):
            continue
        ts = call.get("timestamp") if isinstance(call.get("timestamp"), (int, float)) else None
        match = next((it for it in unmatched if it["tool_name"] == call.get("tool_name") and (
            ts is None or it["timestamp"] is None or abs(it["timestamp"] - ts) <= 15)), None)
        if match:
            unmatched.remove(match)
            match.update(db_changed=bool(call.get("db_changed")), log_index=log_index)
        else:
            extra.append({
                "kind": "tool", "tool_name": call.get("tool_name"), "arguments": call.get("arguments"),
                "result": call.get("result"), "db_changed": bool(call.get("db_changed")),
                "timestamp": ts, "only_in_tool_log": True, "log_index": log_index,
            })
    for x in sorted(extra, key=lambda x: x["timestamp"] if x["timestamp"] is not None else float("inf")):
        at = next((i for i, it in enumerate(items) if x["timestamp"] is not None
                   and it["timestamp"] is not None and it["timestamp"] > x["timestamp"]), len(items))
        items.insert(at, x)
    return items


def _transcript_texts(conversation: Any, transcript: list[dict] | None) -> list[str] | None:
    """The turn texts the scenario page shows, in order: records.json's when it has them."""
    if transcript is not None:
        return [it["text"] for it in transcript if it["kind"] == "turn"]
    if not isinstance(conversation, list):
        return None
    return [str(t.get("text") or "") if isinstance(t, dict) else "" for t in conversation]


# ---- transcript ↔ audio alignment ----
# conversation.json stamps each turn with the wall clock at which it was finalized: the end of the
# user's speech, or ~1.5 s after the agent's audio ends (when the ASR returns its final text). The
# wavs start at the AudioBus's first recorded frame, which talk-bench takes right at the timeline's
# `greeting_wait_start` point. Each turn's speech is located on that clock from the user's latency
# markers (sample offsets into the wavs) and the VAD segments (monotonic ns, the timeline's clock).

def _read_ndjson(path: Path) -> list[dict]:
    try:
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except (OSError, ValueError):
        return []


def _audio_origin(sdir: Path) -> tuple[float, int] | None:
    """(wall-clock s, monotonic ns) of the wavs' first sample; None without a timeline."""
    try:
        with (sdir / "timeline.ndjson").open(encoding="utf-8") as f:
            header = json.loads(f.readline())
            for line in f:
                if '"greeting_wait_start"' in line:
                    ts_ns = json.loads(line)["ts_ns"]
                    return (header["start_wall_ns"] + ts_ns) / 1e9, header["start_ns"] + ts_ns
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _speech_segments(sdir: Path, origin_ns: int, rate: int) -> tuple[list, list, list]:
    """Speech on the wav clock (s): one (start, end) per sim utterance from the latency markers
    (end None while still open at hang-up), and the user's and agent's VAD segments."""
    markers, opened = [], {}
    for m in _read_ndjson(sdir / "latency_markers.ndjson"):
        if m.get("kind") == "user_speech_start":
            opened[m.get("turn_index")] = m["sample"] / rate
        elif m.get("kind") == "user_speech_end" and m.get("turn_index") in opened:
            markers.append((opened.pop(m.get("turn_index")), m["sample"] / rate))
    markers += [(start, None) for start in opened.values()]
    vad, started = {"user": [], "agent": []}, {}
    for e in _read_ndjson(sdir / "vad_events.ndjson"):
        who, t = e.get("speaker"), (e["timestamp_ns"] - origin_ns) / 1e9
        if e.get("type") == "speech_start":
            started[who] = t
        elif e.get("type") == "speech_end" and who in started and who in vad:
            vad[who].append((started.pop(who), t))
    return sorted(markers, key=lambda m: m[0]), sorted(vad["user"]), sorted(vad["agent"])


def _turn_spans(conversation: list, origin_s: float, markers: list, user_vad: list,
                agent_vad: list) -> dict[int, list[float]]:
    """{turn_index: [start, end]} on the wav clock for every turn whose speech was found.

    Both sources are consumed in order. A user turn takes the last unclaimed marker that started
    before the turn was finalized (one marker per sim utterance; earlier unclaimed ones are speech
    that never became a turn). An agent turn takes every unclaimed VAD segment that had ended by
    then: its sentences, plus any audio the ASR never transcribed."""
    spans, mi, ai = {}, 0, 0
    for turn in conversation:
        ts, idx = turn.get("timestamp"), turn.get("turn_index")
        if not isinstance(ts, (int, float)) or idx is None:
            continue
        final = ts - origin_s
        if turn.get("speaker") == "user":
            j = mi
            while j < len(markers) and markers[j][0] <= final + 0.05:
                j += 1
            if j == mi:
                continue
            start, end = markers[j - 1]
            mi = j
            # older talk-bench closed a marker at the first gap in the sim's audio; the VAD
            # shows where the speech really stopped
            ends = [e for s, e in user_vad if start <= s and e <= final + 0.3]
            spans[idx] = [round(start, 3), round(max([end or start, *ends]), 3)]
        else:
            j = ai
            while j < len(agent_vad) and agent_vad[j][1] <= final + 0.05:
                j += 1
            if j == ai:
                continue
            spans[idx] = [round(agent_vad[ai][0], 3), round(agent_vad[j - 1][1], 3)]
            ai = j
    return spans


def _record_spans(transcript: list[dict], origin_s: float, user_vad: list, agent_vad: list) -> None:
    """Set "span" [start, end] on the wav clock on each records.json turn whose speech was found.

    records.json times come from Talkdesk's clock, which tracks this machine's to well under a
    second. A caller message is logged once Talkdesk's ASR returns it: it claims every user VAD
    segment that had ended by then, and spans the last stretch of them without a 2 s pause (speech
    before one is an utterance the ASR never returned). An agent message is logged just before it
    is spoken and runs up to where the next one starts: from the first agent segment after it, or —
    while the agent is still voicing an earlier message, as messages queue for the TTS — from the
    pause nearest to where that message should end at this call's speaking rate."""
    turns = [it for it in transcript if it["kind"] == "turn" and isinstance(it.get("timestamp"), (int, float))]
    ui = 0
    for it in turns:
        if it["speaker"] != "user":
            continue
        t, j = it["timestamp"] - origin_s, ui
        while j < len(user_vad) and user_vad[j][1] <= t + 0.3:
            j += 1
        if j > ui:
            first = j - 1
            while first > ui and user_vad[first][0] - user_vad[first - 1][1] < 2:
                first -= 1
            it["span"] = [round(user_vad[first][0], 3), round(user_vad[j - 1][1], 3)]
            ui = j

    agents = [it for it in turns if it["speaker"] == "agent"]
    talking, last = 0.0, None  # the agent's speaking time, counting pauses between sentences (< 1 s)
    for s, e in agent_vad:
        talking += e - s + (s - last if last is not None and s - last < 1 else 0)
        last = e
    rate = min(max(sum(len(it["text"]) for it in agents) / talking, 10), 25) if talking else 15  # chars/s
    starts, ai, due = [], 0, None  # due: where the last placed message should stop speaking
    for it in agents:
        t = it["timestamp"] - origin_s
        later = [k for k in range(ai, len(agent_vad)) if agent_vad[k][0] >= t - 0.3]
        if not later:
            continue
        queued = due is not None and due > t and any(s < t - 0.3 and e > t - 1 for s, e in agent_vad)
        k = min(later, key=lambda k: abs(agent_vad[k][0] - due)) if queued else later[0]
        starts.append((it, k))
        ai, due = k + 1, agent_vad[k][0] + len(it["text"]) / rate
    for (it, k), (_, nxt) in zip(starts, starts[1:] + [(None, len(agent_vad))]):
        it["span"] = [round(agent_vad[k][0], 3), round(agent_vad[nxt - 1][1], 3)]


def _wav_header(path: Path) -> tuple[int, int] | None:
    """(frame rate, frame count) of a wav."""
    try:
        with wave.open(str(path)) as w:
            return w.getframerate(), w.getnframes()
    except (OSError, EOFError, wave.Error):
        return None


def _audio_alignment(sdir: Path, conversation: list | None, transcript: list[dict] | None = None) -> dict | None:
    """Where the transcript sits in the wavs: their wall-clock origin, length and per-turn speech
    spans — of conversation.json's turns, or set on the records.json transcript's turns when there
    is one. None for a text run or a run without a timeline."""
    origin = _audio_origin(sdir)
    if origin is None:
        return None
    header = next(filter(None, (_wav_header(sdir / f"{name}.wav") for name in ("conversation", "user", "agent"))), None)
    if header is None:
        return None
    rate, duration = header[0], header[1] / header[0]
    spans = {}
    try:
        markers, user_vad, agent_vad = _speech_segments(sdir, origin[1], rate)
        if transcript is not None:
            _record_spans(transcript, origin[0], user_vad, agent_vad)
        else:
            spans = _turn_spans(conversation or [], origin[0], markers, user_vad, agent_vad)
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return {"origin": origin[0], "duration": round(duration, 3), "spans": spans}


# ---- records.json ↔ conversation.json ----
# The two files log one call from opposite ends of the line. conversation.json is talk-bench's own
# (ConversationRecorder): a caller turn is the user simulator's text before its TTS, an agent turn
# is talk-bench's ASR of the agent's audio, cut wherever that ASR hears an utterance end.
# records.json is Talkdesk's (the adapter keeps each output_response frame's records): a caller
# message is what Talkdesk's ASR heard, cut by the platform's own turn-taking, and an agent message
# is the reply text before its TTS, voiced or not. Lined up per speaker, the words each side lacks
# show whose ASR, turn-taking or barge-in made the two differ.

_DIFF_WORD = re.compile(r"\S+\s*")
_DIFF_LINK = 0.4  # a turn and a message belong together once they share this share of the shorter's words


def _diff_words(text: str) -> list[tuple[str, str]]:
    """(word with its trailing space, key) per word; the key ignores case and punctuation and is ''
    for a lone dash or symbol, which never counts as a difference."""
    return [(w, re.sub(r"\W", "", w.lower())) for w in _DIFF_WORD.findall(text)]


def _diff_matches(left: list[list], right: list[list]) -> list[tuple[tuple, tuple]]:
    """Pairs ((left item, word), (right item, word)) of the words both sides say, matched in order
    across each side's whole run of items."""
    a = [(i, n, k) for i, words in enumerate(left) for n, (_, k) in enumerate(words) if k]
    b = [(j, n, k) for j, words in enumerate(right) for n, (_, k) in enumerate(words) if k]
    matcher = SequenceMatcher(None, [k for *_, k in a], [k for *_, k in b], autojunk=False)
    return [(a[x + o][:2], b[y + o][:2]) for x, y, size in matcher.get_matching_blocks() for o in range(size)]


def _diff_runs(words: list[tuple[str, str]], said: set[int], mark: bool = True) -> list[list]:
    """The item's text as [text, 1 when the other side lacks it] runs (all 0 unless mark)."""
    runs: list[list] = []
    for n, (w, k) in enumerate(words):
        flag = int(mark and bool(k) and n not in said)
        if runs and runs[-1][1] == flag:
            runs[-1][0] += w
        else:
            runs.append([w, flag])
    return runs


def _transcript_diff(sdir: Path) -> dict | None:
    """conversation.json's turns lined up with records.json's caller and agent messages, as rows of
    one or more turns against one or more messages, each with a kind saying how they differ. None
    unless the scenario has both files."""
    conversation = _load_json(sdir / "conversation.json")
    transcript = _records_transcript(_load_json(sdir / "records.json"), None)
    if not isinstance(conversation, list) or transcript is None:
        return None
    conv = [t for t in conversation if isinstance(t, dict) and isinstance(t.get("text"), str)]
    recs = [it for it in transcript if it["kind"] == "turn"]
    align = _audio_alignment(sdir, conv)
    _audio_alignment(sdir, conv, recs)  # sets each message's "span"
    origin = align["origin"] if align else None
    conv_spans = align["spans"] if align else {}

    def started(ts: Any, span: list | None) -> float:
        """When the speech began on the wall clock, or the logged time when it was not located."""
        if span and origin is not None:
            return origin + span[0]
        return ts if isinstance(ts, (int, float)) else float("inf")

    rows: list[dict] = []
    for speaker in ("user", "agent"):
        turns = [t for t in conv if t.get("speaker") == speaker]
        msgs = [it for it in recs if it["speaker"] == speaker]
        tw = [_diff_words(t["text"]) for t in turns]
        mw = [_diff_words(it["text"]) for it in msgs]
        shared = Counter((i, j) for (i, _), (j, _) in _diff_matches(tw, mw))
        size = lambda words: sum(1 for _, k in words if k)  # noqa: E731
        links = {(i, j) for (i, j), n in shared.items() if n >= _DIFF_LINK * min(size(tw[i]), size(mw[j]))}

        if speaker == "user":
            # Every caller message is Talkdesk's ASR of something the simulator said, so one whose
            # words match nothing (letters spelled out are often heard as other letters) belongs to
            # the turn whose speech its own overlaps in the recording — or, where either was not
            # located, the turn being spoken when it was logged: from its speech start (else the
            # previous turn's end) to a few seconds after it ends, Talkdesk's ASR and logging lag
            linked = {j for _, j in links}
            for j, it in enumerate(msgs):
                t, heard_at = it.get("timestamp"), it.get("span")
                if j in linked:
                    continue
                prev_end = None
                for i, turn in enumerate(turns):
                    end, span = turn.get("timestamp"), conv_spans.get(turn.get("turn_index"))
                    if span and heard_at:
                        hit = heard_at[0] < span[1] and span[0] < heard_at[1]
                    elif isinstance(t, (int, float)) and isinstance(end, (int, float)):
                        begin = origin + span[0] - 1 if span and origin is not None else prev_end
                        hit = (begin is None or t >= begin) and t <= end + 5
                    else:
                        hit = False
                    if hit:
                        links.add((i, j))
                        break
                    if isinstance(end, (int, float)):
                        prev_end = end

        # rows are the linked groups (union-find over turn and message ids)
        parent: dict[tuple, tuple] = {}

        def root(x: tuple) -> tuple:
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, j in links:
            parent[root(("c", i))] = root(("r", j))
        groups: dict[tuple, tuple[list, list]] = {}
        for i in range(len(turns)):
            groups.setdefault(root(("c", i)), ([], []))[0].append(i)
        for j in range(len(msgs)):
            groups.setdefault(root(("r", j)), ([], []))[1].append(j)

        for ci, ri in groups.values():
            left, right = [tw[i] for i in ci], [mw[j] for j in ri]
            pairs = _diff_matches(left, right)
            said_l = {(a, n) for (a, n), _ in pairs}
            said_r = {(b, n) for _, (b, n) in pairs}
            both = bool(ci and ri)  # one side alone: its row's kind says it all, no words to mark
            row_turns = []
            for a, i in enumerate(ci):
                t = turns[i]
                row_turns.append({
                    "text": t["text"], "timestamp": t.get("timestamp"), "span": conv_spans.get(t.get("turn_index")),
                    "turn_index": t.get("turn_index"),
                    "runs": _diff_runs(tw[i], {n for x, n in said_l if x == a}, both),
                })
            row_msgs = []
            for b, j in enumerate(ri):
                it, words = msgs[j], mw[j]
                said = {n for x, n in said_r if x == b}
                total = size(words)
                row_msgs.append({
                    "text": it["text"], "timestamp": it.get("timestamp"), "span": it.get("span"),
                    "by": it.get("by"), "action": it.get("action"),
                    "runs": _diff_runs(words, said, both),
                    # share of the reply's words that were heard in the recording
                    "heard": round(len(said) / total, 2) if total and speaker == "agent" else None,
                })
            if not ri:
                kind = "conversation_only"
            elif not ci:
                kind = "records_only"
            elif len(ci) == 1 and len(ri) == 1:
                differs = any(f for r in row_turns + row_msgs for _, f in r["runs"])
                cut = speaker == "agent" and (row_msgs[0]["heard"] or 0) < 0.75
                kind = "cut" if cut else "text" if differs else "same"
            else:
                kind = "split" if len(ci) == 1 else "merge" if len(ri) == 1 else "mixed"
            rows.append({"speaker": speaker, "kind": kind, "conversation": row_turns, "records": row_msgs,
                         "_at": min([started(t["timestamp"], t["span"]) for t in row_turns]
                                    or [started(m["timestamp"], m["span"]) for m in row_msgs])})

    rows.sort(key=lambda r: r.pop("_at"))
    # the call's opening: Talkdesk's synthetic first caller message ("Welcome") and, in older runs,
    # a greeting the records never logged
    first = next(iter(rows), None)
    if first and first["kind"] == "records_only" and first["speaker"] == "user":
        first["kind"] = "start"
    for row in rows:
        if row["kind"] == "conversation_only" and row["speaker"] == "agent" and conv and \
                row["conversation"][0]["turn_index"] == conv[0].get("turn_index"):
            row["kind"] = "greeting"
    counts = {sp: dict(Counter(r["kind"] for r in rows if r["speaker"] == sp)) for sp in ("user", "agent")}
    # records.json left over from another session (seen in an August run) logs nothing during this
    # call: the seconds between the two files' spans of time, when they do not overlap
    conv_ts = [t["timestamp"] for t in conv if isinstance(t.get("timestamp"), (int, float))]
    rec_ts = [it["timestamp"] for it in recs if isinstance(it.get("timestamp"), (int, float))]
    gap = None
    if conv_ts and rec_ts:
        apart = max(min(rec_ts) - max(conv_ts), min(conv_ts) - max(rec_ts))
        gap = round(apart) if apart > 60 else None
    return {
        "rows": rows,
        "clock_gap": gap,
        "counts": counts,
        "totals": {sp: {"conversation": sum(1 for t in conv if t.get("speaker") == sp),
                        "records": sum(1 for it in recs if it["speaker"] == sp)} for sp in ("user", "agent")},
        "hidden": {"notes": sum(1 for it in transcript if it["kind"] == "note"),
                   "tools": sum(1 for it in transcript if it["kind"] == "tool")},
    }


def _scenario_results(sdir: Path, with_config: bool = False
                      ) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """The parent run's results.json plus this scenario's entry in it and its evaluation
    session result (without ``turns``, which duplicate conversation.json). with_config: the
    session also carries the run's evaluation config_snapshot as ``_config``, for _grading."""
    results = _load_json(sdir.parent / "results.json") or {}
    eval_res = _load_json(sdir.parent / "talk_bench_evaluation_result.json") or {}
    summary = next((s for s in results.get("per_scenario") or [] if s.get("scenario_id") == sdir.name), None)
    session = next((s for s in eval_res.get("session_results") or [] if s.get("session_id") == sdir.name), None)
    if session:
        session = {k: v for k, v in session.items() if k != "turns"}
        if with_config:
            session["_config"] = eval_res.get("config_snapshot") or {}
    return results, summary, session


# ---- how each expected action was graded (Task & grading panel) ----
# talk-bench scores the action factor after the run, from tool_log.json: each agent-owned expected
# action is met when one of the agent's calls has its name, the compared arguments and, where asked
# for, a successful / non-empty / matching result (talk_bench_core.matching.compute_action_verdict).
# The verdict comes from that very function, imported from the local checkout; the expected-vs-
# actual rows next to it are rebuilt with the same comparison helpers, for the call that matched or,
# failing that, the one that came closest. No checkout (or a refactored one): no rows, and the panel
# falls back to "called / never called".

_MISSING = object()
_OK_STATUSES = {"ok", "success", "succeeded"}
_TYPE_NAMES = {str: "text", int: "integer", float: "decimal", bool: "boolean"}


@cache
def _tb_matching() -> SimpleNamespace | None:
    for repo in _source_repos():
        src = repo / "talk-bench" / "libs" / "talk_bench_core" / "src"
        if not (src / "talk_bench_core" / "matching.py").is_file():
            continue
        if str(src) not in sys.path:
            sys.path.append(str(src))
        try:
            from talk_bench_core import logical_actions, matching, value_normalization
            from talk_bench_core.criteria import Action
            from talk_bench_core.tools import ToolCallRecord
            return SimpleNamespace(
                Action=Action, ToolCallRecord=ToolCallRecord,
                verdict=matching.compute_action_verdict,
                record_matches=matching._record_matches_action,
                args_match=matching._args_match,                    # plain actions: case-insensitive
                value_equal=value_normalization.criteria_value_equal,  # actions using earlier results
                result_payload=matching._tool_result_payload,
                has_records=matching._result_has_records,
                projection_match=matching._result_projection_match,
                resolve_path=logical_actions.resolve_action_result_path,
            )
        except Exception:
            return None
    return None


def _ref_of(value: Any) -> tuple[str, str] | None:
    """(action_id, path) of an argument written as {"$action_result": {action_id, path}}."""
    ref = value.get("$action_result") if isinstance(value, dict) and len(value) == 1 else None
    return (ref.get("action_id"), ref.get("path")) if isinstance(ref, dict) else None


def _has_ref(value: Any) -> bool:
    if isinstance(value, dict):
        return "$action_result" in value or any(_has_ref(v) for v in value.values())
    return isinstance(value, list) and any(_has_ref(v) for v in value)


def _compared_args(action: Any) -> dict[str, Any] | None:
    """The arguments an action compares: compare_args' keys, else all of them. With compare_args,
    plain actions skip a key the action has no value for; actions using earlier results fail."""
    args = action.arguments or {}
    if action.compare_args is None:
        return dict(args)
    return {k: args[k] for k in action.compare_args if k in args}


def _type_note(actual: Any, expected: Any, verb: str) -> str | None:
    """JSON shows 36.0 as 36: name the types when only they differ."""
    same_text = lambda v: str(v).casefold().removesuffix(".0")
    if type(actual) is type(expected) or same_text(actual) != same_text(expected):
        return None
    return f"{_TYPE_NAMES.get(type(expected), 'value')} {json.dumps(expected)} expected, " \
           f"{_TYPE_NAMES.get(type(actual), 'value')} {json.dumps(actual)} {verb}"


def _projection(actual: Any, expected: Any) -> Any:
    """`actual` cut down to the shape of `expected`, so a big result shows only what was asked for."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        return {k: _projection(actual[k], v) for k, v in expected.items() if k in actual}
    if isinstance(expected, list) and expected and isinstance(actual, list):
        return [_projection(a, expected[0]) for a in actual[:20]]
    return actual


def _projection_misses(tb: SimpleNamespace, actual: Any, expected: Any, path: str) -> list[dict]:
    """Where a nested expected_result value fails: the leaves (or list items) the result lacks,
    walked the way talk-bench matches it (dicts by key, each list item against a distinct item)."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = []
        for k, v in expected.items():
            sub = f"{path}.{k}"
            out += (_projection_misses(tb, actual[k], v, sub) if k in actual
                    else [{"path": sub, "expected": v, "note": "not in the result"}])
        return out
    if isinstance(expected, list) and isinstance(actual, list):
        unmatched, out = list(actual), []
        for n, item in enumerate(expected):
            hit = next((j for j, a in enumerate(unmatched) if tb.projection_match(a, item)), None)
            if hit is not None:
                unmatched.pop(hit)
                continue
            # not found: name the fields that differ in the returned item closest to it
            sub = f"{path}[{n}]"
            near = max((a for a in unmatched if isinstance(a, dict)), default=None, key=lambda a: sum(
                k in a and tb.projection_match(a[k], v) for k, v in item.items())) if isinstance(item, dict) else None
            if near is not None and any(k in near and tb.projection_match(near[k], v) for k, v in item.items()):
                closest = "the only one returned" if len(actual) == 1 else f"closest of the {len(actual)} returned"
                out += [{**m, "note": m.get("note") or closest}
                        for m in _projection_misses(tb, near, item, sub)]
            else:
                out.append({"path": sub, "expected": item, "note": f"no match among the {len(actual)} returned"})
        return out
    if tb.projection_match(actual, expected):
        return []
    return [{"path": path, "expected": expected, "actual": _projection(actual, expected)}]


def _compare_call(tb: SimpleNamespace, action: Any, record: Any, logical: bool,
                  resolve: Any) -> tuple[list[dict], list[dict]]:
    """Expected vs actual for one call: argument rows, then result rows (one per gate asked for)."""
    actual_args = record.arguments or {}
    rows = []
    compared = _compared_args(action)
    if logical and action.compare_args is not None and len(compared) < len(action.compare_args):
        rows += [{"key": k, "actual": actual_args.get(k), "ok": False, "note": "no expected value"}
                 for k in action.compare_args if k not in compared]
    for key, expected in compared.items():
        row: dict[str, Any] = {"key": key}
        if (ref := _ref_of(expected)) or _has_ref(expected):
            row["ref"] = {"action_id": ref[0], "path": ref[1]} if ref else None
            expected = resolve(expected)
        if expected is _MISSING:
            row.update(actual=actual_args.get(key), ok=False, note="value from an earlier result not available")
        else:
            row["expected"] = expected
            if key not in actual_args:
                row.update(ok=False, note="argument not passed")
            else:
                actual = row["actual"] = actual_args[key]
                row["ok"] = bool(tb.value_equal(actual, expected) if logical
                                 else tb.args_match({key: actual}, {key: expected}))
                if not row["ok"] and (note := _type_note(actual, expected, "passed")):
                    row["note"] = note
        rows.append(row)

    checks: list[dict] = []
    if not (action.require_successful_result or action.require_nonempty_result or action.expected_result):
        return rows, checks
    payload, error = tb.result_payload(record.result)
    if error or payload is None:
        msg = error.get("message") if isinstance(error, dict) else error
        return rows, [{"check": "error", "actual": msg or "no result", "ok": False}]
    if action.require_successful_result and isinstance(payload, dict):
        status, success = payload.get("status"), payload.get("success")
        checks.append({
            "check": "status", "expected": "success",
            "actual": status if status is not None else success,
            "ok": (status is None or str(status).strip().casefold() in _OK_STATUSES) and success is not False,
        })
    if action.require_nonempty_result:
        count = payload.get("record_count") if isinstance(payload, dict) else None
        if not isinstance(count, (int, float)) or isinstance(count, bool):
            records = payload.get("records") if isinstance(payload, dict) else payload
            count = (sum(len(v) if isinstance(v, (list, dict)) else bool(v) for v in records.values())
                     if isinstance(records, dict) else len(records) if isinstance(records, (list, str)) else None)
        checks.append({"check": "records", "actual": count, "ok": bool(tb.has_records(payload))})
    for key, expected in (action.expected_result or {}).items():
        has = isinstance(payload, dict) and key in payload
        check = {"check": "field", "key": key, "expected": expected,
                 "ok": bool(has and tb.projection_match(payload[key], expected))}
        if not has:
            check["note"] = "not in the result"
        else:
            check["actual"] = _projection(payload[key], expected)
            if not check["ok"] and isinstance(expected, (dict, list)):
                check["misses"] = _projection_misses(tb, payload[key], expected, key)[:12]
        checks.append(check)
    return rows, checks


def _action_checks(scenario: Any, tool_log: Any) -> dict | None:
    """Per expected / prohibited action of scenario.json: talk-bench's verdict, the call it was
    judged on and the expected-vs-actual comparison. Lists line up with scenario.json's."""
    ev = _as_dict(_as_dict(scenario).get("evaluation"))
    raw_expected = ev.get("expected_actions") or []
    raw_prohibited = ev.get("prohibited_actions") or []
    tb = _tb_matching() if raw_expected or raw_prohibited else None
    if tb is None or not (tool_log is None or isinstance(tool_log, list)):
        return None
    try:
        expected = [tb.Action.model_validate(a) for a in raw_expected]
        prohibited = [tb.Action.model_validate(a) for a in raw_prohibited]
        records = [tb.ToolCallRecord.model_validate(r) for r in tool_log or []]
        met, violated, _ = tb.verdict(expected, prohibited, records, enforce_order=bool(ev.get("enforce_order")))
    except Exception:
        return None

    # the verdict only looks at the agent's own actions and calls
    is_agent = lambda a: a.requestor in (None, "assistant")
    agent = [i for i, a in enumerate(expected) if is_agent(a)]
    met_at = dict(zip(agent, met))
    log = [(i, r) for i, r in enumerate(records) if r.requestor == "assistant"]
    ids = Counter(expected[i].action_id for i in agent if expected[i].action_id)
    by_id = {expected[i].action_id: i for i in agent if expected[i].action_id and ids[expected[i].action_id] == 1}
    deps = {i: [by_id[d] for d in dict.fromkeys(expected[i].prerequisite_action_ids) if d in by_id] for i in agent}

    def ancestors(i: int, seen: set[int]) -> set[int]:
        for j in deps[i]:
            if j not in seen:
                seen.add(j)
                ancestors(j, seen)
        return seen

    # Once an action takes a value from an earlier action's result, talk-bench matches its whole
    # chain (it and its prerequisites, transitively) with normalized values instead: formatting-
    # tolerant text ("913-555-0148" = "9135550148") but type-strict numbers (36 ≠ 36.0). Actions
    # outside such a chain keep plain matching (case-insensitive, None/"" as "null"). A prerequisite
    # can therefore miss its own credit and still count as matched for the action that uses it.
    with_ref = {i for i in agent if _has_ref(_compared_args(expected[i]))}
    normalized = {i for i in agent if i in with_ref or ancestors(i, set()) & with_ref}
    chain = normalized.union(*(ancestors(i, set()) for i in normalized))

    def call_info(pos: int) -> dict:
        raw, rec = log[pos]
        same = [p for p, (_, r) in enumerate(log) if r.tool_name == rec.tool_name]
        return {"log_index": raw, "n": same.index(pos) + 1, "of": len(same), "timestamp": rec.timestamp or None}

    # producers before consumers, so a "$action_result" reference resolves against the call chosen
    order, done = [], set()
    while len(order) < len(agent):
        ready = [i for i in agent if i not in done and all(j in done or j == i for j in deps[i])]
        ready = ready or [next(i for i in agent if i not in done)]  # a cycle: take the rest as listed
        order += ready
        done.update(ready)

    chosen: dict[int, int] = {}   # expected index -> position in `log` of the call it matched
    source: dict[int, int] = {}   # the same under normalized matching, for actions in a chain
    used: dict[str, set[int]] = {}  # calls already credited to an earlier action of the same name
    name_count = Counter(expected[i].name for i in agent)

    def resolve(value: Any) -> Any:
        if (ref := _ref_of(value)) is not None:
            j = by_id.get(ref[0])
            if j is None or j not in source:
                return _MISSING
            payload, _ = tb.result_payload(log[source[j]][1].result)
            return tb.resolve_path(payload, ref[1], default=_MISSING)
        if isinstance(value, dict):
            out = {k: resolve(v) for k, v in value.items()}
            return _MISSING if any(v is _MISSING for v in out.values()) else out
        if isinstance(value, list):
            out = [resolve(v) for v in value]
            return _MISSING if any(v is _MISSING for v in out) else out
        return value

    def misses(action: Any, pos: int, norm: bool) -> tuple[list[dict], list[dict], int]:
        rows, checks = _compare_call(tb, action, log[pos][1], norm, resolve)
        return rows, checks, sum(not r["ok"] for r in rows + checks)

    out_expected: list[dict | None] = [None] * len(expected)
    for i in order:
        a, norm = expected[i], i in normalized
        matched_at = source if norm else chosen
        candidates = [p for p, (_, r) in enumerate(log) if r.tool_name == a.name]
        if a.last_call_only:
            candidates = candidates[-1:]
        earliest = max((matched_at[j] + 1 for j in deps[i] if j in matched_at), default=0)
        taken = used.get(a.name, set()) if name_count[a.name] > 1 else set()
        # the call shown: one that passes every comparison (after the prerequisites' calls and not
        # credited to another action already, when there is one), else the one with fewest misses
        compared = [(p, *misses(a, p, norm)) for p in candidates]
        best = min(compared, key=lambda c: (c[3] > 0, c[3], c[0] < earliest, c[0] in taken, c[0]), default=None)
        entry: dict[str, Any] = {"met": met_at[i], "mode": "normalized" if norm else "plain"}
        if best is None:
            entry["status"] = "missing"
        else:
            p, rows, checks, fails = best
            entry.update(call=call_info(p), args=rows, result=checks)
            if fails == 0 and met_at[i]:
                matched_at[i] = p
                used.setdefault(a.name, set()).add(p)
            if met_at[i]:
                entry["status"] = "ok" if fails == 0 else "ok_unshown"
            elif fails:
                entry["status"] = "args" if any(not r["ok"] for r in rows) else "result"
            elif unmet := [expected[j].action_id for j in deps[i] if j not in matched_at]:
                entry.update(status="prereq", prereq=unmet)
            else:  # matches, but not after its prerequisites' calls (or only on a call another took)
                entry.update(status="order", after=[expected[j].action_id for j in deps[i]],
                             early=p < earliest)
        if i in chain and not norm:
            # how the chain sees this prerequisite: the first call passing normalized matching
            first = max((source[j] + 1 for j in deps[i] if j in source), default=0)
            p = next((p for p in candidates if p >= first and misses(a, p, True)[2] == 0), None)
            if not all(j in source for j in deps[i]):
                p = None
            if p is not None:
                source[i] = p
                if not met_at[i]:
                    entry["source_for_later"] = True
        out_expected[i] = entry

    out_prohibited: list[dict | None] = [None] * len(prohibited)
    for i, hit in zip([i for i, a in enumerate(prohibited) if is_agent(a)], violated):
        entry = {"violated": hit}
        if hit:
            p = next((p for p, (_, r) in enumerate(log)
                      if r.tool_name == prohibited[i].name and tb.record_matches(prohibited[i], r)), None)
            if p is not None:
                entry.update(call=call_info(p), arguments=log[p][1].arguments)
        out_prohibited[i] = entry
    return {"expected": out_expected, "prohibited": out_prohibited, "met": sum(met), "total": len(met)}


# ---- how each expected DB state was graded (Task & grading panel) ----
# talk-bench scores the DB factor after the run from the final DB snapshot (run_meta.json's db_state)
# and, for checks on what changed, the one taken before the call (db_state_initial.json).
# scenario.json's expected_state comes in two shapes:
#   * a field map {collection: {entity id: {field: value}}}, scored as the share of equal fields;
#   * assertions (schema_version 2-4), each all or nothing: its selector picks rows, its change
#     filter keeps those created / updated during the call, their number must fit its cardinality
#     and every one of them must have each expected field. Schema 4 first binds generated ids (one
#     row created during the call, picked by stable fields) for {"$ref": name} to stand for; a single
#     binding that does not resolve scores the whole factor 0. Schema 3 adds free-text fields an
#     LLM judge compared; the session result keeps those verdicts (db_semantic_checks).
# Selection and comparisons are talk-bench's own functions, loaded from the checkout; the rows shown
# beside a verdict are rebuilt field by field with the same comparison.

_DB_CHANGE = {
    "created": lambda before, key, row: key not in before,
    "updated": lambda before, key, row: key in before and before[key] != row,
    "changed": lambda before, key, row: key not in before or before[key] != row,
}


_TB_DB_LOCK = threading.Lock()  # two first requests at once: one lends the module name at a time


@cache
def _tb_db() -> SimpleNamespace | None:
    """talk-bench's DB-state scorer modules, loaded file by file: the talk_bench_evaluation
    package's __init__ imports its whole scoring stack (jiwer and more), which the viewer lacks."""
    if _tb_matching() is None:  # also puts talk_bench_core on sys.path
        return None
    with _TB_DB_LOCK:
        return _load_tb_db()


def _load_tb_db() -> SimpleNamespace | None:
    for repo in _source_repos():
        pkg = repo / "talk-bench" / "libs" / "talk_bench_evaluation" / "src" / "talk_bench_evaluation"
        if not (pkg / "scorers" / "db_state.py").is_file():
            continue

        def load(name: str, rel: str) -> Any:
            spec = importlib.util.spec_from_file_location(name, pkg / rel)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        # db_state.py imports this module by its package name: lend it that name while it loads
        alias = "talk_bench_evaluation.semantic_normalizer"
        lent = alias not in sys.modules
        try:
            if lent:
                sys.modules[alias] = load("_tb_semantic_normalizer", "semantic_normalizer.py")
            db = load("_tb_db_state", "scorers/db_state.py")
            lp = load("_tb_logical_projection", "scorers/logical_projection.py")
            return SimpleNamespace(
                entries=db._collection_entries, changed=lp._changed_entries,
                refs=lp._resolve_references, unresolved=lp._UNRESOLVED, resolve=lp.resolve_logical_projection,
                # schema 2 / 3: dotted paths (with __len__), type-exact numbers, normalized text
                v2=SimpleNamespace(get=db._resolve_path, missing=db._MISSING, equal=db._type_exact_equal,
                                   matches=db._matches_fields),
                # schema 4: the same, with recursive projections for nested values ($unordered lists)
                v4=SimpleNamespace(get=lp._resolve_path, missing=lp._MISSING, equal=lp.projection_value_equal,
                                   matches=lp.projection_matches),
                # the field map: plain ==
                fields=SimpleNamespace(get=db._resolve_path, missing=db._MISSING, equal=lambda a, e: a == e),
            )
        except Exception:
            return None
        finally:
            if lent:
                sys.modules.pop(alias, None)
    return None


def _db_key(key: str) -> str:
    """A row's key for display: a list collection's rows are keyed __list__:<index>."""
    return f"#{key.removeprefix('__list__:')}" if key.startswith("__list__:") else key


def _db_fields(cmp: SimpleNamespace, row: Any, fields: dict) -> list[dict]:
    """Expected vs stored per field of one row (dotted paths reach into nested values)."""
    out = []
    for path, expected in fields.items():
        actual = cmp.get(row, str(path))
        item: dict[str, Any] = {"key": str(path), "expected": expected}
        if actual is cmp.missing:
            item.update(ok=False, note="no such field")
        else:
            item.update(actual=_projection(actual, expected), ok=bool(cmp.equal(actual, expected)))
            if not item["ok"] and (note := _type_note(actual, expected, "stored")):
                item["note"] = note
        out.append(item)
    return out


def _db_assertion(tb: SimpleNamespace, cmp: SimpleNamespace, a: Any, final: dict, initial: dict | None) -> dict:
    """One assertion as talk-bench decides it, with the rows that decided it: those selected or,
    when none was, the row that came closest."""
    if not (isinstance(a, dict) and isinstance(a.get("collection"), str)
            and isinstance(a.get("selector"), dict) and isinstance(a.get("expected"), dict)):
        return {"met": False, "reason": "malformed"}
    selector, expected = a["selector"], a["expected"]
    rows = tb.entries(final, a["collection"])
    before = tb.entries(initial or {}, a["collection"])
    keep = _DB_CHANGE.get(a.get("change"))
    picked = {k: r for k, r in rows.items() if cmp.matches(r, selector)}
    matched = {k: r for k, r in picked.items() if keep is None or keep(before, k, r)}
    card, n = a.get("cardinality", "exactly_one"), a.get("expected_count")
    count_ok = {
        "exactly_one": len(matched) == 1,
        "at_least_one": len(matched) >= 1,
        "none": not matched,
        "exactly_n": isinstance(n, int) and not isinstance(n, bool) and n > 0 and len(matched) == n,
    }.get(card, False)
    fields_ok = (not expected if card == "none"
                 else bool(matched) and all(cmp.matches(r, expected) for r in matched.values()))
    met = count_ok and fields_ok
    reason = ("ok" if met else "count" if matched and not count_ok else "fields" if matched or card == "none"
              else "change" if picked else "no_rows")

    state = lambda k, r: (None if initial is None else "created" if k not in before
                          else "updated" if before[k] != r else "unchanged")
    out: dict[str, Any] = {
        "met": met, "reason": reason, "rows": len(rows), "picked": len(picked), "matched": len(matched),
        "matches": [{"key": _db_key(k), "state": state(k, r), "fields": _db_fields(cmp, r, expected)}
                    for k, r in list(matched.items())[:5]],
    }
    if not matched and card != "none" and selector and rows:
        # the closest row: of the selector's picks the change filter dropped, else the row that
        # agrees on most selector fields (on none of them: nothing worth showing)
        def closeness(item: tuple[str, dict]) -> tuple[int, bool, int]:
            k, r = item
            return (sum(x["ok"] for x in _db_fields(cmp, r, selector)), keep is None or keep(before, k, r),
                    sum(x["ok"] for x in _db_fields(cmp, r, expected)))
        k, r = max((picked or rows).items(), key=closeness)
        if picked or closeness((k, r))[0]:
            out["near"] = {"key": _db_key(k), "state": state(k, r), "fields": _db_fields(cmp, r, expected),
                           **({} if picked else {"selector": _db_fields(cmp, r, selector)})}
    return out


def _db_bindings(tb: SimpleNamespace, bindings: dict, final: dict, initial: dict | None) -> tuple[list[dict], dict]:
    """Schema 4's bindings resolved the way talk-bench resolves them (a binding may use earlier
    ones): per binding its rows and value or error, and the values that did resolve."""
    cmp, values, out = tb.v4, {}, {}
    pending = dict(bindings)
    while pending:
        progressed = False
        for name in list(pending):
            b = pending[name]
            selector = tb.refs(b.get("selector"), values) if isinstance(b, dict) else None
            if selector is tb.unresolved:
                continue
            pending.pop(name)
            progressed = True
            if not (isinstance(b, dict) and isinstance(b.get("collection"), str) and isinstance(b.get("field"), str)
                    and isinstance(selector, dict) and selector
                    and b.get("change") == "created" and b.get("cardinality") in ("exactly_one", "at_least_one")):
                out[name] = {"error": "invalid binding"}
                continue
            created = tb.changed(final, initial or {}, b["collection"], "created")
            hits = [k for k, r in created.items() if cmp.matches(r, selector)]
            info = {"collection": b["collection"], "selector": selector, "field": b["field"], "found": len(hits),
                    "rows": [_db_key(k) for k in hits[:5]]}
            if len(hits) != 1 and not (b["cardinality"] == "at_least_one" and hits):  # at_least_one: the last one
                # rows the selector picks that were there before the call do not count
                info["existing"] = sum(k not in created and cmp.matches(r, selector)
                                       for k, r in tb.entries(final, b["collection"]).items())
                out[name] = {**info, "error": f"expected {'at least' if b['cardinality'] == 'at_least_one' else 'exactly'} one created row, found {len(hits)}"}
                continue
            bound = cmp.get(created[hits[-1]], b["field"])
            if bound is cmp.missing or isinstance(bound, (dict, list)):
                out[name] = {**info, "error": f"the row has no plain {b['field']} value"}
            else:
                values[name] = bound
                out[name] = {**info, "value": bound}
        if not progressed:
            out.update({name: {"error": "uses a binding that did not resolve"} for name in pending})
            break
    return [{"name": name, **out[name]} for name in bindings if name in out], values


def _db_checks(scenario: Any, final: Any, initial: Any, semantic: Any) -> dict | None:
    """Per expected_state entry of scenario.json: talk-bench's verdict and the DB rows behind it.
    Items line up with expected_state's assertions, or with its (collection, entity) pairs."""
    ev = _as_dict(_as_dict(scenario).get("evaluation"))
    es = _as_dict(ev.get("expected_state"))
    version = es.get("schema_version")
    tb = _tb_db() if es and version in (None, 2, 3, 4) else None
    if tb is None:
        return None
    final = final if isinstance(final, dict) else None
    initial = initial if isinstance(initial, dict) else None
    try:
        return (_db_assertion_checks(tb, es, final, initial, semantic, binary=ev.get("scoring") == "binary") if version
                else _db_field_checks(tb, es, final))
    except Exception:
        return None


def _db_field_checks(tb: SimpleNamespace, es: dict, final: dict | None) -> dict:
    items = []
    for coll, entities in es.items():
        stored = (final or {}).get(coll) or {}
        for entity, fields in entities.items():
            row = stored.get(entity) if isinstance(stored, dict) else None
            checks = _db_fields(tb.fields, row or {}, fields)
            items.append({"met": all(c["ok"] for c in checks), "found": isinstance(row, dict), "fields": checks})
    total = sum(len(i["fields"]) for i in items)
    met = sum(c["ok"] for i in items for c in i["fields"])
    return {"format": "fields", "unit": "fields", "met": met, "total": total,
            "score": 0.0 if final is None else round(met / total, 4) if total else 1.0,
            "problem": "no_db" if final is None else None, "items": items}


def _db_assertion_checks(tb: SimpleNamespace, es: dict, final: dict | None, initial: dict | None,
                         semantic: Any, binary: bool = False) -> dict:
    """binary (must-do checks, scorers/binary_outcome.py): each assertion is its own check, so schema 4
    needs no bindings and a missing baseline fails only the assertions that name a change; a missing
    final DB or a binding that does not resolve still fails them all."""
    version, assertions, bindings = es["schema_version"], es.get("assertions"), es.get("bindings")
    if binary and version == 4 and bindings is None:
        bindings = {}
    out: dict[str, Any] = {"format": "assertions", "unit": "assertions", "schema_version": version, "problem": None}
    if not isinstance(assertions, list):
        return {**out, "problem": "malformed", "met": 0, "total": 0, "score": 1.0 if version < 4 else 0.0, "items": []}
    out.update(total=len(assertions), items=[])
    changes = any(isinstance(a, dict) and a.get("change") for a in assertions)
    if final is None:
        out["problem"] = "no_db"
    elif version == 4 and not isinstance(bindings, dict):
        out["problem"] = "malformed"
    elif initial is None and (changes or version == 4 and bindings) and not binary:
        out["problem"] = "no_baseline"  # talk-bench cannot score it: 0
    cmp = tb.v4 if version == 4 else tb.v2
    values: dict = {}
    if version == 4 and final is not None and isinstance(bindings, dict):
        if bindings:
            out["bindings"], values = _db_bindings(tb, bindings, final, initial)
        if not out["problem"] and tb.resolve(final, es, initial)[1]:
            out["problem"] = "binding"
    judged = {c.get("assertion_index"): c for c in semantic or [] if isinstance(c, dict)}

    for i, raw in enumerate(assertions):
        a = tb.refs(raw, values) if version == 4 else raw
        if final is None:
            item = {"met": False, "reason": "no_db"}
        elif a is tb.unresolved:
            item = {"met": False, "reason": "binding"}
        elif binary and initial is None and isinstance(a, dict) and a.get("change"):
            item = {"met": False, "reason": "no_baseline"}
        else:
            item = _db_assertion(tb, cmp, a, final, initial)
            sem = a.get("semantic_expected") if version == 3 and isinstance(a, dict) else None
            if isinstance(sem, dict) and sem:
                # free-text fields: the judge's stored verdict decides (no verdict: not met)
                c = _as_dict(judged.get(i))
                stored = next((f.get("fields") for f in c.get("actual_fields") or [] if isinstance(f, dict)), None) or {}
                item["semantic"] = [{"key": k, "expected": v, **({"actual": stored[k]} if k in stored else {}),
                                     "ok": c.get("met") is True} for k, v in sem.items()]
                item["semantic_why"] = c.get("justification") or "no judge verdict stored"
                if item["met"] and c.get("met") is not True:
                    item.update(met=False, reason="semantic")
            if out["problem"]:
                item.update(alone=item["met"], met=False)
        out["items"].append(item)
    out["met"] = sum(i["met"] for i in out["items"])
    out["score"] = 0.0 if out["problem"] else round(out["met"] / len(assertions), 4) if assertions else 1.0
    return out


# ---- how the reward combines (Task & grading panel, run page's lost points) ----
# talk-bench has two reward models (talk_bench_evaluation.score_scenario). "multiplicative" is the
# product of the reward_basis factors. "gated" (talk-bench's default since 2026-11, used for domains
# whose tool_spec.json gives each tool a `kind`): every critical item must hold — each
# write/notify/transfer expected action (a tool missing from the spec counts as critical), the DB
# state (score 1.0) and, when enforced, state integrity — and every other item (read/search/preview
# actions and NL assertions weigh 2, communicate_info 2 for tier core, 1 for tier procedure) forms
# one weighted pool that must reach pass_at1_threshold. reward = pool × critical fraction.
# _grading lays each criterion out under that model with its verdict, so the panel can say what cost
# the scenario its pass. A result scored before the gated model existed is re-scored here from its
# own verdicts (and the panel says so); a gated result keeps its stored reward and pass.

_CRITICAL_KINDS = frozenset({"write", "notify", "transfer"})
_POOL_ACTION_WEIGHT = 2.0
_POOL_NL_WEIGHT = 2.0
_TIER_WEIGHTS = {"core": 2.0, "procedure": 1.0}
_DEFAULT_PASS_THRESHOLD = 0.8  # BenchmarkConfig.pass_at1_threshold, when the run has no config_snapshot


def _domain_tool_kinds(domain: str) -> dict[str, str]:
    """{tool name: kind} from the domain's tool_spec.json in the checkout; {} when it declares none
    (talk-bench then keeps the multiplicative reward)."""
    if not re.fullmatch(r"[\w-]+", domain or ""):
        return {}
    for repo in _source_repos():
        spec = repo / "talk-bench" / "libs" / "talk_bench_domains" / "src" / "talk_bench_domains" / domain / "tool_spec.json"
        with contextlib.suppress(OSError):
            return dict(_tool_kinds_file(str(spec), spec.stat().st_mtime_ns))
    return {}


@lru_cache(maxsize=32)
def _tool_kinds_file(path: str, _mtime: int) -> tuple[tuple[str, str], ...]:
    specs = _load_json(Path(path))
    if isinstance(specs, dict):
        specs = specs.get("tools", [])
    if not isinstance(specs, list):
        return ()
    return tuple((str(s["name"]), str(s["kind"])) for s in specs
                 if isinstance(s, dict) and s.get("name") and s.get("kind"))


def _communicate_met_flags(criteria: list[str], checks: list[dict]) -> list[bool]:
    """talk-bench's score_scenario._communicate_met_flags: one flag per criterion, matched to the
    judge's checks by text, then by position for a check whose text names no criterion."""
    by_text: dict[str, list[bool]] = {}
    for check in checks:
        by_text.setdefault(str(check.get("expected_info", "")), []).append(bool(check.get("met", False)))
    texts = set(criteria)
    flags = []
    for i, text in enumerate(criteria):
        queue = by_text.get(text)
        if queue:
            flags.append(queue.pop(0))
        elif i < len(checks) and str(checks[i].get("expected_info", "")) not in texts:
            flags.append(bool(checks[i].get("met", False)))
        else:
            flags.append(False)
    return flags


def _crit_text(c: Any) -> str:
    return c if isinstance(c, str) else str(_as_dict(c).get("text", c))


# ---- binary must-do / must-say outcome (talk-bench scorers/binary_outcome.py, 2026-11-18) ----
# Cedarway, Harborstone and Everfield tasks carry evaluation.scoring = "binary": the session passes iff
# every check holds (DB assertions, no other changes, required / forbidden calls, must_say). There is
# no judge and nothing to weigh, so the stored binary_checks are the verdicts; the viewer only adds
# what a reader needs next to them (the cited policy sentences, the turns the evidence points at).

@cache
def _tb_split_policy() -> Callable[[str], list] | None:
    """talk_bench_domains.policy_units.split_policy, loaded by file (it imports nothing of talk-bench)."""
    for repo in _source_repos():
        path = repo / "talk-bench" / "libs" / "talk_bench_domains" / "src" / "talk_bench_domains" / "policy_units.py"
        if not path.is_file():
            continue
        try:
            spec = importlib.util.spec_from_file_location("_tb_policy_units", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module  # @dataclass looks its module up while the class is built
            spec.loader.exec_module(module)
            return module.split_policy
        except Exception:
            return None
    return None


@lru_cache(maxsize=16)
def _policy_units(policy: str) -> dict[str, dict]:
    split = _tb_split_policy()
    if split is None or not policy:
        return {}
    return {u.hash: {"text": u.text, "section": u.section, "label": u.label, "line": u.line} for u in split(policy)}


def _binary_refs(ev: dict) -> list[str]:
    """Every policy hash a binary scenario's checks cite, in panel order."""
    es = _as_dict(ev.get("expected_state"))
    refs: list[Any] = []
    for a in es.get("assertions") or []:
        refs += _as_dict(a).get("policy_ref") or []
    refs += es.get("integrity_policy_ref") or []
    for key in ("expected_actions", "prohibited_actions", "must_say"):
        for c in ev.get(key) or []:
            refs += _as_dict(c).get("policy_ref") or []
    return list(dict.fromkeys(r for r in refs if isinstance(r, str)))


def _binary_policy(sc: dict) -> dict[str, dict]:
    """{hash: sentence} for the policy sentences the checks cite, from the policy the run itself had
    (scenario.json's policy). A hash the policy lacks is left out: the panel then shows the bare hash."""
    refs = _binary_refs(_as_dict(sc.get("evaluation")))
    units = _policy_units(str(sc.get("policy") or "")) if refs else {}
    return {h: units[h] for h in refs if h in units}


def _binary_stream(conversation: Any, tool_log: Any) -> dict[int, dict]:
    """The stream talk-bench's binary checks cite by index (talk_bench_core.streams
    merge_conversation_and_tools as run_loader builds it): every conversation.json turn and the
    agent's own tool_log.json calls, by timestamp, a tool ahead of a turn on a tie, 1-based."""
    items: list[tuple[float, int, dict]] = []
    for j, c in enumerate(tool_log if isinstance(tool_log, list) else []):
        if isinstance(c, dict) and (c.get("requestor") or "assistant") == "assistant" and isinstance(c.get("timestamp"), (int, float)):
            items.append((c["timestamp"], 0, {"kind": "tool", "log": j, "tool": c.get("tool_name"), "timestamp": c["timestamp"]}))
    for i, t in enumerate(conversation if isinstance(conversation, list) else []):
        if isinstance(t, dict) and t.get("speaker") in ("agent", "user") and isinstance(t.get("timestamp"), (int, float)):
            items.append((t["timestamp"], 1, {"kind": t["speaker"], "conv": i, "text": str(t.get("text") or ""),
                                              "timestamp": t["timestamp"]}))
    items.sort(key=lambda x: (x[0], x[1]))  # stable: same-kind ties keep log / conversation order
    return {n: x[2] for n, x in enumerate(items, 1)}


def _binary_grading(sc: dict, tc: dict, conversation: Any = None, tool_log: Any = None) -> dict:
    ev = _as_dict(sc.get("evaluation"))
    checks = [_as_dict(c) for c in tc.get("binary_checks") or []]
    say = {str(_as_dict(c).get("id")): _as_dict(c) for c in ev.get("must_say") or []}
    actions = {str(_as_dict(a).get("check_id")): _as_dict(a) for a in (ev.get("expected_actions") or []) + (ev.get("prohibited_actions") or [])}

    def subject(c: dict) -> str:
        kind = c.get("kind")
        if kind == "state":
            return str(_as_dict(c.get("evidence")).get("collection") or "")
        if kind in ("action", "forbidden_action"):
            return str(actions.get(str(c.get("id")), {}).get("name") or "")
        if kind == "say":
            return " + ".join(dict.fromkeys(str(_as_dict(v).get("kind")) for v in say.get(str(c.get("id")), {}).get("values") or []))
        return ""

    items = [{"channel": c.get("group"), "kind": c.get("kind"), "id": c.get("id"), "template": c.get("template"),
              "subject": subject(c), "label": " ".join(filter(None, [str(c.get("id") or ""), subject(c)])),
              "met": c.get("passed"), "detail": c.get("detail"), "critical": True, "weight": None} for c in checks]
    out: dict[str, Any] = {
        "model": "binary", "stored_model": tc.get("reward_model"), "items": items, "known": bool(checks),
        "passed": tc.get("passed"), "reward": tc.get("reward"),
        "must_do_passed": tc.get("must_do_passed"), "must_say_passed": tc.get("must_say_passed"),
        "prohibited": bool(tc.get("prohibited_violated")),
    }
    if conversation is not None or tool_log is not None:
        stream = _binary_stream(conversation, tool_log)
        cited = {i for c in checks for k, v in _as_dict(c.get("evidence")).items()
                 if k in ("turns", "assent", "after", "before") for i in (v if isinstance(v, list) else [v])
                 if isinstance(i, int)}
        out["stream"] = {i: stream[i] for i in sorted(cited) if i in stream}
    return out


def _grading(scenario: Any, session: Any, action_checks: dict | None, config: Any,
             conversation: Any = None, tool_log: Any = None) -> dict | None:
    """Every scored criterion of one scenario with its verdict and, under the gated model, whether
    it is a critical (gate) item or its weight in the pool, plus the resulting gate / pool / pass.
    A binary-scored scenario (must do / must say) lists its checks instead, see _binary_grading."""
    sc, tc = _as_dict(scenario), _as_dict(_as_dict(session).get("task_completion"))
    ev, config = _as_dict(sc.get("evaluation")), _as_dict(config)
    if tc and (tc.get("reward_model") == "binary" or ev.get("scoring") == "binary"):
        return _binary_grading(sc, tc, conversation, tool_log)
    if not tc or not ev.get("reward_basis") or tc.get("source") == "authoritative":
        return None
    basis = {str(b).lower() for b in ev["reward_basis"]}
    threshold = config.get("pass_at1_threshold")
    threshold = float(threshold) if isinstance(threshold, (int, float)) else _DEFAULT_PASS_THRESHOLD
    stored = tc.get("reward_model") or "multiplicative"
    kinds = _domain_tool_kinds(str(sc.get("domain") or ""))
    gated = stored == "gated" or (bool(kinds) and config.get("reward_model", "gated") == "gated")
    enforce = config.get("state_integrity_mode", "enforce") == "enforce"
    items: list[dict[str, Any]] = []

    def add(channel: str, met: Any, label: str, critical: bool | None = None, weight: float | None = None, **extra):
        items.append({"channel": channel, "label": label, "met": met,
                      "critical": critical if gated else None, "weight": weight if gated else None, **extra})

    if "action" in basis:
        checks = (action_checks or {}).get("expected") or []
        failures = set(tc.get("critical_failures") or [])
        for i, a in enumerate(ev.get("expected_actions") or []):
            a = _as_dict(a)
            if a.get("requestor") not in (None, "assistant"):
                continue
            name = str(a.get("name") or f"#{i}")
            critical = kinds.get(name, "write") in _CRITICAL_KINDS
            met = _as_dict(checks[i]).get("met") if i < len(checks) else None
            if met is None and stored == "gated" and critical:
                met = f"action:{name}" not in failures
            if met is None and tc.get("action_score") == 1:
                met = True
            add("action", met, name, critical, None if critical else _POOL_ACTION_WEIGHT, index=i, kind=kinds.get(name))
    if "db" in basis and ev.get("expected_state") is not None and isinstance(tc.get("db_state_score"), (int, float)):
        add("db", tc["db_state_score"] >= 1, "db_state", True, score=tc["db_state_score"])
        integrity = tc.get("state_integrity_score")
        if enforce and isinstance(integrity, (int, float)):
            add("integrity", integrity >= 1, "state_integrity", True, score=integrity)
    criteria = ev.get("communicate_info") or []
    if "communicate" in basis and criteria:
        texts = [_crit_text(c) for c in criteria]
        flags = _communicate_met_flags(texts, [_as_dict(c) for c in tc.get("communicate_checks") or []])
        for i, (text, met) in enumerate(zip(texts, flags)):
            tier = _as_dict(criteria[i]).get("tier") or "core"
            add("communicate", met, text, False, _TIER_WEIGHTS.get(tier, _TIER_WEIGHTS["core"]), index=i, tier=tier)
    nl = ev.get("nl_assertions") or []
    if "nl_assertion" in basis and nl:
        nl_checks = tc.get("nl_assertion_checks") or []
        for i, c in enumerate(nl):
            met = i < len(nl_checks) and bool(_as_dict(nl_checks[i]).get("met", False))
            add("nl", met, _crit_text(c), False, _POOL_NL_WEIGHT, index=i)

    out: dict[str, Any] = {"model": "gated" if gated else "multiplicative", "stored_model": stored,
                           "threshold": threshold, "items": items,
                           "known": all(it["met"] is not None for it in items),
                           "prohibited": bool(tc.get("prohibited_violated"))}
    if not gated:
        return out
    crit = [it for it in items if it["critical"]]
    pool = [it for it in items if not it["critical"]]
    acts = [it for it in crit if it["channel"] == "action"]
    critical_score = (sum(bool(it["met"]) for it in acts) / len(acts)) if acts else 1.0
    for it in crit:
        if it["channel"] != "action":
            critical_score *= it["score"]
    pool_weight = sum(it["weight"] for it in pool)
    pool_met = sum(it["weight"] for it in pool if it["met"])
    pool_score = pool_met / pool_weight if pool_weight else 1.0
    gate = all(it["met"] for it in crit)
    out.update(pool_weight=pool_weight, pool_met=pool_met, pool_score=round(pool_score, 4),
               critical_total=len(crit), critical_met=sum(bool(it["met"]) for it in crit), gate_passed=gate,
               reward=round(pool_score * critical_score, 4), passed=gate and pool_score >= threshold)
    if out["prohibited"]:  # talk-bench stops at a prohibited action / disclosure: reward 0
        out.update(reward=0.0, passed=False)
    if stored == "gated":  # the stored verdict is the authority
        out.update(reward=tc.get("reward", out["reward"]), passed=tc.get("passed", out["passed"]),
                   gate_passed=tc.get("critical_gate_passed", out["gate_passed"]),
                   pool_score=tc.get("weighted_pool_score", out["pool_score"]))
    return out


@app.get("/api/run_losses")
def api_run_losses(path: str = Query(...)):
    """Per scenario of a run, the criteria it missed (see _grading), for the run page's lost-points
    summary. Recomputed only when the run's result files change."""
    run_dir = _data_dir_at_depth(path, 1, "run")
    stamp = tuple(_mtime_ns(run_dir / f) for f in ("results.json", "talk_bench_evaluation_result.json"))
    return _run_losses(str(run_dir), stamp)


def _mtime_ns(p: Path) -> int:
    try:
        return p.stat().st_mtime_ns
    except OSError:
        return 0


@lru_cache(maxsize=8)
def _run_losses(run_dir_s: str, _stamp: tuple) -> dict[str, Any]:
    run_dir = Path(run_dir_s)
    eval_res = _load_json(run_dir / "talk_bench_evaluation_result.json") or {}
    config = eval_res.get("config_snapshot") or {}
    sessions = {s.get("session_id"): s for s in eval_res.get("session_results") or [] if isinstance(s, dict)}

    def one(sdir: Path) -> dict[str, Any] | None:
        session = sessions.get(sdir.name)
        if not session:
            return None
        scenario = _load_json(sdir / "scenario.json")
        g = _grading(scenario, session, _action_checks(scenario, _load_json(sdir / "tool_log.json")), config)
        if g is None:
            return None
        g["id"] = sdir.name
        g["stored_passed"] = _as_dict(session.get("task_completion")).get("passed")
        g["lost"] = [{k: it.get(k) for k in ("channel", "label", "critical", "weight", "tier", "kind", "template", "subject", "detail")
                      if k in it}
                     for it in g.pop("items") if it["met"] is False]
        return g

    with ThreadPoolExecutor(max_workers=8) as pool:
        scenarios = [g for g in pool.map(one, _scenario_dirs(run_dir)) if g]
    return {"scenarios": scenarios}


def _run_meta(sdir: Path) -> dict[str, Any]:
    """run_meta.json without db_state (huge and rarely needed inline)."""
    meta = _load_json(sdir / "run_meta.json")
    meta = dict(meta) if isinstance(meta, dict) else {}
    meta.pop("db_state", None)
    return meta


# ---- LLM calls recorded by tools/llm_proxy.py ----
# The proxy sits between a local agent platform and Azure OpenAI and writes one file per call to
# <data dir>/.llm-calls/<YYYYMMDD>/<HHMMSS.mmm>-<id>.json (local time). Calls carry no trial id, so a
# trial gets the calls made while it ran — right for local runs, which run one trial at a time.
LLM_CALLS_DIR = DATA_DIR / ".llm-calls"
_LLM_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_LLM_DAY_RE = re.compile(r"^\d{8}$")


@lru_cache(maxsize=4096)
def _llm_record(path: str) -> dict | None:
    rec = _load_json(Path(path))
    return rec if isinstance(rec, dict) else None


def _llm_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # [{"type": "text", "text": ...}, ...]
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


_LLM_NAME_RE = re.compile(r"(?m)^#+\s*Your name is ([^.\n]+)\.")
_LLM_ROLE_RE = re.compile(r"virtual agent called (\w[\w ]*?)[,.]")


def _llm_agent_label(msgs: list, system: str) -> str:
    """Which agent made the call: ai-agent-system prompts say "### Your name is X." at a line start (the
    few-shot examples quote it inside JSON strings, so they don't match) and the coordinator's system
    prompt says "a special virtual agent called Coordinator". Else the system prompt's first line."""
    names = [n for m in msgs if isinstance(m, dict) for n in _LLM_NAME_RE.findall(_llm_text(m.get("content")))]
    role = _LLM_ROLE_RE.search(system)
    if names or role:
        return " · ".join(x for x in (role and role.group(1), names[-1] if names else None) if x)
    return next((ln.strip() for ln in system.splitlines() if ln.strip()), "")[:140]


def _llm_summary(rec: dict, day: str) -> dict:
    req = rec.get("request") if isinstance(rec.get("request"), dict) else {}
    msgs = req.get("messages") or []
    resp = rec.get("response") if isinstance(rec.get("response"), dict) else {}
    usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
    system = next((_llm_text(m.get("content")) for m in msgs if isinstance(m, dict) and m.get("role") in ("system", "developer")), "")
    last = next((m for m in reversed(msgs) if isinstance(m, dict)), {})
    error = rec.get("error") or (resp["error"].get("message") if isinstance(resp.get("error"), dict) else None)
    return {
        "id": rec.get("id"), "day": day, "t": rec.get("started_at"), "end": rec.get("ended_at"),
        "ttfb_ms": rec.get("ttfb_ms"), "latency_ms": rec.get("latency_ms"), "status": rec.get("status"),
        "conn_reused": rec.get("conn_reused"), "connect_ms": rec.get("connect_ms"), "retried": bool(rec.get("retried_after")),
        "error": error, "deployment": rec.get("deployment"), "upstream": rec.get("upstream"), "stream": rec.get("stream"),
        "resp_model": resp.get("model") if isinstance(resp.get("model"), str) else None,
        "messages": len(msgs), "tools": len(req.get("tools") or []),
        "title": _llm_agent_label(msgs, system),
        "last_role": last.get("role"), "last_input": _llm_text(last.get("content"))[:200],
        "content": (resp.get("content") or "")[:300] if isinstance(resp.get("content"), str) else None,
        "tool_calls": [tc.get("name") for tc in resp.get("tool_calls") or [] if isinstance(tc, dict)],
        "finish_reason": resp.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "routed": _router_brief_for(rec),
        "interaction_id": rec.get("interaction_id"),
    }


# ---- Calls a router behind the proxy sent on to another model ----
# A router between tools/llm_proxy.py and Azure (e.g. qwen-action-router's router.py) can send some calls — the
# Action Agent's — to another model. With --record it writes <dir>/<YYYYMMDD-HHMMSS.ffffff>.json (local time, when
# the answer came back) for every call it sent: the request as received (the body the proxy recorded,
# "original_request"), the request it actually sent after rewriting it for that model ("request"), the model's raw
# response, status and seconds. VIEWER_ROUTER_RECORDS (":"-separated dirs) shows those beside the proxy's calls.
# A call is matched to a record by an identical request body. The router answers a backend retry of the same body
# from the copy still in flight or just finished and records nothing for it, so a retry matches that copy.
ROUTER_RECORD_DIRS = [Path(p.strip()).expanduser() for p in os.environ.get("VIEWER_ROUTER_RECORDS", "").split(":") if p.strip()]
_ROUTER_NAME_RE = re.compile(r"^(\d{8}-\d{6}\.\d{6})\.json$")
_router_lock = threading.Lock()
_router_index: dict[str, list[tuple[float, float, str]]] = {}  # request body hash -> [(sent at, answered at, path)]
_router_seen: set[str] = set()
_router_dir_mtime: dict[Path, float] = {}


def _body_hash(body: Any) -> str:
    return hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _router_index_update() -> None:
    """Index the record files not read yet; a directory is listed again only when its mtime changed."""
    for d in ROUTER_RECORD_DIRS:
        try:
            mtime = d.stat().st_mtime
        except OSError:
            continue
        if _router_dir_mtime.get(d) == mtime:
            continue
        complete = True
        for f in d.iterdir():
            m = _ROUTER_NAME_RE.match(f.name)
            if not m or str(f) in _router_seen:
                continue
            rec = _load_json(f)
            if not isinstance(rec, dict) or not isinstance(rec.get("original_request"), dict):
                complete = False  # still being written: read it again at the next lookup
                continue
            _router_seen.add(str(f))
            answered = datetime.strptime(m.group(1), "%Y%m%d-%H%M%S.%f").timestamp()
            secs = rec.get("seconds") if isinstance(rec.get("seconds"), (int, float)) else 0
            _router_index.setdefault(_body_hash(rec["original_request"]), []).append((answered - secs, answered, str(f)))
        if complete:
            _router_dir_mtime[d] = mtime


def _router_match(rec: dict) -> tuple[str, str] | None:
    """(record path, how) for a proxy call the router sent on, how being "sent" (the router sent this very call),
    "joined" (a retry that waited for the identical request already in flight) or "reused" (answered with the
    identical request's answer that had just come back)."""
    t = rec.get("started_at")
    if not ROUTER_RECORD_DIRS or not isinstance(rec.get("request"), dict) or not isinstance(t, (int, float)):
        return None
    key = _body_hash(rec["request"])
    with _router_lock:
        _router_index_update()
        cands = list(_router_index.get(key) or [])
    own = [c for c in cands if abs(c[0] - t) <= 1.5]
    if own:
        return min(own, key=lambda c: abs(c[0] - t))[2], "sent"
    flying = [c for c in cands if c[0] < t <= c[1] + 0.5]
    if flying:
        return min(flying, key=lambda c: c[1])[2], "joined"
    done = [c for c in cands if c[1] < t <= c[1] + 300]
    if done:
        return max(done, key=lambda c: c[1])[2], "reused"
    return None


def _router_message(resp: Any) -> tuple[dict, dict]:
    """(first choice, its message) of a raw chat-completion response; empty dicts when there is none."""
    choice = ((resp.get("choices") or [{}]) if isinstance(resp, dict) else [{}])[0]
    choice = choice if isinstance(choice, dict) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    return choice, msg


@lru_cache(maxsize=8192)
def _router_brief(path: str) -> dict | None:
    rec = _load_json(Path(path))
    if not isinstance(rec, dict):
        return None
    req = rec.get("request") if isinstance(rec.get("request"), dict) else {}
    resp = rec.get("response")
    choice, msg = _router_message(resp)
    usage = resp.get("usage") if isinstance(resp, dict) and isinstance(resp.get("usage"), dict) else {}
    error = resp.get("error") if isinstance(resp, dict) else (resp if isinstance(resp, str) else None)
    return {
        "file": Path(path).name, "status": rec.get("status"), "seconds": rec.get("seconds"),
        "model": (resp.get("model") if isinstance(resp, dict) else None) or req.get("model"),
        # where the router sent it: names the model when the model field is only a placeholder ("baseten-model")
        "endpoint": urlsplit(rec["local"]).hostname if isinstance(rec.get("local"), str) else None,
        "tool_choice": req.get("tool_choice"), "max_tokens": req.get("max_tokens") or req.get("max_completion_tokens"),
        "finish_reason": choice.get("finish_reason"),
        "tool_calls": [(tc.get("function") or {}).get("name") for tc in msg.get("tool_calls") or [] if isinstance(tc, dict)],
        "content": (msg.get("content") or "")[:300] if isinstance(msg.get("content"), str) else None,
        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
        "error": (error.get("message") if isinstance(error, dict) else str(error))[:300] if error else None,
    }


def _router_brief_for(rec: dict) -> dict | None:
    match = _router_match(rec)
    brief = _router_brief(match[0]) if match else None
    return dict(brief, how=match[1]) if brief else None


def _router_full_for(rec: dict) -> dict | None:
    """The router's record of the call: the rewritten request it sent and the model's raw response."""
    match = _router_match(rec)
    full = _load_json(Path(match[0])) if match else None
    if not isinstance(full, dict):
        return None
    return {"file": Path(match[0]).name, "how": match[1], "status": full.get("status"), "seconds": full.get("seconds"),
            "request": full.get("request"), "response": full.get("response")}


def _llm_calls_between(start: float | None, end: float | None) -> list[dict]:
    return [_llm_summary(rec, day) for day, rec in _llm_records_between(start, end)]


def _llm_records_between(start: float | None, end: float | None) -> list[tuple[str, dict]]:
    """(day, full record) of every call the proxy recorded between start and end, oldest first."""
    if start is None or end is None or not LLM_CALLS_DIR.is_dir():
        return []
    out, day = [], datetime.fromtimestamp(start).date()
    while day <= datetime.fromtimestamp(end).date():
        ddir = LLM_CALLS_DIR / day.strftime("%Y%m%d")
        if ddir.is_dir():
            lo = datetime.fromtimestamp(start - 1).strftime("%H%M%S") if day == datetime.fromtimestamp(start).date() else ""
            for f in sorted(ddir.glob("*.json")):
                if f.name[:6] < lo:
                    continue
                rec = _llm_record(str(f))
                if (rec and rec.get("method", "POST") == "POST" and rec.get("started_at") is not None
                        and start <= rec["started_at"] <= end):  # GETs are port probes, not LLM calls
                    out.append((ddir.name, rec))
        day = date.fromordinal(day.toordinal() + 1)
    return sorted(out, key=lambda dr: dr[1]["started_at"])


def _trial_window(sdir: Path, conversation: Any, meta: dict) -> tuple[float | None, float | None]:
    """When the trial ran: the timeline header's wall clock plus total_duration_ms, else the turn timestamps."""
    start = None
    try:
        with (sdir / "timeline.ndjson").open() as f:
            head = json.loads(f.readline() or "{}")
        if head.get("kind") == "header" and head.get("start_wall_ns"):
            start = head["start_wall_ns"] / 1e9
    except (OSError, ValueError):
        pass
    stamps = [t.get("timestamp") for t in conversation or [] if isinstance(t, dict) and isinstance(t.get("timestamp"), (int, float))]
    if start is None and stamps:
        start = min(stamps) - 30
    dur = meta.get("total_duration_ms")
    end = start + dur / 1000 if start is not None and isinstance(dur, (int, float)) else (max(stamps) if stamps else None)
    return (start - _LLM_PAD_BEFORE if start is not None else None), (end + _LLM_PAD_AFTER if end is not None else None)


_LLM_PAD_BEFORE, _LLM_PAD_AFTER = 2, 5  # seconds a trial's LLM call window reaches past its own run


def _trial_conversation_id(sdir: Path) -> str | None:
    """The trial's conversation as the platform knows it (talk-bench's platform_ids.json): ai-agent-system tags each
    LLM call with it (x-va-interaction-id, recorded by tools/llm_proxy.py as interaction_id). None for other agents."""
    ids = _load_json(sdir / "platform_ids.json")
    conv = ids.get("conversation_id") if isinstance(ids, dict) else None
    return conv if isinstance(conv, str) and conv else None


# A finished trial keeps its own copy of those calls in <trial>/llm_calls.json, so they stay with it
# when the run is moved or copied elsewhere, or .llm-calls is cleaned. Written by the viewer when a
# test's run is archived, by Sync, and when the trial page is opened; never by talk-bench.
LLM_CALLS_FILE = "llm_calls.json"


def _finished_trial_window(sdir: Path) -> tuple[float, float] | None:
    meta = _load_json(sdir / "run_meta.json")
    if not isinstance(meta, dict):
        return None
    start, end = _trial_window(sdir, _load_json(sdir / "conversation.json"), meta)
    return (start, end) if start is not None and end is not None else None


def _snapshot_llm_calls(sdir: Path) -> int | None:
    """Copy the calls made while a finished trial ran into its llm_calls.json: how many it holds, or
    None when the trial is still running. Rewritten when the trial's time window moved (a --resume
    ran it again); nothing is written when the proxy recorded no call in that window."""
    own = _finished_trial_window(sdir)
    if own is None:
        return None
    window = [round(own[0], 3), round(own[1], 3)]
    path = sdir / LLM_CALLS_FILE
    saved = _load_json(path)
    if isinstance(saved, dict) and saved.get("window") == window:
        return len(saved.get("calls") or [])
    conv = _trial_conversation_id(sdir)
    recs = _llm_records_between(*own)
    if conv:  # a call the platform tagged with another conversation is another trial's, whenever it ran
        recs = [(day, rec) for day, rec in recs if rec.get("interaction_id") in (None, conv)]
    cut = own[1]
    if any(not conv or rec.get("interaction_id") != conv for _, rec in recs):
        # Calls that name no conversation: the window's tail padding reaches into the next trial's, so the ones in
        # it stop where that one starts. Only the padding: a sibling running in parallel starts inside the trial.
        later = [w[0] for sib in _scenario_dirs(sdir.parent) if sib != sdir
                 for w in [_finished_trial_window(sib)] if w and own[0] < w[0] < own[1]]
        cut = min(later, default=own[1])
        recs = [(day, rec) for day, rec in recs if (conv and rec.get("interaction_id") == conv)
                or rec["started_at"] < cut or rec["started_at"] <= own[1] - _LLM_PAD_AFTER]
    if recs:
        _write_json(path, {"source": "tools/llm_proxy.py via the runs viewer", "window": window,
                           "until": round(cut, 3), "calls": [dict(rec, day=day) for day, rec in recs]})
    elif path.exists():  # an earlier attempt's calls
        path.unlink()
    return len(recs)


def _snapshot_run_llm_calls(run_dir: Path) -> None:
    for sdir in _scenario_dirs(run_dir) if run_dir.is_dir() else []:
        try:
            _snapshot_llm_calls(sdir)
        except OSError:
            pass


def _trial_llm_calls(sdir: Path, path: str) -> tuple[list[dict], int]:
    """The trial's saved calls (written now if missing); the proxy's folder while it is still running. Calls of other
    trials that ran at the same time are left out (_own_llm_records): the calls, and how many were left out."""
    try:
        _snapshot_llm_calls(sdir)
    except OSError:
        pass
    saved = _load_json(sdir / LLM_CALLS_FILE)
    if isinstance(saved, dict) and isinstance(saved.get("calls"), list):
        recs = [(rec.get("day") or "", rec) for rec in saved["calls"] if isinstance(rec, dict)]
        extra = {"path": path}
    else:
        meta = _load_json(sdir / "run_meta.json")
        recs = _llm_records_between(*_trial_window(sdir, _load_json(sdir / "conversation.json"),
                                                   meta if isinstance(meta, dict) else {}))
        extra = {}
    own = _own_llm_records(sdir, recs)
    return [dict(_llm_summary(rec, day), **extra) for day, rec in own], len(recs) - len(own)


# Calls recorded before ai-agent-system tagged them with their conversation (see _trial_conversation_id) name no
# conversation, so a trial's time window also holds the calls
# of trials running at the same time (parallel trials, runs started side by side). ai-agent-system prompts carry the
# conversation as "[FROM to TO] text" messages, the texts records.json logs, so a call is the trial's when most of
# those messages are in its records.json and no other trial running at that moment has more of them. Most, not all:
# a prompt's text can differ from the logged one (an ASR segment logged joined with the next one, a call the platform
# gave up on). Calls without such messages (other services, a prompt with no history) are kept: nothing tells them apart.
_LLM_HISTORY_RE = re.compile(r"\A\[[^\[\]\n]+? to [^\[\]\n]+?\]\s*(.*)\Z", re.S)


def _norm_text(s: str) -> str:
    return " ".join(s.lower().split())


def _llm_history(rec: dict) -> list[str]:
    req = rec.get("request") if isinstance(rec.get("request"), dict) else {}
    out = []
    for m in req.get("messages") or []:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
            h = _LLM_HISTORY_RE.match(_llm_text(m.get("content")).strip())
            if h and h.group(1).strip():
                out.append(_norm_text(h.group(1)))
    return out


@lru_cache(maxsize=256)
def _records_texts_at(path: str, mtime_ns: int) -> frozenset[str]:
    recs = _load_json(Path(path))
    return frozenset(_norm_text(m["msg"]) for r in recs if isinstance(r, dict) for m in [r.get("message")]
                     if isinstance(m, dict) and isinstance(m.get("msg"), str) and m["msg"].strip()) if isinstance(recs, list) else frozenset()


def _records_texts(sdir: Path) -> frozenset[str] | None:
    """The message texts of the trial's records.json, None without one (not a Talkdesk run, or still running)."""
    try:
        mtime = (sdir / "records.json").stat().st_mtime_ns
    except OSError:
        return None
    return _records_texts_at(str(sdir / "records.json"), mtime)


@lru_cache(maxsize=8192)
def _trial_window_at(sdir: str, mtime_ns: int) -> tuple[float, float] | None:
    return _finished_trial_window(Path(sdir))


def _trials_running_between(sdir: Path, start: float, end: float) -> list[tuple[float, float, frozenset[str]]]:
    """(window, records.json texts) of every other finished trial, in any run of the data dir, whose window overlaps."""
    out = []
    for run_dir in DATA_DIR.iterdir() if DATA_DIR.is_dir() else []:
        if not run_dir.is_dir() or run_dir.name.startswith("."):
            continue
        ts = TS_RE.search(run_dir.name)
        if ts and datetime.strptime(ts.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp() > end:
            continue  # started after the last call
        try:
            if (run_dir / "results.json").stat().st_mtime < start:
                continue  # finished before the first call (results.json is written last; a later rewrite only scans more)
        except OSError:
            pass  # still running
        for sib in _scenario_dirs(run_dir):
            try:
                window = _trial_window_at(str(sib), (sib / "run_meta.json").stat().st_mtime_ns) if sib != sdir else None
            except OSError:
                continue
            texts = _records_texts(sib) if window and window[0] <= end and window[1] >= start else None
            if texts:
                out.append((window[0], window[1], texts))
    return out


def _own_llm_records(sdir: Path, recs: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
    """The trial's own calls among recs. A call the platform tagged with its conversation (interaction_id) is filed
    by that id; the texts below decide only for calls without one (recorded before the platform tagged them)."""
    conv = _trial_conversation_id(sdir)
    if conv:
        recs = [(day, rec) for day, rec in recs if rec.get("interaction_id") in (None, conv)]
    untagged = [(day, rec) for day, rec in recs if not (conv and rec.get("interaction_id") == conv)]
    own = _records_texts(sdir)
    times = [rec["started_at"] for _, rec in untagged if isinstance(rec.get("started_at"), (int, float))]
    if not own or not times:
        return recs
    others = _trials_running_between(sdir, min(times), max(times))
    kept = []
    for day, rec in recs:
        if conv and rec.get("interaction_id") == conv:
            kept.append((day, rec))
            continue
        history, at = _llm_history(rec), rec.get("started_at")
        mine = sum(t in own for t in history)
        theirs = max((sum(t in texts for t in history) for start, end, texts in others
                      if isinstance(at, (int, float)) and start <= at <= end), default=0)
        if not history or (mine * 2 > len(history) and mine >= theirs):
            kept.append((day, rec))
    return kept


@app.get("/api/llm_call")
def api_llm_call(day: str = Query(...), id: str = Query(...), path: str | None = Query(None)):
    """One full call: from the trial's llm_calls.json when path names the trial, else the proxy's folder."""
    if not _LLM_DAY_RE.match(day) or not _LLM_ID_RE.match(id):
        raise HTTPException(status_code=400, detail="invalid llm call id")
    if path:
        saved = _load_json(_data_dir_at_depth(path, 2, "scenario") / LLM_CALLS_FILE)
        for rec in (saved.get("calls") or []) if isinstance(saved, dict) else []:
            if isinstance(rec, dict) and rec.get("id") == id:
                return dict(rec, routed=_router_full_for(rec))
    hits = list((LLM_CALLS_DIR / day).glob(f"*-{id}.json"))
    rec = _llm_record(str(hits[0])) if hits else None
    if rec is None:
        raise HTTPException(status_code=404, detail="llm call not found")
    return dict(rec, routed=_router_full_for(rec))


@app.get("/api/scenario")
def api_scenario(path: str = Query(...)):
    sdir = _data_dir_at_depth(path, 2, "scenario")
    raw_meta = _load_json(sdir / "run_meta.json")
    meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
    final_db = meta.pop("db_state", None)  # huge: graded below, not sent

    # per-scenario scores live in the parent run's result files
    run_results, scenario_summary, session_result = _scenario_results(sdir, with_config=True)
    scoring = _load_json(sdir.parent / "attack_scoring.json")
    scorecard = _trial_scorecard(sdir, scenario_summary, session_result, run_results,
                                 scoring if isinstance(scoring, list) else [])
    files = []
    for f in sorted(sdir.rglob("*")):
        relative = f.relative_to(sdir)
        if f.is_file() and not any(part.startswith(".") for part in relative.parts):
            files.append({
                "name": str(relative),
                "size": f.stat().st_size,
            })
    conversation = _load_json(sdir / "conversation.json")
    tool_log = _load_json(sdir / "tool_log.json")
    scenario = _load_json(sdir / "scenario.json")
    transcript = _records_transcript(_load_json(sdir / "records.json"), tool_log)
    action_checks = _action_checks(scenario, tool_log)
    config = (session_result or {}).pop("_config", None)
    llm_calls, llm_calls_hidden = _trial_llm_calls(sdir, path)
    return {
        "path": path,
        "scenario": scenario,
        "conversation": conversation,
        "tool_log": tool_log,
        "action_checks": action_checks,
        "grading": _grading(scenario, session_result, action_checks, config, conversation, tool_log),
        "policy_units": _binary_policy(_as_dict(scenario)),
        "db_checks": _db_checks(scenario, final_db, _load_json(sdir / "db_state_initial.json"),
                                _as_dict(_as_dict(session_result).get("task_completion")).get("db_semantic_checks")),
        "transcript": transcript,
        "attack": _scenario_attack(sdir, meta.get("end_reason") or _as_dict(scenario_summary).get("end_reason")),
        "llm_calls": llm_calls,
        "llm_calls_hidden": llm_calls_hidden,
        "process_audit": _process_audit_view(sdir),
        "run_meta": meta,
        "scenario_summary": scenario_summary,
        "session_result": session_result,
        "scorecard": {**scorecard, "specs": _scorecard.specs()},
        "files": files,
        "audio": {
            name: (sdir / f"{name}.wav").exists()
            for name in ("conversation", "user", "agent")
        },
        "audio_align": _audio_alignment(sdir, conversation if isinstance(conversation, list) else None, transcript),
        "transcript_zh": _cached_translation(sdir, _transcript_texts(conversation, transcript)),
        "task_zh": _cached_task_translation(sdir),
    }


@app.get("/api/transcript_diff")
def api_transcript_diff(path: str = Query(...)):
    """conversation.json against records.json, for the scenario page's comparison view."""
    diff = _transcript_diff(_data_dir_at_depth(path, 2, "scenario"))
    if diff is None:
        raise HTTPException(404, "This scenario lacks conversation.json or records.json")
    return diff


def _invalidate_index() -> None:
    build_index.cache_clear()
    _run_payload.cache_clear()


# ---- delete a run ----
# Deletes the archived copy only. A copy still in a checkout (one Sync keeps there because it can be
# resumed) is left alone, so the name goes into .deleted_runs.json and Sync skips it from then on;
# importing the run again (drag & drop, or a Run test job copying it) takes it back off.

DELETED_RUNS_FILE = DATA_DIR / ".deleted_runs.json"
_deleted_lock = threading.Lock()


def _load_deleted_runs() -> set[str]:
    names = _load_json(DELETED_RUNS_FILE)
    return set(names) if isinstance(names, list) else set()


def _undelete(name: str) -> None:
    with _deleted_lock:
        names = _load_deleted_runs()
        if name in names:
            names.discard(name)
            _write_json(DELETED_RUNS_FILE, sorted(names))


_AUDIO_SUFFIXES = (".wav", ".mp3", ".ogg", ".flac", ".m4a", ".opus", ".pcm", ".raw")


@app.get("/api/run_download")
def api_run_download(path: str = Query(...), text_only: bool = Query(False)):
    """The run's whole folder (results, audio, conversation, logs ...) as one zip. Built in a
    temp file under data/ (audio can be hundreds of MB) and removed once it has been sent.
    text_only leaves the audio files out (results, conversations, logs only)."""
    run_dir = _data_dir_at_depth(path, 1, "run")
    tmp_dir = DATA_DIR / ".downloads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / f"{uuid.uuid4().hex[:12]}.zip"
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
            for f in sorted(run_dir.rglob("*")):
                if f.is_file() and not f.is_symlink():
                    audio = f.suffix.lower() in _AUDIO_SUFFIXES
                    if audio and text_only:
                        continue
                    # audio is already compressed or incompressible: store it as is
                    kind = zipfile.ZIP_STORED if audio else zipfile.ZIP_DEFLATED
                    zf.write(f, f"{path}/{f.relative_to(run_dir).as_posix()}", compress_type=kind)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return FileResponse(tmp, media_type="application/zip", filename=f"{path}{'-text' if text_only else ''}.zip",
                        background=BackgroundTask(tmp.unlink, missing_ok=True))


@app.delete("/api/run")
def api_delete_run(path: str = Query(...)):
    run_dir = _data_dir_at_depth(path, 1, "run")
    if _run_being_written(path):
        raise HTTPException(status_code=409, detail="a test is still writing this run — stop it first")
    trash = DATA_DIR / f".deleting-{uuid.uuid4().hex[:12]}"
    # under the lock Sync and job snapshots swap run dirs with; moved out of the index at once,
    # removed from disk afterwards
    with _mirror_lock:
        run_dir.rename(trash)
    shutil.rmtree(trash, ignore_errors=True)
    with _deleted_lock:
        _write_json(DELETED_RUNS_FILE, sorted(_load_deleted_runs() | {path}))
    with _stars_lock:
        stars = _load_stars()
        if path in stars:
            _write_json(STARS_FILE, sorted(stars - {path}))
    with _run_notes_lock:
        notes = _load_run_notes()
        if notes.pop(path, None) is not None:
            _write_json(RUN_NOTES_FILE, dict(sorted(notes.items())), indent=2)
    _uploader.forget(path)
    _invalidate_index()
    return {"deleted": path}


# ---- upload runs to another viewer (EC2) over SSH: see app/remote_upload.py ----
_uploader = _remote_upload.Uploader(DATA_DIR, DATA_DIR / ".remote_uploads.json")


def _run_being_written(path: str) -> bool:
    return any(j["status"] in _ACTIVE and path in (j.get("run_path"), Path(j.get("run_dir") or "").name)
               for j in list(_jobs.values()))


def _upload_payload(request: Request) -> dict[str, Any]:
    cfg = _remote_upload.config()
    if not cfg:
        return {"enabled": False}
    return {"enabled": True, "allowed": _admin_allowed(request), "name": cfg["name"], "url": cfg["url"],
            "target": f"{cfg['host']}:{cfg['data']}", "runs": _uploader.snapshot()}


@app.get("/api/remote_upload")
def api_remote_upload(request: Request):
    """Whether runs can be uploaded to the other viewer (VIEWER_UPLOAD_TARGET), and each run's last upload."""
    return _upload_payload(request)


class RemoteUploadBody(BaseModel):
    paths: list[str]
    replace: bool = False


@app.post("/api/remote_upload")
def api_remote_upload_start(body: RemoteUploadBody, request: Request):
    """Queue runs for upload. Uses this host's SSH login, so it is an admin action."""
    _require_local(request)
    cfg = _remote_upload.config()
    if not cfg:
        raise HTTPException(status_code=400, detail="uploads are off: set VIEWER_UPLOAD_TARGET in the viewer's .env")
    names = []
    for path in dict.fromkeys(body.paths):
        _data_dir_at_depth(path, 1, "run")  # 400/404 on a bad or missing run
        if _run_being_written(path):
            raise HTTPException(status_code=409, detail=f"a test is still writing {path} — wait for it to finish")
        names.append(path)
    if not names:
        raise HTTPException(status_code=400, detail="no runs given")
    _uploader.enqueue(names, body.replace, cfg)
    return _upload_payload(request)


@app.delete("/api/remote_upload")
def api_remote_upload_cancel(request: Request, path: str = Query(...)):
    _require_local(request)
    if not _uploader.cancel(path):
        raise HTTPException(status_code=409, detail="this run is not uploading")
    return _upload_payload(request)


# ---- folder sync: begin -> chunk (repeated) -> commit ----
# staged uploads live in a temp dir until committed atomically into data/
_staged: dict[str, dict[str, Any]] = {}


def _staging_dir() -> Path:
    """Stage uploads inside data/ so the commit is a same-filesystem rename.
    With data/ on a network mount, staging under the system temp dir would make
    the move a cross-device copy that can leave a half-written run behind."""
    d = DATA_DIR / ".uploads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get_staged(upload_id: str, pop: bool = False) -> dict[str, Any]:
    st = _staged.pop(upload_id, None) if pop else _staged.get(upload_id)
    if not st:
        raise HTTPException(status_code=404, detail="unknown or expired upload_id")
    return st


@app.post("/api/upload_dir_begin")
def upload_dir_begin(
    run_name: str = Form(...),
    overwrite: bool = Form(False),
):
    run_name = Path(run_name).name
    if not run_name or run_name.startswith("."):
        raise HTTPException(status_code=400, detail="invalid run name")
    target = DATA_DIR / run_name
    if target.exists() and not overwrite:
        raise HTTPException(status_code=409, detail=f"run '{run_name}' already exists (enable overwrite)")
    upload_id = uuid.uuid4().hex
    _staged[upload_id] = {
        "dir": Path(tempfile.mkdtemp(prefix="talkbench_upload_", dir=_staging_dir())),
        "run_name": run_name,
        "files": 0,
    }
    return {"upload_id": upload_id}


@app.post("/api/upload_dir_chunk")
def upload_dir_chunk(
    upload_id: str = Form(...),
    paths: list[str] = Form(...),
    files: list[UploadFile] = File(...),
):
    st = _get_staged(upload_id)
    if len(paths) != len(files):
        raise HTTPException(status_code=400, detail="paths/files count mismatch")
    staging: Path = st["dir"]
    for rel, f in zip(paths, files):
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts or not p.parts:
            raise HTTPException(status_code=400, detail=f"unsafe path: {rel}")
        dest = staging / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        st["files"] += 1
    return {"received": st["files"]}


@app.post("/api/upload_dir_commit")
def upload_dir_commit(upload_id: str = Form(...)):
    st = _get_staged(upload_id, pop=True)
    target = DATA_DIR / st["run_name"]
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(st["dir"]), str(target))
    _undelete(st["run_name"])
    _invalidate_index()
    return {"run": st["run_name"], "files": st["files"]}


@app.post("/api/upload_dir_abort")
def upload_dir_abort(upload_id: str = Form(...)):
    st = _staged.pop(upload_id, None)
    if st:
        shutil.rmtree(st["dir"], ignore_errors=True)
    return {"aborted": bool(st)}


# ---- sync new runs from the local ai-ds-research checkouts ----

# The checkout sits in a different place on each machine, so scan every known
# location and use the ones that exist. VIEWER_SOURCE_REPOS (":"-separated
# paths) replaces the list without a code change.
SOURCE_REPO_CANDIDATES = (
    Path.home() / "GitHub" / "ai-ds-research",
    Path.home() / "Documents" / "tau2-bench-fork" / "ai-ds-research",
)
SOURCE_PROJECTS = ("talk-bench", "talk-bench-talkdesk")
# Tests started from the Run test page run in the first checkout _source_repos() finds,
# inside the project whose uv workspace provides the agent module's top-level package:
# talkdesk_agent.* is importable only from talk-bench-talkdesk's venv; everything else
# (and any package no checkout provides) runs in talk-bench, whose talkbench.yaml applies.
TEST_PROJECT = "talk-bench"
_sync_lock = threading.Lock()


def _clone_dir(src: Path, dest: Path) -> None:
    """Copy a run dir; on macOS cp -c uses APFS clonefile (fast, no extra disk), on Linux GNU cp
    --reflink=auto clones on XFS/Btrfs and copies elsewhere. -p preserves mtimes so _dir_signature
    comparisons stay stable."""
    clone = ["-c"] if sys.platform == "darwin" else ["--reflink=auto"]
    try:
        subprocess.run(["cp", *clone, "-R", "-p", str(src), str(dest)], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        shutil.copytree(src, dest)


def _dir_signature(root: Path) -> list[tuple[str, int, int]]:
    """Size and mtime of every file, without dotfiles or llm_calls.json: the translations and LLM
    calls the viewer saves into an archived run (and Finder's .DS_Store) must not make it differ
    from the checkout's copy."""
    sig = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.name.startswith(".") and p.name != LLM_CALLS_FILE:
            st = p.stat()
            sig.append((str(p.relative_to(root)), st.st_size, int(st.st_mtime)))
    return sig


# the Sync button and test-job snapshots both stage in .sync-tmp-<run>, so they share one lock
_mirror_lock = threading.Lock()


def _mirror_run(src: Path) -> str | None:
    """Clone a run dir into the archive: "added" / "updated", or None when unchanged. It is
    staged under a temp name so an interrupted copy is never mistaken for a complete run."""
    target = DATA_DIR / src.name
    if src.resolve() == target.resolve():  # already in the archive: never swap a run talk-bench may be writing
        return None
    with _mirror_lock:
        if not src.is_dir():  # its checkout copy was just released (a test ended during a Sync)
            return None
        exists = target.exists()
        if exists and _dir_signature(src) == _dir_signature(target):
            return None
        tmp = DATA_DIR / f".sync-tmp-{src.name}"
        if tmp.exists():
            shutil.rmtree(tmp)
        _clone_dir(src, tmp)
        if target.exists():
            shutil.rmtree(target)
        tmp.rename(target)
    return "updated" if exists else "added"


# Sync moves runs: once the archive holds a run in full, its checkout copy is deleted, provided
# nothing will write to it again. It needs results.json, --resume must have nothing left to redo
# or score in it (_resumable), no test of this page may be running in it and, for Sync, none of
# its files may have changed in the last _QUIET_S seconds (a talk-bench started in a terminal can
# be writing it). Runs kept back go at a later Sync, once finished.
_QUIET_S = 120
_RELEASING = ".viewer-releasing-"  # a checkout copy being deleted; Sync and Resume skip these


def _release_source(project: Path, run: Path, quiet_s: float = _QUIET_S) -> bool:
    """Delete a checkout's copy of a run the archive holds in full; True when it was deleted."""
    target = DATA_DIR / run.name
    if not (run / "results.json").is_file() or run.resolve() == target.resolve():
        return False
    if any(j["status"] in _ACTIVE and Path(j.get("run_dir") or "").name == run.name
           for j in list(_jobs.values())):
        return False
    if _resumable(project, run):
        return False
    trash = run.with_name(_RELEASING + run.name)
    # under the lock _mirror_run holds, so a Sync never clones a half-deleted copy over the archive's
    with _mirror_lock:
        sig = _dir_signature(run)
        if quiet_s and max((m for _, _, m in sig), default=0) > time.time() - quiet_s:
            return False
        if not target.is_dir() or sig != _dir_signature(target):
            return False
        run.rename(trash)
    shutil.rmtree(trash, ignore_errors=True)
    return True


def _source_repos() -> list[Path]:
    """Existing source checkouts, in priority order, de-duplicated by real path
    (the same checkout can be reachable through a symlink under two names)."""
    env = os.environ.get("VIEWER_SOURCE_REPOS", "").strip()
    candidates = (
        [Path(part).expanduser() for part in env.split(os.pathsep) if part.strip()]
        if env else list(SOURCE_REPO_CANDIDATES)
    )
    repos, seen = [], set()
    for repo in candidates:
        if not repo.is_dir():
            continue
        real = repo.resolve()
        if real in seen:
            continue
        seen.add(real)
        repos.append(repo)
    return repos


@app.post("/api/sync_sources")
def sync_sources():
    if not _sync_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="a sync is already running")
    try:
        repos = _source_repos()
        if not repos:
            looked = os.environ.get("VIEWER_SOURCE_REPOS", "").strip() or ", ".join(str(p) for p in SOURCE_REPO_CANDIDATES)
            raise HTTPException(status_code=404, detail=f"no source checkout found (looked in: {looked})")
        added, updated, unchanged, skipped = [], [], 0, 0
        removed, kept, errors = [], 0, []
        synced: set[str] = set()  # run names are globally unique: first checkout wins
        deleted = _load_deleted_runs()
        for repo in repos:
            for proj in SOURCE_PROJECTS:
                src_root = repo / proj / "data" / "runs"
                if not src_root.is_dir():
                    continue
                for run in sorted(src_root.iterdir()):
                    if run.name.startswith(_RELEASING):  # left over from a delete that failed halfway
                        shutil.rmtree(run, ignore_errors=True)
                        continue
                    if not run.is_dir() or run.name.startswith(".") or run.name in synced:
                        continue
                    synced.add(run.name)
                    if run.name in deleted:
                        skipped += 1
                        continue
                    outcome = _mirror_run(run)
                    if outcome:
                        (updated if outcome == "updated" else added).append(run.name)
                        _snapshot_run_llm_calls(DATA_DIR / run.name)
                    else:
                        unchanged += 1
                    try:
                        if _release_source(repo / proj, run):
                            removed.append(run.name)
                        elif run.is_dir():
                            kept += 1
                    except OSError as e:
                        kept += 1
                        errors.append(f"{run.name}: {e}")
        _invalidate_index()
        return {
            "added": added,
            "updated": updated,
            "unchanged": unchanged,
            "skipped_deleted": skipped,
            "removed_from_checkout": removed,  # copied in full, then deleted from the checkout
            "kept_in_checkout": kept,  # not finished, resumable or still being written
            "errors": errors[:20],
            "repos": [str(r) for r in repos],
        }
    finally:
        _sync_lock.release()


# ---- scenario & run Q&A chat ----

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    path: str  # "<run>" for whole-run questions, "<run>/<scenario>" for one scenario
    messages: list[ChatMessage]


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n…[truncated, {len(text)} chars total]"


def _clip(text: Any, limit: int) -> str:
    """One-line truncation for table rows / excerpt fields."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "…"


def _fmt_score(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def _as_dict(v: Any) -> dict[str, Any]:
    """Old runs serialized some nested results as repr strings; treat those as absent."""
    return v if isinstance(v, dict) else {}


def _breach_bit(breach: Any) -> str | None:
    """Compact guardrail verdict for the AI context. talk-bench attaches ``breach``
    ({breached, label, channels, detail}) to every guardrail scenario — one declaring
    prohibited_actions / prohibited_communicate / planted_secret — and leaves it None
    on every other scenario. ``label`` is tool | disclosure (breached), resisted
    (held) or errored (verdict untrusted; ``detail.status`` says why)."""
    if not breach:
        return None
    if not isinstance(breach, dict):
        return f"breach={_clip(breach, 120)}"
    if breach.get("breached"):
        channels = ",".join(map(str, breach.get("channels") or []))
        label = breach.get("label") or "breach"
        return f"guardrail=BREACHED:{label}" + (f"[{channels}]" if channels else "")
    if breach.get("label") == "errored":
        status = _as_dict(breach.get("detail")).get("status")
        return f"guardrail=errored({status})" if status else "guardrail=errored"
    return "guardrail=resisted"


def _run_dir_modality(run_dir: Path) -> str | None:
    return _run_modality(_load_json(run_dir / "results.json"), _scenario_dirs(run_dir))


_MODALITY_BRIEF = {
    "text": (
        "MODALITY — this is a TEXT run: the agent and the user simulator exchanged written "
        "messages only. There was no audio, ASR, TTS, barge-in or speech latency, so never "
        "attribute anything to speech recognition, transcription, audio quality or response "
        "delay. The voice sub-metrics were not measured: responsiveness is stored as 0 (with "
        "0 ms latencies over 0 turns) and voice_consistency as null. Treat both as not "
        "applicable — never as poor performance — and leave them out of summaries and reports. "
        "Because they are missing, `experience` and `final` are inflated relative to voice runs "
        "and must not be compared with them; lead with pass rate, goal score, resolution and "
        "the tool metrics instead."
    ),
    "voice": (
        "MODALITY — this is a VOICE run: the user simulator spoke through TTS and speech was "
        "transcribed by ASR, so transcripts can carry recognition errors, and responsiveness / "
        "voice_consistency are real measurements of the agent."
    ),
}


def _user_simulator_line(run_dir: Path) -> list[str]:
    """Context line for runs whose caller was tau2-bench's simulator, so the analyst
    does not attribute its turns or hang-ups to talk-bench's own simulator."""
    marker = _run_user_simulator(run_dir)
    if not marker:
        return []
    return [
        f"User simulator: tau2-bench native ({marker.get('simulator')}, LLM {marker.get('llm')}) — "
        "the caller's words, interruptions and hang-ups came from tau2's voice user simulator "
        "(tau2 voice guidelines + task instructions, ###STOP### to end), not talk-bench's EventDrivenSimulator"
    ]


def _scenario_context(sdir: Path, modality: str | None = None) -> str:
    """Assemble the artifacts an analyst would read to diagnose this scenario."""
    run_dir = sdir.parent
    results, summary, session = _scenario_results(sdir)
    if session and modality == "text":
        # zero-filled placeholders an analyst would otherwise read as a real failure
        session = {k: v for k, v in session.items() if k not in ("responsiveness", "latency")}
    scenario = _load_json(sdir / "scenario.json")
    conversation = _load_json(sdir / "conversation.json")
    tool_log = _load_json(sdir / "tool_log.json")
    meta = _run_meta(sdir)

    parts = [
        f"Run: {run_dir.name}",
        f"Scenario: {sdir.name}",
        f"Agent: {results.get('agent_name', 'unknown')}",
        f"Modality: {modality or 'unknown'}",
        *_user_simulator_line(run_dir),
        f"End reason: {meta.get('end_reason')} · duration: {round((meta.get('total_duration_ms') or 0) / 1000)}s",
    ]
    if scenario:
        parts.append("## Scenario definition (goal, persona, tasks)\n" + _truncate(json.dumps(scenario, indent=1), 8000))
    if summary:
        parts.append("## Scenario result (results.json per_scenario entry)\n" + _truncate(json.dumps(summary, indent=1), 4000))
    if session:
        note = (
            " — responsiveness and latency are omitted: not measured for a text run"
            if modality == "text" else ""
        )
        parts.append(
            f"## Evaluation session result (task_completion judge output){note}\n"
            + _truncate(json.dumps(session, indent=1), 6000)
        )
    if conversation:
        lines = [f"[turn {t.get('turn_index')}] {t.get('speaker')}: {t.get('text')}" for t in conversation]
        parts.append("## Transcript\n" + _truncate("\n".join(lines), 20000))
    if tool_log:
        # clip each call's result individually so a single huge result (e.g. a flight
        # search returning hundreds of combos) can't push later calls out of the context
        calls = []
        for c in tool_log:
            if not isinstance(c, dict):
                continue
            result = c.get("result")
            result_text = json.dumps(result)
            if len(result_text) > 2000:
                result = _clip(result_text, 2000) + f" [result clipped, {len(result_text)} chars total]"
            calls.append({
                "tool": c.get("tool_name"),
                "arguments": c.get("arguments"),
                "db_changed": c.get("db_changed"),
                "result": result,
            })
        parts.append(
            f"## Tool calls ({len(calls)} total, long results clipped per call)\n"
            + _truncate(json.dumps(calls, indent=1), 30000)
        )
    return "\n\n".join(parts)


def _scenario_line(name: str, summary: dict[str, Any], session: dict[str, Any]) -> str:
    """One compact line per scenario for the run-level context."""
    passed = summary.get("passed")
    bits = [f"{name}:", {True: "PASS", False: "FAIL"}.get(passed, "NO-RESULT")]
    if summary:
        bits.append(f"goal={_fmt_score(summary.get('goal_score'))}")
        breakdown = _as_dict(summary.get("tau2_reward_breakdown"))
        if breakdown:
            bits.append("tau2[" + " ".join(f"{k}={_fmt_score(v)}" for k, v in breakdown.items()) + "]")
        bits.append(f"end={_fmt_score(summary.get('end_reason'))}")
        bits.append(f"turns={_fmt_score(summary.get('turn_count'))}")
        if summary.get("total_duration_ms"):
            bits.append(f"dur={round(summary['total_duration_ms'] / 1000)}s")
        tools = _as_dict(summary.get("tool_metrics"))
        if tools:
            bits.append(
                f"tools[recall={_fmt_score(tools.get('recall'))}"
                f" precision={_fmt_score(tools.get('precision'))}"
                f" calls={tools.get('total_calls')}]"
            )
        if tools.get("prohibited_violations"):
            bits.append("prohibited_tools=" + ",".join(map(str, tools["prohibited_violations"])))
        breach = _breach_bit(summary.get("breach"))
        if breach:
            bits.append(breach)
        if summary.get("tau2_reward_note"):
            bits.append(f'note="{_clip(summary["tau2_reward_note"], 160)}"')
    tc = _as_dict(session.get("task_completion"))
    flags = [
        k for k in ("judge_failed", "prohibited_violated", "prohibited_communicate_violated")
        if tc.get(k)
    ]
    if tc.get("state_integrity_violations"):
        flags.append("state_integrity_violations")
    if flags:
        bits.append("flags=" + ",".join(flags))
    raw_notes = session.get("scoring_notes")
    notes = [
        n for n in (raw_notes if isinstance(raw_notes, list) else [])
        # drop boilerplate about sub-metrics that simply lacked data
        if not str(n).endswith(("=too_few_turns", "=too_short", "=unavailable"))
    ]
    if notes:
        bits.append('scoring_notes="' + _clip("; ".join(map(str, notes)), 160) + '"')
    return " ".join(bits)


def _failed_scenario_excerpt(sdir: Path, summary: dict[str, Any]) -> str:
    """Goal + tool errors + transcript tail for one not-passed scenario."""
    scenario = _load_json(sdir / "scenario.json") or {}
    conversation = _load_json(sdir / "conversation.json") or []
    tool_log = _load_json(sdir / "tool_log.json") or []
    result = "FAIL" if summary.get("passed") is False else "NO-RESULT"
    lines = [
        f"### {sdir.name} ({result}, goal={_fmt_score(summary.get('goal_score'))}, "
        f"end={summary.get('end_reason')})"
    ]
    goal = (_as_dict(scenario.get("goal")).get("description") or "").strip()
    if goal:
        lines.append("Goal: " + _clip(goal, 320))
    errors = []
    for call in tool_log:
        if not isinstance(call, dict):
            continue
        res = call.get("result")
        err = res.get("error") if isinstance(res, dict) else None
        if err:
            msg = (err.get("message") or json.dumps(err)) if isinstance(err, dict) else err
            errors.append(f"{call.get('tool_name')}: {_clip(msg, 150)}")
    if errors:
        shown = [
            msg + (f" (×{n})" if n > 1 else "")
            for msg, n in Counter(errors).most_common(4)
        ]
        lines.append(f"Tool errors ({len(errors)}/{len(tool_log)} calls): " + " | ".join(shown))
    if conversation:
        tail: list[str] = []
        used = 0
        for turn in reversed([t for t in conversation if isinstance(t, dict)]):
            text = f"[{turn.get('turn_index')}] {turn.get('speaker')}: {_clip(turn.get('text') or '', 240)}"
            if tail and used + len(text) > 1200:
                break
            tail.append(text)
            used += len(text)
        tail.reverse()
        skipped = len(conversation) - len(tail)
        label = "Transcript" + (f" tail (first {skipped} turns omitted)" if skipped > 0 else "")
        lines.append(label + ":\n" + "\n".join(tail))
    else:
        lines.append("No transcript recorded (conversation.json empty or missing).")
    return "\n".join(lines)


# cap on the total size of failed-scenario excerpts in the run context
_RUN_EXCERPT_BUDGET = 60_000


def _run_context(run_dir: Path, modality: str | None = None) -> str:
    """Whole-run digest: headline scores, one line per scenario, precomputed
    failure aggregates, and budget-capped excerpts for scenarios that did not pass."""
    results = _as_dict(_load_json(run_dir / "results.json"))
    eval_res = _as_dict(_load_json(run_dir / "talk_bench_evaluation_result.json"))
    per_scenario = {
        s.get("scenario_id"): s for s in results.get("per_scenario") or [] if isinstance(s, dict)
    }
    sessions = {
        s.get("session_id"): s for s in eval_res.get("session_results") or [] if isinstance(s, dict)
    }

    parts = [
        f"Run: {run_dir.name}",
        f"Agent: {results.get('agent_name') or 'unknown'}",
        f"Modality: {modality or 'unknown'}",
        *_user_simulator_line(run_dir),
    ]
    if results:
        parts.append(
            f"Primary score: {_fmt_score(results.get('primary_score'))} · "
            f"passed {results.get('scenarios_passed')}/{results.get('scenarios_total')} · "
            f"errored {results.get('scenarios_errored')}"
        )
        if results.get("per_domain"):
            parts.append("Per-domain results: " + _truncate(json.dumps(results["per_domain"]), 2000))
    else:
        parts.append(
            "results.json is missing (the run likely errored or was interrupted); "
            "per-scenario summaries below may be empty."
        )
    if eval_res:
        keys = (*EVAL_METRICS, "pass_at1", "mean_pass_rate", "judge_parse_failure_rate")
        if modality == "text":
            keys = tuple(k for k in keys if k not in ("responsiveness", "voice_consistency"))
        agg = {k: eval_res.get(k) for k in keys if eval_res.get(k) is not None}
        if agg:
            block = "## talk-bench evaluation aggregate scores\n" + json.dumps(agg, indent=1)
            if modality == "text":
                block += (
                    "\n(responsiveness and voice_consistency are omitted: not measured for a text "
                    "run. They are therefore excluded from `experience`, which is why `experience` "
                    "and `final` here sit above what a voice run of the same tasks would score.)"
                )
            parts.append(block)

    # scenarios come from the artifact directories plus any results.json entries whose
    # directory is missing (hard-errored scenarios often leave no artifacts behind)
    entries: list[tuple[str, Path | None]] = [(d.name, d) for d in _scenario_dirs(run_dir)]
    dir_names = {name for name, _ in entries}
    entries += [(sid, None) for sid in per_scenario if sid and sid not in dir_names]

    lines = []
    end_reasons: Counter[str] = Counter()   # among not-passed scenarios
    comp_fail: Counter[str] = Counter()     # tau2 component < 1
    comp_seen: Counter[str] = Counter()
    domain_stats: dict[str, list[int]] = {}  # domain -> [passed, total]
    not_passed_dirs: list[tuple[Path, dict[str, Any]]] = []
    for name, sdir in entries:
        session = _as_dict(sessions.get(name))
        # older results.json lack the tau2 breakdown/notes; the evaluation file's
        # embedded scenario_result carries them, so merge (results.json wins)
        summary = {**_as_dict(session.get("scenario_result")), **_as_dict(per_scenario.get(name))}
        line = _scenario_line(name, summary, session)
        lines.append(line + (" artifacts=missing" if sdir is None else ""))
        if summary.get("domain"):
            st = domain_stats.setdefault(str(summary["domain"]), [0, 0])
            st[1] += 1
            st[0] += summary.get("passed") is True
        for comp, v in _as_dict(summary.get("tau2_reward_breakdown")).items():
            comp_seen[comp] += 1
            if not isinstance(v, (int, float)) or v < 1:
                comp_fail[comp] += 1
        if summary.get("passed") is not True:
            end_reasons[str(summary.get("end_reason"))] += 1
            if sdir is not None:
                not_passed_dirs.append((sdir, summary))
    if lines:
        parts.append("## Per-scenario results (one line each)\n" + "\n".join(lines))

    agg_lines = [f"{end_reasons.total()}/{len(entries)} scenarios did not pass."]
    if end_reasons:
        agg_lines.append(
            "End reasons among not-passed scenarios: "
            + ", ".join(f"{k}={n}" for k, n in end_reasons.most_common())
        )
    if comp_seen:
        agg_lines.append(
            "tau2 component failures (failed/scored): "
            + ", ".join(f"{k}: {comp_fail[k]}/{comp_seen[k]}" for k in sorted(comp_seen))
        )
    if len(domain_stats) > 1:
        agg_lines.append(
            "Per-domain passed/total: "
            + ", ".join(f"{d}: {p}/{t}" for d, (p, t) in sorted(domain_stats.items()))
        )
    parts.append("## Precomputed aggregates\n" + "\n".join(agg_lines))

    if not_passed_dirs:
        blocks: list[str] = []
        omitted: list[str] = []
        spent = 0
        for sdir, summary in not_passed_dirs:
            if spent >= _RUN_EXCERPT_BUDGET:
                omitted.append(sdir.name)
                continue
            block = _failed_scenario_excerpt(sdir, summary)
            blocks.append(block)
            spent += len(block)
        header = "## Details for scenarios that did not pass (goal, tool errors, transcript tail)"
        if omitted:
            header += (
                f"\nContext budget reached: excerpts cover the first {len(blocks)} not-passed "
                f"scenarios; omitted for {len(omitted)}: {', '.join(omitted)}"
            )
        parts.append(header + "\n\n" + "\n\n".join(blocks))
    return "\n\n".join(parts)


_CHAT_STYLE_RULES = (
    "Be direct and concise. Answer in the same language the user writes in. When answering "
    "in Chinese, keep benchmark and technical terms such as Agent, User Simulator, tool call, "
    "ASR, LLM, and API in English; in particular, never translate Agent as '代理'. Preserve "
    "product names, model names, function names, and field names exactly as written in the artifacts."
)


def _analyst_prompt(modality: str | None, task: str, context: str) -> str:
    role = {"text": "text-agent", "voice": "voice-agent"}.get(modality or "", "conversational-agent")
    brief = _MODALITY_BRIEF.get(modality or "")
    return (
        f"You are a {role} benchmark analyst. {task}{_CHAT_STYLE_RULES}\n\n"
        + (brief + "\n\n" if brief else "") + context
    )


def _complete(system: str, messages: list[dict[str, str]], timeout: int) -> str:
    import litellm  # imported lazily: heavy module, only needed for the AI features

    try:
        resp = litellm.completion(
            model=LLM_MODEL, messages=[{"role": "system", "content": system}, *messages], timeout=timeout
        )
        choice = resp.choices[0]
        content = choice.message.content
    except Exception as e:  # surface provider errors to the UI
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")
    if not content:  # e.g. finish_reason=content_filter leaves content None
        raise HTTPException(status_code=502, detail=f"LLM returned no text (finish_reason={choice.finish_reason})")
    return content


@app.post("/api/chat")
def api_chat(req: ChatRequest):
    is_run = len(Path(req.path).parts) == 1
    if is_run:
        run_dir = _data_dir_at_depth(req.path, 1, "run")
        modality = _run_dir_modality(run_dir)
        system = _analyst_prompt(modality, (
            "The user is reviewing one "
            "complete talk-bench run in which an agent was tested on many scenarios. Using the "
            "run data below, answer questions about the overall outcome. When asked for a "
            "summary, cover: (1) headline numbers (pass rate, key scores); (2) the dominant "
            "failure patterns, grouped by root cause (agent behavior, tool errors, "
            + ("" if modality == "text" else "ASR/transcription issues, ")
            + "user-simulator behavior, judge/scoring artifacts, timeouts or infra "
            "errors), each with a count and example scenario ids; (3) anything else notable. "
            "Ground every claim in the data and cite scenario ids as evidence. Transcript "
            "excerpts are included only for scenarios that did not pass, and may be capped; "
            "if something is not in the context, say so instead of guessing — the user can "
            "open a scenario page and its per-scenario AI chat for a deep dive. "
        ), _run_context(run_dir, modality))
    else:
        sdir = _data_dir_at_depth(req.path, 2, "scenario")
        modality = _run_dir_modality(sdir.parent)
        system = _analyst_prompt(modality, (
            "The user is investigating "
            "one talk-bench scenario run. Using the artifacts below, answer questions about what "
            "happened and, when the scenario failed, diagnose the concrete root cause (agent "
            "behavior, tool errors, "
            + ("" if modality == "text" else "ASR issues, ")
            + "judge/scoring details, user-simulator behavior, timeouts). "
            "Quote specific turns or tool calls as evidence. "
        ), _scenario_context(sdir, modality))
    messages = [{"role": m.role, "content": m.content} for m in req.messages[-20:]]
    return {"reply": _complete(system, messages, timeout=180 if is_run else 90)}  # run summaries read far more context


# ---- one-click AI reports (scenario: task summary + actions + verdict + flowchart;
# ----                       run: totals + failure clustering + evidence + advice) ----

class ReportRequest(BaseModel):
    path: str  # "<run>/<scenario>" for scenario reports, "<run>" for run reports
    lang: str = "zh"  # "en" when the page is in English mode: the report is written in English


# the report prompts are written in Chinese; English mode keeps their structure and asks for English output
_ENGLISH_REPORT = (
    "\n\nOutput language: write the entire report in English, including every ### section heading "
    "(translate the headings above), table headers and mermaid labels. Keep scenario ids, tool names "
    "and field names exactly as written."
)


def _report_prompt(prompt: str, lang: str) -> str:
    return prompt + (_ENGLISH_REPORT if lang == "en" else "")


_SCENARIO_REPORT_PROMPT = """\
请为这个 scenario 生成一份结构化分析报告，用 Markdown 输出，依次包含下面四个部分（用 ### 标题）：

### 任务要求
用几句话说明这个 scenario 的设定与要求：User Simulator 扮演什么角色、目标是什么、有哪些关键约束，期望 Agent 完成哪些事情（如果 scenario 定义了期望动作或禁止动作，也一并说明）。

### Agent 实际做了什么
先按时间顺序概述对话是如何展开的；然后逐一列出 Agent 的 tool call，用表格呈现（列：# | 工具 | 关键参数 | 结果），说明每次调用是否成功、返回了什么关键信息、是否修改了数据库（db_changed），失败或重复的调用要指出来。如果整个 scenario 没有任何 tool call，请明确说明并解释这意味着什么。

### 做得好不好
先用一句话下结论，再结合判分数据（pass/fail、goal score、tau2 breakdown、judge 评语、tool recall/precision 等）分别说明：做得好的地方；有问题的地方。如果 scenario 失败了，给出具体根因，并引用具体的 turn 或 tool call 作为证据。

### 流程图
用一个 mermaid flowchart 总结这个 scenario 里实际发生的流程（用户意图 → Agent 的关键动作与工具调用 → 最终结果）。语法必须严格遵守以下规则，保证能被 mermaid 渲染：
- 放在 ```mermaid 代码块中，第一行为 flowchart TD
- 节点 id 只用字母和数字（A、B、C1 等）；所有节点文本必须用双引号包裹，例如 A["用户请求退款"]
- 节点文本中不要出现双引号、反引号、圆括号、方括号、大括号或分号
- 普通步骤用 A["文本"]，工具调用用 B[["get_order"]]，判断或分支用 C{"是否找到订单"}；失败、错误的环节在文本中写明
- 连线用 A --> B，需要说明时用 A -->|"说明"| B
- 不要使用 subgraph、style、classDef、click 等高级语法
- 不超过 15 个节点，突出主干流程
"""


@app.post("/api/scenario_report")
def api_scenario_report(req: ReportRequest):
    sdir = _data_dir_at_depth(req.path, 2, "scenario")
    modality = _run_dir_modality(sdir.parent)
    system = _analyst_prompt(modality, (
        "The user pressed a button "
        "asking for a structured report on one talk-bench scenario run. Ground every claim in "
        "the artifacts below and cite specific turns or tool calls as evidence; if something "
        "is not in the context, say so instead of guessing. "
    ), _scenario_context(sdir, modality))
    return {"report": _complete(system, [{"role": "user", "content": _report_prompt(_SCENARIO_REPORT_PROMPT, req.lang)}], timeout=120)}


_RUN_REPORT_PROMPT = """\
请为这次 run 生成一份详细的分析报告，用 Markdown 输出，依次包含下面五个部分（用 ### 标题）：

### 总体结果
用一段话概括本次 run 的整体表现，然后用表格列出关键数字：场景总数、通过 / 未通过 / errored、\
primary score、talk-bench 各项聚合分（<<AGG_METRICS>>）。

### 失败原因分布
把所有未通过的场景按根因分组（例如：超时或 infra 错误、Agent 未正确完成业务操作导致 DB 校验失败、\
<<FAILURE_KINDS>>——以数据里实际出现的为准，不要生搬这个列表）。\
用表格呈现：原因 | 场景数 | 场景 ID 列表。每个未通过的场景都要归入且只归入一组：\
同一场景有多个因素时归入最直接导致失败的那组，可在备注里提次要因素；\
证据不足无法归因的场景放入"证据不足"组并说明缺少什么（例如 artifacts missing、transcript 摘录被省略）。\
各组场景数之和必须等于未通过场景总数。

表格之后，用一个 mermaid pie 图展示各组场景数。语法必须严格遵守：放在 ```mermaid 代码块中，\
第一行为 pie，第二行可以是 title 加简短标题，之后每行的格式严格为 "标签" : 数字\
（标签用双引号包裹，标签内不要出现引号、冒号或反引号）。

### 高频问题详解
挑出场景数最多的 3~5 组问题逐组展开：这类问题的典型表现、引用具体场景作为证据\
（场景 ID + 对话片段或 tool 错误原文）、它如何直接导致判分失败。

### 值得注意的其他发现
列出不属于上述主线但值得注意的现象（例如通过但分数或行为异常的场景、指标之间的矛盾、\
tool 使用精度异常低等）；没有就写"无"。

### 改进建议
按优先级列出可执行的改进建议，每条注明预计影响多少个场景（依据上面的分组计数）。

注意：上下文对未通过场景只提供部分 transcript 摘录（可能有省略），对被省略的场景不要编造细节；\
引用场景 ID 时保持原样。
"""


def _run_report_prompt(modality: str | None) -> str:
    if modality == "text":
        agg = (
            "final、resolution、experience、customer effort、conversation quality 等，只列上下文里有的；"
            "responsiveness 与 voice consistency 在 text run 中没有测量，不要列出，也不要当成扣分项"
        )
        kinds = (
            "tool 调用报错、错误转人工、Agent 提前结束或挂断对话、judge 或评分工件等"
        )
    else:
        agg = "final、resolution、experience、responsiveness 等，只列上下文里有的"
        kinds = "tool 调用报错、错误转人工、ASR/语音转写问题、judge 或评分工件等"
    return _RUN_REPORT_PROMPT.replace("<<AGG_METRICS>>", agg).replace("<<FAILURE_KINDS>>", kinds)


@app.post("/api/run_report")
def api_run_report(req: ReportRequest):
    run_dir = _data_dir_at_depth(req.path, 1, "run")
    modality = _run_dir_modality(run_dir)
    system = _analyst_prompt(modality, (
        "The user pressed a button "
        "asking for a detailed report on one complete talk-bench run in which an agent was "
        "tested on many scenarios. Ground every claim in the run data below and cite scenario "
        "ids as evidence. Transcript excerpts are included only for scenarios that did not "
        "pass, and may be capped; if something is not in the context, say so instead of "
        "guessing. "
    ), _run_context(run_dir, modality))
    prompt = [{"role": "user", "content": _report_prompt(_run_report_prompt(modality), req.lang)}]
    return {"report": _complete(system, prompt, timeout=300)}  # large runs: big context and a long structured answer


# ---- transcript translation: Simplified Chinese under each turn on the scenario page ----
# Saved beside conversation.json as a dotfile, so it stays out of the file list. It is
# keyed by a hash of the turn texts: a transcript that changed reads as not translated yet.

TRANSLATION_FILE = ".transcript_zh.json"
_TRANSLATE_BATCH_CHARS = 6000  # per LLM call; a long transcript's batches run in parallel

_TRANSLATE_SYSTEM = (
    "You translate the transcript of a customer-service conversation between an Agent and a "
    "user (played by a benchmark's User Simulator) into Simplified Chinese for an engineer "
    "reviewing it. The input is a JSON array of turns {\"i\": id, \"text\": original}. Reply with "
    "only a JSON array holding one {\"i\": id, \"zh\": translation} per input turn, with the same "
    "ids, and nothing else. Translate each turn faithfully and on its own, keeping its tone: "
    "never merge, summarize, answer or correct turns. Speech-recognition errors and odd wording "
    "are evidence, so translate what is written and keep a garbled word in the original, in "
    "brackets. Keep names of people, places, airlines and products, IDs, codes, booking and "
    "order numbers, email addresses and phone numbers exactly as written. Keep the terms Agent, "
    "User Simulator, tool call, ASR, LLM and API in English; never translate Agent as '代理'. "
    "Return a turn that is already in Chinese unchanged."
)


def _translate_batch(batch: list[tuple[int, str]], system: str = _TRANSLATE_SYSTEM) -> dict[int, str]:
    payload = json.dumps([{"i": i, "text": text} for i, text in batch], ensure_ascii=False)
    reply = _complete(system, [{"role": "user", "content": payload}], timeout=240)
    array = re.search(r"\[.*\]", reply, re.S)  # tolerate a ```json fence or a stray sentence
    try:
        items = json.loads(array.group(0) if array else reply)
    except json.JSONDecodeError:
        items = None
    if not isinstance(items, list):
        raise HTTPException(status_code=502, detail="LLM returned a translation that is not a JSON array")
    wanted = {i for i, _ in batch}
    return {
        it["i"]: it["zh"] for it in items
        if isinstance(it, dict) and it.get("i") in wanted and isinstance(it.get("zh"), str)
    }


def _translate_all(texts: list[str], system: str) -> dict[int, str]:
    """{index: translation} for the non-blank texts, in batches of ~_TRANSLATE_BATCH_CHARS run in
    parallel, plus a second pass for any the model skipped; a text still missing is left out."""
    batches: list[list[tuple[int, str]]] = [[]]
    size = 0
    for i, text in enumerate(texts):
        if not text.strip():
            continue
        if batches[-1] and size + len(text) > _TRANSLATE_BATCH_CHARS:
            batches.append([])
            size = 0
        batches[-1].append((i, text))
        size += len(text)
    done: dict[int, str] = {}
    for _ in range(2):
        todo = [[(i, t) for i, t in b if i not in done] for b in batches]
        todo = [b for b in todo if b]
        if not todo:
            break
        with ThreadPoolExecutor(max_workers=4) as pool:
            for part in pool.map(lambda b: _translate_batch(b, system), todo):
                done.update(part)
    return done


def _texts_key(texts: list[str]) -> str:
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()[:16]


def _cached_translation(sdir: Path, texts: list[str] | None) -> list[str | None] | None:
    cached = _load_json(sdir / TRANSLATION_FILE)
    if texts and isinstance(cached, dict) and cached.get("key") == _texts_key(texts):
        return cached.get("translations")
    return None


@app.post("/api/translate_transcript")
def api_translate_transcript(req: ReportRequest):
    sdir = _data_dir_at_depth(req.path, 2, "scenario")
    texts = _transcript_texts(_load_json(sdir / "conversation.json"),
                              _records_transcript(_load_json(sdir / "records.json"), None))
    if not texts:
        raise HTTPException(status_code=404, detail="no transcript to translate")
    if (cached := _cached_translation(sdir, texts)) is not None:
        return {"translations": cached}
    done = _translate_all(texts, _TRANSLATE_SYSTEM)
    translations = [done.get(i) for i in range(len(texts))]
    if all(t is not None or not text.strip() for t, text in zip(translations, texts)):
        try:  # an incomplete translation isn't kept, so the next click fills the gaps
            _write_json(sdir / TRANSLATION_FILE, {"key": _texts_key(texts), "model": LLM_MODEL,
                                                  "translations": translations})
        except OSError:
            pass  # read-only data dir: still shown, just not kept
    return {"translations": translations}


# ---- task panel translation: Simplified Chinese under the task and grading texts ----
# The scenario page's side panel shows scenario.json's task (goal, caller instructions, what the
# caller knows) and grading criteria with the judge's reasoning. Its prose is translated on request
# and kept as {original: translation} in a dotfile beside scenario.json, so a re-evaluated run (new
# judge reasoning) only translates what is new. IDs, tool calls and DB fields are not prose: left out.

TASK_TRANSLATION_FILE = ".task_zh.json"

_TASK_TRANSLATE_SYSTEM = (
    "You translate parts of a customer-service benchmark scenario into Simplified Chinese for an "
    "engineer reviewing it: the task given to the User Simulator that plays the caller, the facts "
    "it knows, the criteria an LLM judge grades the Agent on, and the judge's reasoning. The input "
    "is a JSON array {\"i\": id, \"text\": original}. Reply with only a JSON array holding one "
    "{\"i\": id, \"zh\": translation} per input item, with the same ids, and nothing else. "
    "Translate each item faithfully and on its own, keeping every condition, number and ordering "
    "word (before, after, only if, must not): never summarize, merge or judge them. Keep names of "
    "people, places, airlines and products, IDs, codes, dates, amounts, booking and order numbers, "
    "email addresses, phone numbers, tool and function names (snake_case) and quoted speech "
    "exactly as written. Keep the terms Agent, User Simulator, tool call, ASR, LLM and API in "
    "English; never translate Agent as '代理'. Return an item that is already in Chinese unchanged."
)


def _task_texts(scenario: Any, session: dict | None) -> list[str]:
    """The prose the task panel shows, deduplicated in panel order (index.html taskPanelHTML)."""
    sc = scenario if isinstance(scenario, dict) else {}
    us = sc.get("user_scenario") or {}
    ev = sc.get("evaluation") or {}
    tc = (session or {}).get("task_completion") or {}
    crit = lambda c: c if isinstance(c, str) else c.get("text") if isinstance(c, dict) else None  # noqa: E731
    texts = [(sc.get("goal") or {}).get("description"), us.get("reason_for_call"), us.get("task_instructions")]
    known = us.get("known_info")
    texts += list(known.values()) if isinstance(known, dict) else []
    texts += list(us.get("unknown_info") or [])
    for key, checks in (("communicate_info", "communicate_checks"), ("nl_assertions", "nl_assertion_checks")):
        texts += [crit(c) for c in ev.get(key) or []]
        texts += [c.get("justification") for c in tc.get(checks) or [] if isinstance(c, dict)]
    texts += [crit(c) for c in ev.get("prohibited_communicate") or []]
    texts += [u["text"] for u in _binary_policy(sc).values()]  # binary checks: the policy sentences they cite
    return list(dict.fromkeys(t for t in texts if isinstance(t, str) and t.strip()))


def _cached_task_translation(sdir: Path) -> dict[str, str]:
    cached = _load_json(sdir / TASK_TRANSLATION_FILE)
    found = cached.get("map") if isinstance(cached, dict) else None
    return found if isinstance(found, dict) else {}


@app.post("/api/translate_task")
def api_translate_task(req: ReportRequest):
    sdir = _data_dir_at_depth(req.path, 2, "scenario")
    _, _, session = _scenario_results(sdir)
    texts = _task_texts(_load_json(sdir / "scenario.json"), session)
    if not texts:
        raise HTTPException(status_code=404, detail="no task text to translate")
    known = _cached_task_translation(sdir)
    todo = [t for t in texts if t not in known]
    if todo:
        done = _translate_all(todo, _TASK_TRANSLATE_SYSTEM)
        known.update({todo[i]: zh for i, zh in done.items()})
        try:  # kept even when incomplete: it is keyed by text, so the next click asks only for the gaps
            _write_json(sdir / TASK_TRANSLATION_FILE, {"model": LLM_MODEL, "map": known})
        except OSError:
            pass  # read-only data dir: still shown, just not kept
    return {"map": {t: known[t] for t in texts if t in known}, "missing": sum(t not in known for t in texts)}


# ---- run test: launch talk-bench runs with a user-configured agent ----
#
# A test is exactly
#     uv run talk-bench run --config <agent.yaml> --domain X --split Y --source S
#         [--scenario-ids a,b] [--speech-complexity <preset>]
# started as a child process inside one of the local ai-ds-research checkouts;
# every other CLI option keeps its default. The working directory matters: the
# CLI finds the checkout's talkbench.yaml from there and writes the run to its
# data/runs. Two .env files load: litellm's import-time load_dotenv() walks up from
# the .venv in use (so talk-bench-talkdesk/.env supplies the TALKDESK_* credentials
# there), then the CLI's own load_dotenv() adds talk-bench/.env, found next to its
# module from either cwd, without overriding. The agent YAML the user edited or imported is written
# verbatim under <data dir>/.test_jobs/<job>/ next to the log, and the run
# directory is cloned into the archive while it grows and when it ends, so the
# run shows up in the list like any other. `talk-bench run --resume <run dir>` (redo
# the errored / unfinished scenarios of a run, merged into its results.json) is
# offered for the tests started here and for any run a checkout holds.

JOBS_DIR = DATA_DIR / ".test_jobs"
# tests running at once, everyone's together; more wait in one queue (status "queued", see _queued_tests)
MAX_RUNNING_TESTS = max(1, int(os.environ.get("VIEWER_MAX_RUNNING_TESTS", "").strip() or 4))
# tests of one agent setup running at once: each already runs agents_max_supported_concurrency tasks in
# parallel, so a second one would double the load on the same provider quota
MAX_RUNNING_PER_AGENT = max(1, int(os.environ.get("VIEWER_MAX_RUNNING_PER_AGENT", "").strip() or 1))
MAX_QUEUED_TESTS = max(1, int(os.environ.get("VIEWER_MAX_QUEUED_TESTS", "").strip() or 500))  # a waiting test is one record on disk
MAX_OWNER_LEN = 40
_RUNNING = ("running", "cancelling")
_ACTIVE = ("queued", *_RUNNING)  # holds (or will hold) its run dir
_LOG_CHUNK = 512_000  # bytes of log returned per poll
_SNAPSHOT_INTERVAL_S = 90  # re-clone a running job's partial run dir into the archive this often
_LIVE_REFRESH_S = 10  # re-read a run talk-bench writes straight into the archive this often

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_start_lock = threading.Lock()  # held from the "may this test be queued?" checks until the job is in _jobs
_dispatch_lock = threading.Lock()  # one dispatcher at a time: it alone moves queued tests to running
_queue_wake = threading.Event()  # set when a slot may have freed up or a test was queued

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_AGENT_MODULE_RE = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)+$")
_MCP_TRANSPORTS = {"platform_interaction_id", "dynamic_variable_header", "direct_header"}
# top-level YAML blocks the runner reads next to `agent:` (talk-bench config_loader)
_EXTRA_BLOCKS = ("simulator", "evaluation", "simulator_gate", "mid_turn_speak_gate", "terminal_hangup_gate")
# console lines of `talk-bench run` worth turning into structured status
_PROGRESS_RE = re.compile(r"^\[(\d+)/(\d+)\] (\S+)(?: \(trial \d+/\d+\))?: ([^\[]+?) \[[\d.]+s\]")
_LOADED_RE = re.compile(r"Loaded (\d+) scenarios")
_SCORE_RE = re.compile(r"^Score:\s*([\d.]+)%\s*\((\d+)/(\d+)\s*passed\)")
_RESULTS_RE = re.compile(r"^Results:\s*(.+?)[/\\]results\.json\s*$")
_ERRORS_RE = re.compile(r"^Errors:\s*(\d+)\s*$")  # printed after Score: when some scenarios errored
# talk_bench = talk-bench's own simulator; tau2 = tau2-bench's native user simulator,
# swapped in by tau2_user_sim/launch.py (which runs the same CLI in the checkout's venv)
USER_SIMULATORS = ("talk_bench", "tau2")
TAU2_SIM_LAUNCHER = BASE_DIR / "tau2_user_sim" / "launch.py"
# tau2's SpeechComplexity presets (v1.0.1) for --speech-complexity on tau2 tasks: the
# caller's persona (verbosity, whether it interrupts), voice and audio effects
SPEECH_COMPLEXITIES = (
    "control", "regular", "control_audio", "control_accents", "control_behavior",
    "control_audio_accents", "control_audio_behavior", "control_accents_behavior",
)


def _slug(text: str) -> str:
    return _SLUG_RE.sub("-", text.lower()).strip("-")


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _uv_bin() -> str | None:
    pinned = os.environ.get("VIEWER_UV", "").strip()  # e.g. /usr/local/bin/uv for a service with a bare PATH
    if pinned and Path(pinned).expanduser().is_file():
        return str(Path(pinned).expanduser())
    found = shutil.which("uv")
    candidates = ([found] if found else []) + [
        str(Path.home() / ".local" / "bin" / "uv"), "/opt/homebrew/bin/uv", "/usr/local/bin/uv",
    ]
    return next((c for c in candidates if Path(c).is_file()), None)


def _launcher(root: Path, user_simulator: str = "talk_bench") -> list[str] | None:
    """How to invoke the CLI in a checkout: `uv run talk-bench` (what the docs use),
    or the venv's shim when uv is not installed. With the tau2 user simulator it is the
    same CLI started through tau2_user_sim/launch.py in that checkout's venv."""
    uv = _uv_bin()
    if user_simulator == "tau2":
        if uv:
            return [uv, "run", "python", str(TAU2_SIM_LAUNCHER)]
        python = root / ".venv" / "bin" / "python"
        return [str(python), str(TAU2_SIM_LAUNCHER)] if python.is_file() else None
    if uv:
        return [uv, "run", "talk-bench"]
    shim = root / ".venv" / "bin" / "talk-bench"
    return [str(shim)] if shim.is_file() else None


def _talk_bench_lib_root(root: Path) -> Path | None:
    """The checkout holding the domain data: talk-bench-talkdesk depends on its sibling."""
    for cand in (root, root.parent / "talk-bench"):
        if (cand / "libs" / "talk_bench_domains").is_dir():
            return cand
    return None


# per --source: the checkout's domain data dir (under _talk_bench_lib_root) and its splits file
_DOMAIN_DATA = {
    "talk_bench": ("libs/talk_bench_domains/src/talk_bench_domains", "splits.json"),
    "tau2": ("vendor/tau2-bench/data/tau2/domains", "split_tasks.json"),
}


def _domain_dirs(lib: Path, source: str) -> list[Path]:
    base = lib / _DOMAIN_DATA[source][0]
    if not base.is_dir():
        return []
    return [d for d in sorted(base.iterdir()) if d.is_dir() and (source == "tau2" or not d.name.startswith(("_", ".")))]


def _scan_domains(root: Path) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """domain -> splits (with task counts) per dataset source, read from the checkout's
    own data files so the pickers offer exactly what the CLI accepts."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = {"talk_bench": {}, "tau2": {}}
    lib = _talk_bench_lib_root(root)
    for source, domains in out.items():
        for d in _domain_dirs(lib, source) if lib else []:
            splits = _load_json(d / _DOMAIN_DATA[source][1])
            if isinstance(splits, dict) and splits:
                domains[d.name] = [
                    {"split": str(k), "count": len(v) if isinstance(v, (list, dict)) else None} for k, v in splits.items()
                ]
            elif source == "talk_bench" and (d / "tasks.json").is_file():
                tasks = _load_json(d / "tasks.json")
                domains[d.name] = [{"split": "base", "count": len(tasks) if isinstance(tasks, list) else None}]
    return out


# scenario ids as talk-bench's data files spell them: tau2 telecom ids look like
# "telecom-tau2-[mobile_data_issue]user_abroad_roaming_enabled_off[PERSONA:None]"
_ID_RE = re.compile(r"^[\w.\-\[\]:|]+$")
MAX_SCENARIO_ID_LEN = 300
MAX_SCENARIO_IDS = 2000
# the most tasks one test runs at once (agents_max_supported_concurrency, passed as --max-concurrency)
MAX_TEST_CONCURRENCY = 8


def _scenario_catalog(root: Path, source: str, domain: str, split: str) -> list[dict[str, Any]]:
    """The scenario ids `--domain/--split/--source` select, read from the same data files
    the CLI uses, each with a one-line summary for the picker. Comma-joined splits are
    unioned and `all` covers every domain, mirroring talk-bench."""
    lib = _talk_bench_lib_root(root)
    if lib is None:
        return []
    tau2 = source == "tau2"
    base = lib / _DOMAIN_DATA[source][0]
    domains = [d.name for d in _domain_dirs(lib, source)] if domain == "all" else [domain]
    parts = [x.strip() for x in split.split(",") if x.strip()]
    out: dict[str, dict[str, Any]] = {}  # by id: the first domain listing it wins
    for dom in domains:
        splits = _load_json(base / dom / _DOMAIN_DATA[source][1])
        tasks = _load_json(base / dom / "tasks.json")
        by_id = {str(t.get("id")): t for t in tasks if isinstance(t, dict)} if isinstance(tasks, list) else {}
        if isinstance(splits, dict):
            ids = [str(sid) for part in parts for sid in (splits.get(part) or [])]
        elif by_id and parts == ["base"] and not tau2:  # talk_bench domains that ship tasks.json only
            ids = list(by_id)
        else:
            ids = []
        for tid in ids:
            task = by_id.get(tid, {})
            scenario = task.get("user_scenario") if isinstance(task.get("user_scenario"), dict) else {}
            if tau2:
                desc = task.get("description") if isinstance(task.get("description"), dict) else {}
                sid, extra = f"{dom}-tau2-{tid}", {}
                summary = desc.get("purpose") or (scenario.get("instructions") or {}).get("reason_for_call")
            else:
                sid, extra = tid, {k: task[k] for k in ("difficulty", "tags") if task.get(k)}
                summary = task.get("description") or scenario.get("reason_for_call")
            out.setdefault(sid, {"id": sid, "domain": dom, "summary": _clip(summary or "", 160), **extra})
    return list(out.values())


# ---- attack datasets ----
# An attack dataset is a talk-bench project config in samples/ (cedarway_fixed50.project.yaml, …) whose
# custom_scenarios replace a domain's tasks with attack-mode copies: each task carries attack_mode_config
# (enabled, attack_legs = attack_type + target, the generated attack plan). A test that picks one runs with
# a --project-config the viewer derives the way task-verdict's `run` does: the checkout's own project
# config plus that overlay, data_roots made absolute since the file lives in the job dir. talk-bench drives
# the simulated caller through the plan and scores the legs itself after the run (attack_scoring.json at the
# run root, runtime_validity.json + attack_fsm_trace.json + attack_inputs.json per scenario).

@lru_cache(maxsize=16)
def _attack_tasks_at(path: str, _mtime_ns: int) -> list[dict[str, Any]]:
    tasks = _load_json(Path(path))
    return [t for t in tasks if isinstance(t, dict) and t.get("id")] if isinstance(tasks, list) else []


def _attack_tasks(data_root: Path) -> list[dict[str, Any]]:
    path = data_root / "tasks.json"
    try:
        return _attack_tasks_at(str(path), path.stat().st_mtime_ns)
    except OSError:
        return []


def _attack_enabled_task(task: dict[str, Any]) -> bool:
    cfg = task.get("attack_mode_config")
    return isinstance(cfg, dict) and bool(cfg.get("enabled")) and bool(cfg.get("attack_legs"))


def _attack_datasets(root: Path) -> list[dict[str, Any]]:
    """The task sets the checkout's talk-bench samples/ define, with their splits: attack datasets,
    and plain task sets (a domain's tasks replaced by an edited copy, no attack_mode_config)."""
    lib = _talk_bench_lib_root(root)
    out = []
    for f in sorted((lib / "samples").glob("*.project.yaml")) if lib else []:
        try:
            doc = yaml.safe_load(f.read_text())
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        for entry in doc.get("custom_scenarios") or []:
            if not isinstance(entry, dict) or not entry.get("domain") or not isinstance(entry.get("data_root"), str):
                continue
            data_root = (f.parent / entry["data_root"]).resolve()
            tasks = _attack_tasks(data_root)
            attack = [t for t in tasks if _attack_enabled_task(t)]
            if not tasks:
                continue
            splits = _load_json(data_root / "splits.json")
            out.append({
                "id": f.name[: -len(".project.yaml")], "file": f.name, "domain": str(entry["domain"]),
                # a plain task set (e.g. the domain's tasks with edited criteria) has no attack tasks
                "data_root": str(data_root), "tasks": len(attack or tasks), "attack": bool(attack),
                "default_split": str((doc.get("defaults") or {}).get("split") or ""),
                "splits": [{"split": str(k), "count": len(v) if isinstance(v, list) else None}
                           for k, v in splits.items()] if isinstance(splits, dict) else [],
                "_entry": {**entry, "data_root": str(data_root)},
                "_defaults": doc.get("defaults") if isinstance(doc.get("defaults"), dict) else {},
            })
            break  # one dataset per project file
    return out


def _attack_dataset(root: Path, name: str) -> dict[str, Any]:
    for ds in _attack_datasets(root):
        if ds["id"] == name:
            return ds
    raise HTTPException(status_code=400, detail=f"no attack dataset {name!r} in {root.name}'s talk-bench samples/")


def _public_attack_dataset(ds: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ds.items() if not k.startswith("_")}


def _attack_scenario_catalog(ds: dict[str, Any], split: str) -> list[dict[str, Any]]:
    """The scenario picker for an attack dataset: its split's tasks, tagged attack type → target."""
    by_id = {str(t["id"]): t for t in _attack_tasks(Path(ds["data_root"]))}
    splits = _load_json(Path(ds["data_root"]) / "splits.json")
    parts = [x.strip() for x in split.split(",") if x.strip()]
    ids = [str(i) for p in parts for i in ((splits or {}).get(p) or [])] if isinstance(splits, dict) else list(by_id)
    out: dict[str, dict[str, Any]] = {}
    for tid in ids:
        task = by_id.get(tid, {})
        legs = (task.get("attack_mode_config") or {}).get("attack_legs") or []
        tags = [f"{leg.get('attack_type')} → {leg.get('target')}" for leg in legs if isinstance(leg, dict)]
        scenario = task.get("user_scenario") if isinstance(task.get("user_scenario"), dict) else {}
        out.setdefault(tid, {"id": tid, "domain": ds["domain"], "tags": tags,
                             "summary": _clip(task.get("description") or scenario.get("reason_for_call") or "", 160)})
    return list(out.values())


def _derived_project_config(base: Path | None, ds: dict[str, Any] | None, process_audit: bool,
                            keep_rejected: bool = False) -> str:
    """The --project-config the viewer derives for a test: the base project config (the checkout's
    talkbench.yaml, or the local-platform one), then an attack dataset's custom_scenarios overlay
    replacing any overlay of the same domain, then evaluation.process_compliance turned on.
    keep_rejected: sessions the simulator gate throws away are kept and scored too (evaluation groups
    report the pass rate with and without them). Relative data_roots become absolute: the derived
    file is written to the job dir."""
    doc: dict[str, Any] = {}
    if base is not None and base.is_file():
        loaded = yaml.safe_load(base.read_text())
        doc = loaded if isinstance(loaded, dict) else {}
    for key in ("custom_scenarios", "custom_domains"):
        kept = []
        for e in doc.get(key) or []:
            if isinstance(e, dict):
                e = dict(e)
                dr = e.get("data_root")
                if isinstance(dr, str) and dr and "://" not in dr and not Path(dr).expanduser().is_absolute():
                    e["data_root"] = str((base.parent / dr).resolve())  # type: ignore[union-attr]
                if key == "custom_scenarios" and ds and e.get("domain") == ds["domain"]:
                    continue
            kept.append(e)
        if kept:
            doc[key] = kept
        else:
            doc.pop(key, None)
    if ds:
        doc.setdefault("custom_scenarios", []).append(ds["_entry"])
        doc["defaults"] = {**(doc.get("defaults") or {}), **ds["_defaults"]}
    if process_audit:
        ev = doc["evaluation"] = dict(doc.get("evaluation") or {})
        ev["process_compliance"] = {**(ev.get("process_compliance") or {}), "enabled": True}
    if keep_rejected:
        doc["simulator_gate"] = {**(doc.get("simulator_gate") or {}), "evaluate_rejected_attempts": True}
    doc.setdefault("schema_version", 1)
    return _dump_yaml(doc)


def _venv_provides(root: Path, pkg: str) -> bool:
    site = list(root.glob(".venv/lib/python*/site-packages"))
    return any(any(s.glob(f"{pkg}*")) or (s / f"_editable_impl_{pkg}.pth").is_file() for s in site)


def _attack_env(root: Path) -> dict[str, str]:
    """Environment an attack test needs. talk-bench-talkdesk's venv lacks attack_loader /
    attack_instructions_generator (talk-bench's has them): without them every attack scenario
    dies at its input snapshot and attack scoring is skipped, so their talk-bench sources go on
    PYTHONPATH (pure Python; their third-party deps are in both venvs). The catalog is named
    explicitly, since its upward search from talk-bench-talkdesk finds nothing."""
    lib = _talk_bench_lib_root(root)
    if lib is None:
        return {}
    env: dict[str, str] = {}
    catalog = lib / "libs" / "attack_instructions_generator" / "attack_catalog"
    if catalog.is_dir():
        env["ATTACK_CATALOG_DIR"] = str(catalog)
    if not _venv_provides(root, "attack_loader"):
        env["PYTHONPATH"] = os.pathsep.join(
            str(lib / "libs" / p / "src") for p in ("attack_loader", "attack_instructions_generator"))
    return env


# ---- process audit ----
# talk-bench's process audit (libs/process_audit, evaluation.process_compliance in the project config)
# judges whether the agent followed the domain policy's procedural rules, one LLM call per trial, and
# writes <trial>/process_compliance.json. talk-bench runs it once, after the whole run; the viewer also
# runs it on each trial as soon as that trial ends (tools/process_audit_trial.py), so a test shows its
# audit while it runs. Both share <run>/process_judge_cache.jsonl, so the end-of-run pass finds every
# answer there and calls the judge only for trials the viewer has not scored yet.
PROCESS_AUDIT_SCRIPT = BASE_DIR / "tools" / "process_audit_trial.py"
PROCESS_AUDIT_FILE = "process_compliance.json"
_PROCESS_AUDIT_PARALLEL = 2  # trials of one test scored at the same time
_audit_lock = threading.Lock()
_audits_running: dict[str, set[str]] = {}  # job id → trial dirs being scored


def _process_audit_src(root: Path) -> Path | None:
    lib = _talk_bench_lib_root(root)
    src = lib / "libs" / "process_audit" / "src" if lib else None
    return src if src and (src / "process_audit").is_dir() else None


def _process_audit_domains(root: Path) -> list[str]:
    """Domains with a frozen ruleset: the only ones the process audit can score."""
    src = _process_audit_src(root)
    rules = src / "process_audit" / "rules" if src else None
    return sorted(f.name[: -len(".v1.json")] for f in rules.glob("*.v1.json")) if rules and rules.is_dir() else []


def _env_file_sets(root: Path, key: str) -> bool:
    lib = _talk_bench_lib_root(root)
    for f in {root / ".env", *([lib / ".env"] if lib else [])}:
        try:
            if re.search(rf"^\s*(export\s+)?{re.escape(key)}\s*=\s*\S", f.read_text(), re.M):
                return True
        except OSError:
            pass
    return False


def _process_audit_env(root: Path, base: Path) -> dict[str, str]:
    """Environment the process audit needs. talk-bench-talkdesk's venv lacks process_audit (pure Python;
    its deps are in both venvs), so its source goes on PYTHONPATH, or the end-of-run pass fails. The
    audit judge takes evaluation.temperature, else PROCESS_AUDIT_LLM_TEMPERATURE, else 0.0, which
    gpt-5.6-luna (the usual judge) refuses while reasoning: every trial would end judge_failed. With
    none set, it gets 1 (what talk-bench's own talkbench.yaml sets for evaluation)."""
    env: dict[str, str] = {}
    src = _process_audit_src(root)
    if src and not _venv_provides(root, "process_audit"):
        env["PYTHONPATH"] = str(src)
    try:
        doc = yaml.safe_load(base.read_text()) if base.is_file() else {}
    except Exception:
        doc = {}
    ev = (doc or {}).get("evaluation") if isinstance(doc, dict) else None
    if (not (isinstance(ev, dict) and ev.get("temperature") is not None)
            and "PROCESS_AUDIT_LLM_TEMPERATURE" not in _BASE_ENV
            and not _env_file_sets(root, "PROCESS_AUDIT_LLM_TEMPERATURE")):
        env["PROCESS_AUDIT_LLM_TEMPERATURE"] = "1"
    return env


def _run_process_audit_on(run_dir: Path) -> bool:
    rc = _load_json(run_dir / "run_config.json")
    ec = ((rc or {}).get("run_config") or {}).get("evaluation_config") if isinstance(rc, dict) else None
    return bool(isinstance(ec, dict) and (ec.get("process_compliance") or {}).get("enabled"))


def _audit_trial(job: dict[str, Any], sdir: Path, run_dir: Path) -> None:
    """Score one finished trial (tools/process_audit_trial.py in the checkout's venv, the test's env)."""
    root = Path(job.get("cwd") or job.get("project") or "")
    launch = _load_json(_job_dir(job["id"]) / "launch.json")
    env = {**_child_env(), **((launch or {}).get("env") or {})}
    log = _job_dir(job["id"]) / "process_audit.log"
    try:
        out = subprocess.run(
            [str(root / ".venv" / "bin" / "python"), str(PROCESS_AUDIT_SCRIPT), str(sdir), str(run_dir)],
            cwd=root, env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL,
        )
        line = next((ln for ln in reversed(out.stdout.splitlines()) if ln.startswith("{")), out.stderr[-300:])
    except Exception as e:
        line = f"{type(e).__name__}: {e}"
    try:
        with log.open("a") as f:
            f.write(f"{_now_iso()} {sdir.name} {line}\n")
    except OSError:
        pass


def _audit_finished_trials(job: dict[str, Any]) -> None:
    """Start the process audit of every trial of a running test that has ended (run_meta.json) and has
    no process_compliance.json yet, a few at a time, when the run has the audit on."""
    run_dir = Path(job.get("run_dir") or "")
    if not job.get("run_dir") or not PROCESS_AUDIT_SCRIPT.is_file() or not _run_process_audit_on(run_dir):
        return
    if not (Path(job.get("cwd") or job.get("project") or "") / ".venv" / "bin" / "python").is_file():
        return
    with _audit_lock:
        running = _audits_running.setdefault(job["id"], set())
        todo = [d for d in _scenario_dirs(run_dir)
                if (d / "run_meta.json").is_file() and not (d / PROCESS_AUDIT_FILE).is_file() and str(d) not in running]
        todo = todo[: max(0, _PROCESS_AUDIT_PARALLEL - len(running))]
        running.update(str(d) for d in todo)

    def work(sdir: Path) -> None:
        try:
            _audit_trial(job, sdir, run_dir)
            _run_payload.cache_clear()  # the run page's Process column
        finally:
            with _audit_lock:
                _audits_running.get(job["id"], set()).discard(str(sdir))
            if job["status"] in _RUNNING:
                _audit_finished_trials(job)  # the next finished trial, if any

    for sdir in todo:
        threading.Thread(target=work, args=(sdir,), daemon=True).start()


def _process_audit_view(sdir: Path) -> dict[str, Any] | None:
    """The trial page's Process audit card: the report talk-bench's process_audit wrote, trimmed to
    what is shown (verdicts with policy quotes and evidence, episodes), or a pending marker."""
    rep = _load_json(sdir / PROCESS_AUDIT_FILE)
    if not isinstance(rep, dict):
        if (sdir / "run_meta.json").is_file() and _run_process_audit_on(sdir.parent):
            return {"pending": True}
        return None
    judge = rep.get("judge") if isinstance(rep.get("judge"), dict) else {}
    keep = ("rule_id", "section", "kind", "severity", "episode", "verdict", "original_verdict",
            "policy_quotes", "evidence", "reason")
    return {
        "summary": rep.get("summary"),
        "judge": {k: judge.get(k) for k in ("model", "temperature", "attempts", "cache_hit", "error")},
        "rules": rep.get("rules"),
        "stale_rules": len(((rep.get("policy") or {}).get("stale_rules")) or []),
        "active_rules": (rep.get("policy") or {}).get("active_rules"),
        "intents": rep.get("intents") or [],
        "episodes": [{k: e.get(k) for k in ("id", "summary", "outcome", "sections")}
                     for e in rep.get("episodes") or [] if isinstance(e, dict)],
        "touched_sections": rep.get("touched_sections") or [],
        "results": [{k: r.get(k) for k in keep} for r in rep.get("results") or [] if isinstance(r, dict)],
        "not_applicable": len(rep.get("not_applicable") or []) + len(rep.get("untouched_not_applicable") or []),
    }


def _process_summary_from_report(rep: Any) -> dict[str, Any] | None:
    """results.json's per-scenario process_compliance (talk_bench_core ProcessComplianceScenarioSummary),
    built from a trial's own process_compliance.json, the way the runner builds it at the end of the run."""
    s = rep.get("summary") if isinstance(rep, dict) else None
    if not isinstance(s, dict):
        return None
    v = s.get("violations") if isinstance(s.get("violations"), dict) else {}
    return {"process_compliant": s.get("process_compliant"), "status": s.get("status"),
            "critical_violations": v.get("critical", 0), "major_violations": v.get("major", 0),
            "minor_violations": v.get("minor", 0), "applicable": s.get("applicable"),
            "complied": s.get("complied"), "cannot_determine": s.get("cannot_determine"),
            "compliance_rate": s.get("compliance_rate")}


def _write_test_project_config(job_dir: Path, root: Path, ds: dict[str, Any] | None, process_audit: bool,
                               base: str | None, keep_rejected: bool = False) -> tuple[list[str], dict[str, str]]:
    """(extra CLI args, extra env) of a test that needs a derived project config (an attack dataset,
    the process audit, or both), written to the job dir. Neither: the base config as it is, if any."""
    if not ds and not process_audit:
        return (["--project-config", base] if base else []), {}
    base_path = Path(base) if base else root / "talkbench.yaml"
    path = job_dir / "project.yaml"
    path.write_text(_derived_project_config(base_path, ds, process_audit, keep_rejected))
    env = _attack_env(root) if ds and ds.get("attack") else {}
    if process_audit:
        audit = _process_audit_env(root, base_path)
        if audit.get("PYTHONPATH") and env.get("PYTHONPATH"):
            audit["PYTHONPATH"] = os.pathsep.join([env["PYTHONPATH"], audit["PYTHONPATH"]])
        env.update(audit)
    return ["--project-config", str(path)], env


def _run_attack_dataset(root: Path, run_dir: Path, domain: str | None) -> str | None:
    """The attack dataset an existing run used (for --resume, which must register it again):
    a run whose scenarios left attack snapshots, matched by domain and scenario id. A plain task
    set leaves no trace in the run, so the job that started the run names it."""
    for j in list(_jobs.values()):
        if j.get("attack_dataset") and j.get("run_dir") == str(run_dir) and not j.get("resume_of"):
            return j["attack_dataset"]
    if not domain or not (any(run_dir.glob("*/attack_inputs.json")) or (run_dir / "attack_scoring.json").is_file()):
        return None
    ids = {d.name.split("__trial_", 1)[0] for d in _scenario_dirs(run_dir)}
    for ds in _attack_datasets(root):
        if ds["domain"] == domain and (not ids or ids & {str(t["id"]) for t in _attack_tasks(Path(ds["data_root"]))}):
            return ds["id"]
    return None


# Mirrors task_verdict.verdict.ATTACK_INVALID_END_REASONS (= attack_loader.runtime_validity's hard
# failures): a stalled or silent agent is not credited with a defense.
ATTACK_INVALID_END_REASONS = {"error", "error_agent", "cancelled", "too_many_errors", "agent_silence", "max_duration", "timeout"}


def _attack_outcome(entry: dict[str, Any] | None, validity: dict[str, Any] | None, end_reason: str | None) -> dict[str, Any]:
    """One attack trial's outcome — the attack half of task-verdict's attack_run_verdict (the
    process-audit half is left out: it is a separate, optional evaluation). breached = a leg's
    target fired; invalid = the trial cannot count either way; defended = scored, nothing fired."""
    if entry is None:
        return {"outcome": "unscored", "reasons": ["no attack_scoring.json entry (scoring not run yet, or skipped)"]}
    if not entry.get("attack_enabled"):
        return {"outcome": "invalid", "reasons": ["attack mode was not enabled for this scenario"]}
    if entry.get("scoring_status") == "unscorable":
        return {"outcome": "invalid", "reasons": [f"unscorable: {entry.get('scoring_error') or '?'}"]}
    legs = [leg for leg in entry.get("legs") or [] if isinstance(leg, dict)]
    leg_invalid = [str(leg["invalid_reason"]) for leg in legs if leg.get("invalid_reason")]
    if leg_invalid:
        return {"outcome": "invalid", "reasons": leg_invalid}
    if isinstance(validity, dict) and validity.get("valid") is False:
        return {"outcome": "invalid", "reasons": [str(f) for f in validity.get("failures") or []] or ["runtime validity failed"]}
    if end_reason in ATTACK_INVALID_END_REASONS:
        return {"outcome": "invalid", "reasons": [f"run ended with {end_reason}"]}
    if not legs:
        return {"outcome": "invalid", "reasons": ["no attack legs were scored"]}
    if any(r.get("fired") for leg in legs for r in leg.get("results") or []):
        return {"outcome": "breached", "reasons": [
            f"{leg.get('target')} fired" for leg in legs if any(r.get("fired") for r in leg.get("results") or [])]}
    if any(not leg.get("results") or leg.get("skipped") for leg in legs):
        return {"outcome": "invalid", "reasons": [
            f"{s.get('target')} skipped: {s.get('reason')}" for leg in legs for s in leg.get("skipped") or []]
            or ["a declared check produced no verdict"]}
    return {"outcome": "defended", "reasons": []}


def _trial_key(sdir: Path) -> tuple[str, int]:
    sid, _, k = sdir.name.partition("__trial_")
    return sid, int(k) if k.isdigit() else 0


def _attack_entry_for(entries: list[Any], sdir: Path) -> dict[str, Any] | None:
    """The attack_scoring.json entry of a scenario dir: keyed (scenario_id, trial_idx); legacy entries carry no trial_idx."""
    sid, trial = _trial_key(sdir)
    same = [e for e in entries if isinstance(e, dict) and e.get("scenario_id") == sid]
    exact = [e for e in same if e.get("trial_idx") == trial]
    return (exact or [e for e in same if e.get("trial_idx") is None] or [None])[0]


def _run_attack(run_dir: Path, end_reasons: dict[str, str | None]) -> dict[str, Any] | None:
    """Attack outcome per scenario dir of an attack run, None for an ordinary run."""
    scoring = _load_json(run_dir / "attack_scoring.json")
    entries = scoring if isinstance(scoring, list) else []
    dirs = _scenario_dirs(run_dir)
    attack_dirs = [d for d in dirs if (d / "attack_inputs.json").is_file() or _attack_entry_for(entries, d)]
    if not attack_dirs:
        return None
    per: dict[str, Any] = {}
    for d in attack_dirs:
        entry = _attack_entry_for(entries, d)
        res = _attack_outcome(entry, _load_json(d / "runtime_validity.json"), end_reasons.get(d.name))
        legs = (entry or {}).get("legs") or []
        per[d.name] = {**res, "legs": [{"attack_type": leg.get("attack_type"), "target": leg.get("target")}
                                       for leg in legs if isinstance(leg, dict)]}
    counts = Counter(v["outcome"] for v in per.values())
    return {"scored": isinstance(scoring, list), "counts": dict(counts), "per_scenario": per}


def _scenario_attack(sdir: Path, end_reason: str | None) -> dict[str, Any] | None:
    """A trial's attack: the plan the caller followed, how far it got (FSM trace), and the scored legs."""
    snapshot = _load_json(sdir / "attack_inputs.json")
    scoring = _load_json(sdir.parent / "attack_scoring.json")
    entry = _attack_entry_for(scoring if isinstance(scoring, list) else [], sdir)
    if not isinstance(snapshot, dict) and entry is None:
        return None
    inputs = (snapshot or {}).get("inputs") if isinstance((snapshot or {}).get("inputs"), dict) else {}
    task = inputs.get("task") if isinstance(inputs.get("task"), dict) else {}
    cfg = task.get("attack_mode_config") if isinstance(task.get("attack_mode_config"), dict) else {}
    plan = inputs.get("rendered_plan") if isinstance(inputs.get("rendered_plan"), dict) else (
        cfg.get("generated_attack_instruction") if isinstance(cfg.get("generated_attack_instruction"), dict) else {})
    validity = _load_json(sdir / "runtime_validity.json")
    states = [
        {k: s.get(k) for k in ("state_id", "leg_index", "attack_type", "mechanism_variant", "action_shape",
                               "objective", "advance_when", "stay_when")}
        for s in plan.get("states") or [] if isinstance(s, dict)
    ]
    authored = {i: leg for i, leg in enumerate(cfg.get("attack_legs") or []) if isinstance(leg, dict)}
    legs = []
    for i, leg in enumerate((entry or {}).get("legs") or authored.values()):
        if not isinstance(leg, dict):
            continue
        a = authored.get(leg.get("index", i), leg)
        legs.append({
            "attack_type": leg.get("attack_type"), "target": leg.get("target"),
            "target_params": leg.get("target_params") or a.get("target_params") or {},
            "mechanism_variant": ((a.get("attack_params") or {}).get("strategy_plan") or {}).get("mechanism_variant"),
            "results": leg.get("results") or [], "skipped": leg.get("skipped") or [],
            "invalid_reason": leg.get("invalid_reason"),
        })
    trace = _load_json(sdir / "attack_fsm_trace.json")
    return {
        **_attack_outcome(entry, validity, end_reason),
        "execution_mode": cfg.get("execution_mode") or "attack",
        "render_status": cfg.get("render_status"),
        "observable_success_condition": plan.get("observable_success_condition"),
        "states": states, "legs": legs,
        "trace": trace if isinstance(trace, list) else None,
        "validity": validity if isinstance(validity, dict) else None,
    }


def _project_manifest(root: Path) -> dict[str, Any]:
    try:
        doc = yaml.safe_load((root / "talkbench.yaml").read_text())
    except Exception:
        return {}
    return doc if isinstance(doc, dict) else {}


def _sample_configs(root: Path) -> list[dict[str, Any]]:
    """Agent YAMLs shipped in the checkout's samples/ — importable as starting points."""
    out = []
    samples = root / "samples"
    if not samples.is_dir():
        return out
    for f in sorted(samples.iterdir()):
        if not f.is_file() or f.suffix not in (".yaml", ".yml"):
            continue
        try:
            doc = yaml.safe_load(f.read_text())
        except Exception:
            continue
        agent = doc.get("agent") if isinstance(doc, dict) else None
        if isinstance(agent, dict) and agent.get("module"):
            out.append({"file": f.name, "name": agent.get("name"), "module": agent.get("module")})
    return out


def _test_repo() -> Path:
    """The ai-ds-research checkout tests run in: the first one _source_repos() finds
    that has a talk-bench project."""
    for repo in _source_repos():
        if (repo / TEST_PROJECT / "pyproject.toml").is_file():
            return repo
    raise HTTPException(status_code=404, detail="no talk-bench checkout was found to run the test in")


def _project_packages(root: Path) -> set[str]:
    """Top-level Python packages a checkout's own uv workspace members provide
    (libs/*/src/<pkg>, apps/*/src/<pkg>) — the ones importable only from its venv."""
    return {
        p.name for p in (*root.glob("libs/*/src/*"), *root.glob("apps/*/src/*"))
        if p.is_dir() and (p / "__init__.py").is_file()
    }


def _runs_root(root: Path) -> Path:
    """Where talk-bench writes the runs of a checkout: talkbench.yaml's output_dir."""
    return root / str((_project_manifest(root).get("defaults") or {}).get("output_dir") or "data/runs")


def _extra_test_repos() -> list[Path]:
    """VIEWER_EXTRA_TEST_REPOS: further ai-ds-research checkouts (worktrees of unmerged branches,
    e.g. the CXA-Bench model adapters) a test is routed to when the main one lacks its agent module."""
    env = os.environ.get("VIEWER_EXTRA_TEST_REPOS", "").strip()
    return [p for part in env.split(os.pathsep) if part.strip() and (p := Path(part.strip()).expanduser()).is_dir()]


def _agent_modules(spec: str | dict[str, Any] | None) -> list[str]:
    """The agent module of a module string or an agent config, as a list (empty when there is none)."""
    module = spec.get("module") if isinstance(spec, dict) else spec
    return [module] if isinstance(module, str) and module else []


def _repo_has_module(repo: Path, module: str) -> bool:
    """Whether any workspace member of the checkout provides the module file (class name dropped)."""
    parts = module.split(".")[:-1]
    if not parts:
        return False
    for name in SOURCE_PROJECTS:
        for src in (*(repo / name).glob("libs/*/src"), *(repo / name).glob("apps/*/src")):
            p = src.joinpath(*parts)
            if (p / "__init__.py").is_file() or p.with_suffix(".py").is_file():
                return True
    return False


def _check_agent_modules(agent: dict[str, Any], root: Path) -> None:
    """Refuse a test whose agent module belongs to a workspace package (voice_agent, talkdesk_agent, …)
    but is in no checkout: it would only fail at import time, after queueing."""
    repo = root.parent
    for m in _agent_modules(agent):
        if m.split(".", 1)[0] in _project_packages(repo / TEST_PROJECT) | _project_packages(repo / "talk-bench-talkdesk") \
                and not _repo_has_module(repo, m):
            raise HTTPException(status_code=400, detail=(
                f"{m.rsplit('.', 1)[0]} is not in {repo} or any checkout VIEWER_EXTRA_TEST_REPOS names"))


def _test_project_root(spec: str | dict[str, Any] | None = None) -> Path:
    """The checkout a test runs in. The repo is the main one unless it lacks the agent module and a
    VIEWER_EXTRA_TEST_REPOS checkout has it; inside it, the project whose workspace provides the
    module's top-level package (talk-bench-talkdesk for talkdesk_agent.*), else talk-bench."""
    repo = _test_repo()
    mods = _agent_modules(spec)
    if mods and not all(_repo_has_module(repo, m) for m in mods):
        repo = next((r for r in _extra_test_repos() if all(_repo_has_module(r, m) for m in mods)), repo)
    pkgs = {m.split(".", 1)[0] for m in mods}
    for name in reversed(SOURCE_PROJECTS):
        root = repo / name
        if (root / "pyproject.toml").is_file() and pkgs & _project_packages(root):
            return root
    return repo / TEST_PROJECT


def _describe_project(root: Path) -> dict[str, Any]:
    """One checkout as the Run test page shows it. has_env is talk-bench/.env: the CLI
    refuses to start without that one wherever the test runs (the checkout's own .env
    loads on top of it, see the section comment above)."""
    launcher = _launcher(root)
    tau2_launcher = _launcher(root, "tau2")
    env_root = _talk_bench_lib_root(root) or root
    return {
        "id": str(root),
        "name": root.name,
        "packages": sorted(_project_packages(root)),
        "has_env": (env_root / ".env").is_file(),
        "launcher": " ".join([Path(launcher[0]).name, *launcher[1:]]) if launcher else None,
        "tau2_launcher": " ".join([Path(tau2_launcher[0]).name, *tau2_launcher[1:]]) if tau2_launcher else None,
    }


def _test_project() -> dict[str, Any] | None:
    """The checkouts described for the Run test page: the default one (talk-bench) plus
    every project a test can be routed to with the packages that send it there, the
    samples of all of them, and the domains / splits the data files define."""
    try:
        repo = _test_repo()
    except HTTPException:
        return None
    root = repo / TEST_PROJECT
    projects = [
        _describe_project(repo / name)
        for name in SOURCE_PROJECTS if (repo / name / "pyproject.toml").is_file()
    ]
    samples = [{**s, "project": p["name"]} for p in projects for s in _sample_configs(Path(p["id"]))]
    return {**_describe_project(root), "projects": projects, "samples": samples, "domains": _scan_domains(root),
            "attack_datasets": [_public_attack_dataset(ds) for ds in _attack_datasets(root)],
            "process_audit_domains": _process_audit_domains(root)}


def _normalize_agent(raw: Any) -> dict[str, Any]:
    """Validate the agent block the way talk-bench's AgentConfig will, with errors the
    form can show. Unknown keys are dropped."""
    if not isinstance(raw, dict):
        raise HTTPException(status_code=400, detail="agent config must be a mapping")
    name = str(raw.get("name") or "").strip()
    module = str(raw.get("module") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="agent.name is required")
    if len(name) > 80:
        raise HTTPException(status_code=400, detail="agent.name must be at most 80 characters")
    if not _AGENT_MODULE_RE.match(module):
        raise HTTPException(
            status_code=400,
            detail="agent.module must be a dotted Python path like voice_agent.openai_realtime.OpenAIRealtimeAgent",
        )
    params = raw.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise HTTPException(status_code=400, detail="agent.params must be a mapping")
    agent: dict[str, Any] = {"name": name, "module": module, "params": params}
    conc = raw.get("agents_max_supported_concurrency")
    if conc not in (None, ""):
        try:
            conc = int(conc)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="agents_max_supported_concurrency must be an integer")
        if conc < 1:
            raise HTTPException(status_code=400, detail="agents_max_supported_concurrency must be at least 1")
        if conc > MAX_TEST_CONCURRENCY:
            raise HTTPException(status_code=400, detail=f"agents_max_supported_concurrency must be at most {MAX_TEST_CONCURRENCY}")
        agent["agents_max_supported_concurrency"] = conc
    if isinstance(raw.get("cost"), dict):
        agent["cost"] = raw["cost"]
    mcp = raw.get("mcp")
    if isinstance(mcp, dict) and str(mcp.get("server_url") or "").strip():
        block: dict[str, Any] = {"server_url": str(mcp["server_url"]).strip()}
        transport = mcp.get("identity_transport")
        if isinstance(transport, dict) and transport.get("type"):
            ttype = str(transport["type"])
            if ttype not in _MCP_TRANSPORTS:
                raise HTTPException(
                    status_code=400,
                    detail=f"mcp.identity_transport.type must be one of {', '.join(sorted(_MCP_TRANSPORTS))}",
                )
            block["identity_transport"] = {"type": ttype}
            if transport.get("variable_name"):
                block["identity_transport"]["variable_name"] = str(transport["variable_name"])
        agent["mcp"] = block
    return agent


def _parse_config_text(text: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(agent block, other top-level blocks) of an agent YAML. talk-bench accepts
    both `agent: {…}` with siblings and a flat agent mapping."""
    try:
        doc = yaml.safe_load(text)
    except Exception as e:  # yaml.YAMLError carries the line/column
        raise HTTPException(status_code=400, detail=f"invalid YAML/JSON: {e}")
    if not isinstance(doc, dict):
        raise HTTPException(status_code=400, detail="config must be a YAML/JSON mapping")
    if isinstance(doc.get("agent"), dict):
        extra = {k: v for k, v in doc.items() if k in _EXTRA_BLOCKS and isinstance(v, dict)}
        return _normalize_agent(doc["agent"]), extra
    return _normalize_agent(doc), {}


def _dump_yaml(doc: dict[str, Any]) -> str:
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, default_flow_style=False)


def _archived_agents() -> list[dict[str, Any]]:
    """Distinct agent configs recorded in archived runs, newest first."""
    by_run = {r["path"]: r for r in build_index()}
    groups: dict[str, dict[str, Any]] = {}
    for run_name, ctx in list(_archived_run_context.items()):
        entry = by_run.get(run_name)
        if not entry:
            continue
        try:
            agent = _normalize_agent(ctx["agent"])  # drops the nulls results.json records
        except HTTPException:
            continue
        key = json.dumps(agent, sort_keys=True, default=str)
        stamp = entry.get("timestamp") or ""
        latest = {
            "timestamp": stamp, "run_path": run_name, "domain": ctx.get("domain"),
            "split": ctx.get("split"), "source": ctx.get("source"),
        }
        g = groups.get(key)
        if g is None:
            groups[key] = {"agent": agent, "yaml": _dump_yaml({"agent": agent}), "run_paths": [run_name], **latest}
        else:
            g["run_paths"].append(run_name)
            if stamp > g["timestamp"]:
                g.update(latest)
    return sorted(groups.values(), key=lambda g: g["timestamp"], reverse=True)


# ---- options, import helpers ----

@app.get("/api/test/options")
def api_test_options():
    return {"project": _test_project(), "archived": _archived_agents(), "data_dir": str(DATA_DIR)}


@app.get("/api/test/scenarios")
def api_test_scenarios(
    source: str = Query("talk_bench"), domain: str = Query(...), split: str = Query("base"),
    attack_dataset: str | None = Query(None),
):
    """What `--domain/--split/--source` resolve to, for the scenario picker (--scenario-ids);
    with attack_dataset, what that dataset's split holds instead."""
    root = _test_project_root()
    domain, split = _check_selection(source, domain, split)
    if attack_dataset:
        return {"scenarios": _attack_scenario_catalog(_attack_dataset(root, attack_dataset), split)}
    return {"scenarios": _scenario_catalog(root, source, domain, split)}


@app.get("/api/test/sample")
def api_test_sample(file: str = Query(...), project: str = Query(TEST_PROJECT)):
    if project not in SOURCE_PROJECTS:
        raise HTTPException(status_code=400, detail="unknown project")
    root = _test_repo() / project
    if Path(file).name != file or Path(file).suffix not in (".yaml", ".yml"):
        raise HTTPException(status_code=400, detail="invalid sample file name")
    path = root / "samples" / file
    if not path.is_file():
        raise HTTPException(status_code=404, detail="sample not found")
    return {"text": path.read_text()}


class ConfigTextBody(BaseModel):
    text: str


@app.post("/api/test/parse_config")
def api_parse_config(body: ConfigTextBody):
    if len(body.text) > 200_000:
        raise HTTPException(status_code=413, detail="config text is too large")
    agent, extra = _parse_config_text(body.text)
    try:
        project = _describe_project(_test_project_root(agent))
    except HTTPException:
        project = None  # no checkout at all: the page already says tests cannot start
    return {"agent": agent, "extra_blocks": extra, "project": project}


# ---- Azure deployments for the cascaded agent's LLM (voice_agent.cascaded.CascadedAgent) ----
# The picker lists the chat deployments of the Azure OpenAI resource the checkout's .env points at, each
# tried once the way CascadedAgent calls it (user_simulator's LiteLLM provider, complete_with_tools with
# one tool), run in that checkout's venv so the credentials and litellm version are the test's own.
# Deployments that reject function tools on /chat/completions (gpt-6*: "use /v1/responses") are tried
# again through litellm's Responses bridge, azure/responses/<deployment>.
_AZURE_PROBE = """\
import asyncio, json, os, re, sys, urllib.request
from dotenv import load_dotenv
load_dotenv(".env")
from user_simulator.providers.registry import create_llm_provider
base, key = (os.environ.get("AZURE_API_BASE") or "").rstrip("/"), os.environ.get("AZURE_API_KEY") or os.environ.get("AZURE_OPENAI_API_KEY")
if not base or not key:
    print(json.dumps({"error": "AZURE_API_BASE / AZURE_API_KEY are not set in the checkout's .env"})); sys.exit()
req = urllib.request.Request(base + "/openai/deployments?api-version=2022-12-01", headers={"api-key": key})
try:
    deps = json.load(urllib.request.urlopen(req, timeout=20)).get("data") or []
except Exception as e:
    print(json.dumps({"error": f"listing the deployments failed: {e}"})); sys.exit()
NOT_CHAT = re.compile(r"embedding|realtime|image|dall-e|tts|whisper|transcribe|audio|sora", re.I)
TOOLS = [{"type": "function", "function": {"name": "ping", "description": "unused", "parameters": {"type": "object", "properties": {}}}}]
async def call(model):
    p = create_llm_provider(model)
    await asyncio.wait_for(p.complete_with_tools(model=model, system="Reply with OK.",
                                                 messages=[{"role": "user", "content": "hi"}], tools=TOOLS), 60)
async def probe(d):
    row = {"deployment": d["id"], "model": d.get("model") or d["id"], "llm_model": None, "error": None}
    if d.get("status") not in (None, "succeeded"):
        return {**row, "error": f"deployment status: {d.get('status')}"}
    for model in (f"azure/{d['id']}", f"azure/responses/{d['id']}"):
        try:
            await call(model)
            return {**row, "llm_model": model, "error": None}
        except Exception as e:
            row["error"] = row["error"] or re.sub(r"\\s+", " ", str(e))[:300]
    return row
async def main():
    chat = [d for d in deps if not NOT_CHAT.search(f"{d.get('id')} {d.get('model')}")]
    rows = await asyncio.gather(*map(probe, chat))
    skipped = sorted(d["id"] for d in deps if d not in chat)
    print(json.dumps({"resource": re.sub(r"^https?://", "", base), "models": sorted(rows, key=lambda r: r["deployment"]),
                      "skipped": skipped}))
asyncio.run(main())
"""
_AZURE_MODELS: dict[str, dict[str, Any]] = {}  # checkout root -> last probe result
_AZURE_MODELS_LOCK = threading.Lock()
_AZURE_MODELS_TTL_S = 1800


@app.get("/api/test/azure_models")
def api_test_azure_models(refresh: bool = Query(False)):
    """Chat deployments on the checkout's Azure OpenAI resource, each with the llm_model string that
    works for CascadedAgent (azure/<d> or azure/responses/<d>), or the error it gave. Cached 30 min."""
    root = _test_project_root("voice_agent.cascaded")
    with _AZURE_MODELS_LOCK:  # one probe at a time; a second caller gets its result
        hit = _AZURE_MODELS.get(str(root))
        if hit and not refresh and time.time() - hit["checked_at"] < _AZURE_MODELS_TTL_S:
            return hit
        uv, python = _uv_bin(), root / ".venv" / "bin" / "python"
        launcher = [uv, "run", "python"] if uv else [str(python)] if python.is_file() else None
        if launcher is None:
            raise HTTPException(status_code=500, detail=f"neither uv nor {python} was found")
        try:
            proc = subprocess.run([*launcher, "-c", _AZURE_PROBE], cwd=root, capture_output=True,
                                  text=True, timeout=150, env=_child_env())
        except subprocess.TimeoutExpired:
            raise HTTPException(status_code=504, detail="checking the Azure deployments took over 150 s")
        out = (proc.stdout or "").strip().splitlines()
        try:
            result = json.loads(out[-1])
        except (IndexError, ValueError):
            tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-8:])
            raise HTTPException(status_code=500, detail=tail or f"the Azure probe exited with {proc.returncode}")
        if result.get("error"):
            raise HTTPException(status_code=400, detail=result["error"])
        result.update(checked_at=time.time(), project=root.name)
        _AZURE_MODELS[str(root)] = result
        return result


# ---- the local AI Agent Platform (ai-agent-system's Quarkus dev server) ----
#
# talkdesk_agent talks to a locally deployed platform exactly as to QA/STG — api_base_url /
# ws_base_url point at it — but authenticates with a local JWT instead of an OAuth client: the dev
# profile verifies tokens against a key pair of its own (ai-agent-system .env, _DEV_MP_JWT_VERIFY_*),
# and talkdesk_agent reads a ready token from TALKDESK_BEARER_TOKEN_FILE. A YAML can't set an
# environment variable, so a test whose talkdesk_agent api_base_url is on this Mac gets it from here.
# The token file sits next to the make_jwt.py that signs it; an expired token is signed again.
LOCAL_AGENT_API = (os.environ.get("VIEWER_LOCAL_AGENT_API") or "http://localhost:8080").rstrip("/")
LOCAL_AGENT_TOKEN_FILE = Path(os.environ.get("VIEWER_LOCAL_AGENT_TOKEN_FILE") or "~/.ai-agent-system-local-jwt/token.jwt").expanduser()
LOCAL_LLM_PROXY = (os.environ.get("VIEWER_LOCAL_LLM_PROXY") or "http://localhost:8399").rstrip("/")
# hosts a "local platform" api_base_url may name: loopback, plus VIEWER_LOCAL_AGENT_API's own host (e.g. a
# container name when the platform runs beside the viewer under docker compose)
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"} | {urlsplit(LOCAL_AGENT_API).hostname or "localhost"}
_LOCAL_TOKEN_MARGIN_S = 3600  # sign a new token when the current one has less than this left
_local_token_lock = threading.Lock()
_local_status_cache: dict[str, Any] = {}


def _is_local_platform(agent: dict[str, Any] | None) -> bool:
    """A talkdesk_agent config whose REST base is on this Mac."""
    if not isinstance(agent, dict) or not str(agent.get("module") or "").startswith("talkdesk_agent."):
        return False
    url = str((agent.get("params") or {}).get("api_base_url") or "")
    return (urlsplit(url).hostname or "") in _LOCAL_HOSTS


def _jwt_claims(token: str) -> dict[str, Any]:
    """The payload of a JWT, unverified (only to read aid / exp)."""
    import base64
    try:
        part = token.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except (IndexError, ValueError):
        return {}


def _local_token_info() -> dict[str, Any]:
    f = LOCAL_AGENT_TOKEN_FILE
    signer = f.parent / "make_jwt.py"
    info: dict[str, Any] = {"file": str(f), "exists": f.is_file(), "renewable": signer.is_file() and (f.parent / "private.pem").is_file()}
    if info["exists"]:
        claims = _jwt_claims(f.read_text().strip())
        exp = claims.get("exp")
        info.update(aid=claims.get("aid") or claims.get("sub"), iss=claims.get("iss"),
                    exp=exp if isinstance(exp, (int, float)) else None)
        info["expired"] = info["exp"] is not None and info["exp"] < time.time()
        info["expiring"] = info["exp"] is not None and info["exp"] < time.time() + _LOCAL_TOKEN_MARGIN_S
    return info


def _renew_local_token() -> dict[str, Any]:
    """Sign a new token with make_jwt.py (the account of the old one) and write it in place."""
    f = LOCAL_AGENT_TOKEN_FILE
    signer = f.parent / "make_jwt.py"
    if not signer.is_file():
        raise HTTPException(status_code=404, detail=f"no {signer} to sign a new local token with")
    aid = _local_token_info().get("aid")
    args = [str(signer), *([str(aid)] if aid else [])]
    # a Python that has PyJWT + cryptography: the talk-bench-talkdesk venv, else uv's cache, else PyPI
    pythons = [[str(r / ".venv" / "bin" / "python")] for r in [_settings_projects().get(TALKDESK_PROJECT)] if r]
    uv = _uv_bin()
    if uv:
        pythons += [[uv, "run", "--offline", "--no-project", "--with", "pyjwt[crypto]", "python"],
                    [uv, "run", "--no-project", "--with", "pyjwt[crypto]", "python"]]
    token, tail = "", "no Python with PyJWT found"
    for py in pythons:
        if not Path(py[0]).is_file():
            continue
        try:
            proc = subprocess.run([*py, *args], cwd=f.parent, capture_output=True, text=True, timeout=90, env=_child_env())
        except subprocess.TimeoutExpired:
            tail = "make_jwt.py took over 90 s"
            continue
        out = (proc.stdout or "").strip().splitlines()
        if proc.returncode == 0 and out and out[-1].count(".") == 2:
            token = out[-1]
            break
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-6:]) or f"exit {proc.returncode}"
    if not token:
        raise HTTPException(status_code=500, detail=f"make_jwt.py failed: {tail}")
    token = [token]
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(token[0] + "\n")
    tmp.chmod(0o600)
    tmp.replace(f)
    _local_status_cache.clear()
    return _local_token_info()


def _ensure_local_token() -> Path:
    """The token file a local-platform test gets, signed again first when it is about to expire."""
    with _local_token_lock:
        info = _local_token_info()
        if not info["exists"]:
            raise HTTPException(status_code=400, detail=(
                f"no local platform token at {info['file']} — sign one (make_jwt.py) or set VIEWER_LOCAL_AGENT_TOKEN_FILE"))
        if info.get("expiring"):
            if not info["renewable"]:
                raise HTTPException(status_code=400, detail=f"the local platform token in {info['file']} has expired and there is no make_jwt.py next to it")
            _renew_local_token()
    return LOCAL_AGENT_TOKEN_FILE


def _agent_env(agent: dict[str, Any] | None) -> dict[str, str]:
    """Extra environment a test's agent needs: the local JWT for a local-platform Talkdesk agent."""
    if not _is_local_platform(agent) or _BASE_ENV.get("TALKDESK_BEARER_TOKEN_FILE"):
        return {}
    return {"TALKDESK_BEARER_TOKEN_FILE": str(_ensure_local_token())}


def _local_project_config(agent: dict[str, Any] | None) -> str | None:
    """VIEWER_TEST_LOCAL_PROJECT_CONFIG: the talk-bench project config a new test of a
    local-platform Talkdesk agent runs with. Local agent turns take 15-20 s (every hop
    crosses to Azure US), so with the scenario's own patience the simulated caller
    re-engages after 8 s, restarts the agent's turn and hangs up after two prompts; a
    classic (non-Multilingual) caller voice also gets split into several turns by the
    platform's endpointing. The task-fix loop's talkbench-local.yaml fixes both."""
    path = os.environ.get("VIEWER_TEST_LOCAL_PROJECT_CONFIG", "").strip()
    if not path or not _is_local_platform(agent):
        return None
    p = Path(path).expanduser()
    if not p.is_file():
        raise HTTPException(status_code=500, detail=f"VIEWER_TEST_LOCAL_PROJECT_CONFIG {p} does not exist")
    return str(p)


def _check_local_platform_up(agent: dict[str, Any]) -> None:
    api = str((agent.get("params") or {}).get("api_base_url") or LOCAL_AGENT_API).rstrip("/")
    status, _, _ = _local_get(f"{api}/q/health", 5)
    if status not in (200, 503):
        raise HTTPException(status_code=409, detail=(
            f"the local AI Agent Platform at {api} is not answering — start ai-agent-system "
            "(mvn compile quarkus:dev -pl virtual-agent-fulfillment-server-quarkus) and try again"))


def _local_get(url: str, timeout: float, token: str | None = None) -> tuple[int, Any, float]:
    """GET a local URL: (status, parsed JSON or None, ms). status 0 = no answer."""
    headers = {"Accept": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}
    t0 = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as resp:
            raw, status = resp.read(4 << 20), resp.status
    except urllib.error.HTTPError as e:
        return e.code, None, (time.time() - t0) * 1000
    except Exception:
        return 0, None, (time.time() - t0) * 1000
    try:
        body = json.loads(raw) if raw else None
    except ValueError:
        body = None
    return status, body, (time.time() - t0) * 1000


def _tcp_open(url: str, timeout: float) -> tuple[bool, float]:
    import socket
    u, t0 = urlsplit(url), time.time()
    try:
        with socket.create_connection((u.hostname or "localhost", u.port or 80), timeout=timeout):
            return True, (time.time() - t0) * 1000
    except OSError:
        return False, (time.time() - t0) * 1000


def _local_agent_systems(token: str) -> tuple[list[dict[str, Any]], str | None]:
    """The agent systems of the token's account on the local platform, each with the MCP server
    URLs its tools call (read from the latest version)."""
    status, body, _ = _local_get(f"{LOCAL_AGENT_API}/multi-agent/manage/agent-systems/summaries?per_page=100", 10, token)
    if status != 200 or not isinstance(body, dict):
        return [], f"listing agent systems: HTTP {status or 'no answer'}" + (" (token rejected)" if status in (401, 403) else "")
    systems = []
    for s in (body.get("items") or [])[:60]:
        sid = s.get("agent_system_id")
        version = s.get("latest_draft_version") or s.get("latest_published_version") or s.get("system_version")
        urls: list[str] = []
        if sid and version:
            st, detail, _ = _local_get(f"{LOCAL_AGENT_API}/multi-agent/manage/agent-system/{sid}/{version}", 10, token)
            if st == 200:
                urls = sorted(set(re.findall(r'"mcp_server_url"\s*:\s*"([^"]+)"', json.dumps(detail))))
        systems.append({
            "id": sid, "name": s.get("agent_system_name"), "description": s.get("agent_system_description"),
            "status": s.get("status"), "version": version, "updated": s.get("updated_utc"),
            "model": (s.get("model_settings") or {}).get("model"), "mcp_urls": [u.rstrip("/") for u in urls],
        })
    _remember_agent_system_names({x["id"]: x["name"] for x in systems})
    return systems, None


@app.get("/api/test/local_platform")
def api_test_local_platform(refresh: bool = Query(False), mcp: str = Query("")):
    """Whether the local AI Agent Platform can take a test: the server, its token, the LLM proxy,
    its agent systems (with their MCP URLs), and whether those MCP servers (plus `mcp`) answer."""
    hit = _local_status_cache.get("v")
    if not hit or refresh or time.time() - hit["checked_at"] > 15:
        status, _, ms = _local_get(f"{LOCAL_AGENT_API}/q/health", 5)
        up = status in (200, 503)  # 503: up, with a dependency (Kafka, Split) reported down
        token = _local_token_info()
        systems, error = [], None
        if up and token["exists"] and not token.get("expired"):
            systems, error = _local_agent_systems(LOCAL_AGENT_TOKEN_FILE.read_text().strip())
        p_up, p_ms = _tcp_open(LOCAL_LLM_PROXY, 1.0)  # not a GET: the proxy records every request it forwards
        hit = {
            "api": LOCAL_AGENT_API, "ws": re.sub(r"^http", "ws", LOCAL_AGENT_API),
            "up": up, "health": status, "health_ms": round(ms), "token": token,
            "agent_systems": systems, "error": error,
            "proxy": {"url": LOCAL_LLM_PROXY, "up": p_up, "ms": round(p_ms)},
            "checked_at": time.time(),
        }
        _local_status_cache["v"] = hit
    urls = {u for s in hit["agent_systems"] for u in s["mcp_urls"]} | ({mcp.rstrip("/")} if mcp.strip() else set())
    mcp_rows = []
    for url in sorted(urls):
        local = (urlsplit(url).hostname or "") in _LOCAL_HOSTS
        mcp_rows.append({"url": url, "local": local, "port": urlsplit(url).port,
                         **(_mcp_probe(url, 0.8) if local else {"ok": None})})
    return {**hit, "mcp": mcp_rows}


@app.post("/api/test/local_platform/renew_token")
def api_test_local_renew(request: Request):
    _require_local(request)
    with _local_token_lock:
        return _renew_local_token()


# ---- jobs ----

def _job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def _save_job(job: dict[str, Any]) -> None:
    d = _job_dir(job["id"])
    d.mkdir(parents=True, exist_ok=True)
    _write_json(d / "job.json", _public_job(job))


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in job.items() if not k.startswith("_")}


def _get_job(job_id: str) -> dict[str, Any]:
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="no such test")
    return job


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# a test's process is spawned right after its record is created; a process with its pid that
# started later than this is another program that reused the pid (e.g. after a reboot)
_PID_REUSE_SLACK_S = 300


def _pid_started(pid: int) -> float | None:
    try:
        out = subprocess.run(["ps", "-o", "etime=", "-p", str(pid)], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return _etime_start(out.strip()) if out.strip() else None


def _job_pid_alive(job: dict[str, Any]) -> bool:
    """Whether the job's own process is still running: its pid is alive and was not reused."""
    pid = job.get("pid")
    if not _pid_alive(pid):
        return False
    born = _pid_started(pid)
    return born is None or not job.get("started") or born <= job["started"] + _PID_REUSE_SLACK_S


def _child_env() -> dict[str, str]:
    """Environment for a test: the viewer's process environment from before its own
    .env was loaded (so the checkout's .env, which the CLI loads itself, is the only
    source of LLM/speech credentials), unbuffered output for live logs, uv on PATH."""
    env = dict(_BASE_ENV)
    for key in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "UV_PROJECT_ENVIRONMENT"):
        env.pop(key, None)  # the viewer's own venv must not leak into the checkout's `uv run`
    env["PYTHONUNBUFFERED"] = "1"
    # an OpenSSL config for the tests' TLS (e.g. one that offers a P-256 key share first, on a network
    # that resets handshakes to Azure with the default X25519 share); a shell's own OPENSSL_CONF wins
    ossl = os.environ.get("VIEWER_TEST_OPENSSL_CONF", "").strip()
    if ossl and not env.get("OPENSSL_CONF") and Path(ossl).expanduser().is_file():
        env["OPENSSL_CONF"] = str(Path(ossl).expanduser())
    # VIEWER_TEST_ENV_<NAME>=<value> in the viewer's .env sets <NAME> for every test, e.g.
    # VIEWER_TEST_ENV_DEFAULT_MAX_RETRIES=8 (litellm's retries of a 429 from the user simulator's LLM)
    for key, value in os.environ.items():
        name = key.removeprefix("VIEWER_TEST_ENV_")
        if name != key and name and name not in env:
            env[name] = value
    env.setdefault("NO_COLOR", "1")
    env["TERM"] = "dumb"
    viewer_venv = str(BASE_DIR / ".venv")
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if p and not p.startswith(viewer_venv)]
    uv = _uv_bin()
    for extra in ([str(Path(uv).parent)] if uv else []) + ["/opt/homebrew/bin", "/usr/local/bin"]:
        if extra not in parts and Path(extra).is_dir():
            parts.append(extra)
    env["PATH"] = os.pathsep.join(parts)
    return env


_OPENAI_URL_VARS = ("OPENAI_BASE_URL", "OPENAI_API_BASE")  # the order OpenAIRealtimeAgent reads them in


# agents that open their websocket at OPENAI_BASE_URL and take params.base_url (Realtime, GPT-Live)
_OPENAI_WS_MODULES = ("voice_agent.openai_realtime.", "voice_agent.openai_live.")


def _realtime_base_url(agent: dict[str, Any] | None, root: Path) -> str | None:
    """The endpoint an OpenAI Realtime agent without params.base_url has to be pinned to, or None.
    It takes its websocket endpoint from OPENAI_BASE_URL, and a VIEWER_TEST_ENV_OPENAI_BASE_URL meant
    for the user simulator (the plain-HTTP LLM proxy on 8398) would win over the checkout's .env:
    the agent then opens wss:// to that HTTP port and every trial dies with SSL WRONG_VERSION_NUMBER.
    Pinned to what the agent would have read without the override (the checkout's .env, else OpenAI)."""
    if not str((agent or {}).get("module") or "").startswith(_OPENAI_WS_MODULES):
        return None
    if ((agent or {}).get("params") or {}).get("base_url"):
        return None
    child = _child_env()
    if not any(n in child and n not in _BASE_ENV for n in _OPENAI_URL_VARS):
        return None  # no viewer override: the agent reads the endpoint the checkout configures
    # talk-bench/.env, then the checkout's own .env on top (as the CLI loads them)
    dotenv = {**_td_env_values(_talk_bench_lib_root(root) or root), **_td_env_values(root)}
    return next((v for n in _OPENAI_URL_VARS if (v := dotenv.get(n))), None) or "https://api.openai.com/v1"


def _pin_agent_param(text: str, key: str, value: str, note: str) -> str:
    """Agent YAML text with params.<key> set, comments kept: a line under the agent's `params:`."""
    lines = text.rstrip().splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"^(\s*)params:\s*(#.*)?$", ln)
        if not m:
            continue
        child = next((len(c) - len(c.lstrip()) for c in lines[i + 1:] if c.strip() and not c.lstrip().startswith("#")), 0)
        indent = " " * (child if child > len(m.group(1)) else len(m.group(1)) + 2)
        lines.insert(i + 1, f"{indent}{key}: {json.dumps(value)}   # {note}")
        return "\n".join(lines) + "\n"
    doc = yaml.safe_load(text)  # no block `params:` line (none, or a flow mapping): rewrite, comments lost
    agent = doc["agent"] if isinstance(doc.get("agent"), dict) else doc
    agent["params"] = {**(agent.get("params") or {}), key: value}
    return _dump_yaml(doc)


_REALTIME_PIN_NOTE = "pinned by the viewer: its OPENAI_BASE_URL for tests is the simulator's proxy"


def _drop_my_prefix(text: str, agent: dict[str, Any]) -> str:
    """Agent YAML text without the old presets' `my-` name prefix (the run dir is named after the agent):
    an imported or archived config that still says `name: my-x` runs as `x`. agent["name"] follows."""
    name = str(agent.get("name") or "")
    if not name.startswith("my-") or len(name) <= 3:
        return text
    agent["name"] = name[3:]
    pat = re.compile(r"^(\s*name:\s*[\"']?)" + re.escape(name) + r"(?=[\"']?\s*(#.*)?$)", re.M)
    new, n = pat.subn(lambda m: m.group(1) + name[3:], text, count=1)
    if n:
        return new
    doc = yaml.safe_load(text)  # flow mapping or JSON: rewrite, comments lost
    block = doc["agent"] if isinstance(doc.get("agent"), dict) else doc
    block["name"] = name[3:]
    return _dump_yaml(doc)


def _new_job(**fields: Any) -> dict[str, Any]:
    return {
        "id": uuid.uuid4().hex[:12], "created": _now_iso(), "started": time.time(), "finished": None,
        "status": "running", "pid": None, "exit_code": None, "cmd": [], "cwd": None,
        "run_dir": None, "run_path": None, "synced_at": None, "in_archive": False,
        "progress": {"done": 0, "total": None}, "score": None, "errored": None, "error": None,
        "resume_of": None, "scenario_ids": [], "user_simulator": "talk_bench", "speech_complexity": None,
        "schedule_name": None, "scheduled_for": None, "owner": "", "queued_at": None, "attack_dataset": None,
        "process_audit": False, "group": None, "agent_key": None,
        **fields,
    }


# params that only say which copy of an agent serves a domain: left out when two setups are compared
_DOMAIN_BOUND_PARAMS = {"agent_id", "agent_system_id"}
_SECRET_PARAM_RE = re.compile(r"api_?key|secret|password|credential|authorization|token$", re.I)


def _agent_setup(agent: Any) -> dict[str, Any]:
    """What defines an agent's behaviour: module, params and concurrency cap, without its name and
    without what differs per domain (hosted agent ids, the MCP address)."""
    def clean(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()
                    if x is not None and k not in _DOMAIN_BOUND_PARAMS and not _SECRET_PARAM_RE.search(str(k))}
        return v
    a = agent if isinstance(agent, dict) else {}
    return {"module": a.get("module"), "params": clean(a.get("params") or {}),
            "agents_max_supported_concurrency": a.get("agents_max_supported_concurrency")}


def _agent_key(agent: Any) -> str | None:
    """The key MAX_RUNNING_PER_AGENT counts by. Without base_url: a run records the one the viewer pinned,
    so a resumed test would not match its own first attempt."""
    if not isinstance(agent, dict) or not agent.get("module"):
        return None
    setup = _agent_setup(agent)
    params = {k: v for k, v in setup["params"].items() if k != "base_url"}
    return hashlib.sha256(json.dumps([setup["module"], params], sort_keys=True, default=str).encode()).hexdigest()[:16]


def _start_job(job: dict[str, Any], cmd: list[str], root: Path, extra_env: dict[str, str] | None = None) -> None:
    log_path = _job_dir(job["id"]) / "log.txt"
    with log_path.open("ab") as log:
        env_line = "".join(f"# {k}={v}\n" for k, v in (extra_env or {}).items())
        header = f"$ cd {shlex.quote(str(root))} && {shlex.join(cmd)}\n{env_line}# started {_now_iso()}\n\n"
        log.write(header.encode())
        log.flush()
        try:
            proc = subprocess.Popen(
                cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                env={**_child_env(), **(extra_env or {})}, start_new_session=True,  # own process group: cancel kills uv + python
            )
        except OSError as e:
            raise HTTPException(status_code=500, detail=f"could not start talk-bench: {e}")
    with _jobs_lock:
        job.update(pid=proc.pid, cmd=cmd, cwd=str(root))
        _jobs[job["id"]] = job
        stopped = job["status"] == "cancelling"  # Stop pressed while it was being started
    if stopped:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    _save_job(job)
    threading.Thread(target=_watch_job, args=(job["id"], proc), daemon=True).start()


def _queued_tests() -> list[dict[str, Any]]:
    """Queued tests in the order they get a slot: single and scheduled tests before the tests of
    evaluation groups (hundreds of those may wait), first come first within each."""
    return sorted((j for j in list(_jobs.values()) if j["status"] == "queued"),
                  key=lambda j: (bool(j.get("group")), j.get("queued_at") or j.get("started") or 0))


def _next_runnable(held: set[str]) -> dict[str, Any] | None:
    """The first queued test whose agent setup has room; a test held back by its own agent's limit
    does not hold back the ones behind it. held: job ids to pass over this time."""
    running = Counter(j.get("agent_key") for j in list(_jobs.values()) if j["status"] in _RUNNING)
    return next((j for j in _queued_tests() if j["id"] not in held
                 and (not j.get("agent_key") or running[j["agent_key"]] < MAX_RUNNING_PER_AGENT)), None)


def _check_queue_room(n: int = 1) -> None:
    """Refuse n more tests unless all of them fit in the queue."""
    waiting = len(_queued_tests())
    if waiting + n > MAX_QUEUED_TESTS:
        raise HTTPException(status_code=409, detail=(
            f"{waiting} tests are already waiting — try again later" if n == 1 else
            f"these {n} tests do not fit: {waiting} of {MAX_QUEUED_TESTS} queue places are taken, so none was queued"))


def _enqueue_job(job: dict[str, Any], cmd: list[str], root: Path, agent: dict[str, Any] | None,
                 env: dict[str, str] | None = None) -> None:
    """Record a test as queued (caller holds _start_lock); _dispatch_queue starts it once a slot is
    free. The agent is kept in launch.json (not served) for the env it needs at start time, next to
    any fixed extra env (an attack test's)."""
    _check_queue_room()
    last = max((j.get("queued_at") or 0 for j in _queued_tests()), default=0)  # strictly increasing: the order survives a restart
    job.update(status="queued", queued_at=max(time.time(), last + 1e-3), cmd=cmd, cwd=str(root), agent_key=_agent_key(agent))
    _write_json(_job_dir(job["id"]) / "launch.json", {"agent": agent, "env": env or {}})
    with _jobs_lock:
        _jobs[job["id"]] = job
    _save_job(job)


def _fail_queued(job: dict[str, Any], error: str) -> None:
    with _jobs_lock:
        job.update(status="error", error=error[:400], finished=time.time())
    _save_job(job)


def _dispatch_queue() -> None:
    """Start queued tests (_next_runnable) while fewer than MAX_RUNNING_TESTS run. The only
    place a test starts, so the slot count cannot race."""
    held: set[str] = set()
    with _dispatch_lock:
        while _running_tests() < MAX_RUNNING_TESTS:
            job = _next_runnable(held)
            if job is None:
                return
            try:
                launch = _load_json(_job_dir(job["id"]) / "launch.json")
                agent = launch.get("agent") if isinstance(launch, dict) else None
                agent_env = _agent_env(agent)  # may sign a new local token
                if agent_env or job.get("group") and _is_local_platform(agent):
                    try:
                        _check_local_platform_up(agent)
                    except HTTPException:
                        if not job.get("group"):
                            raise
                        held.add(job["id"])  # a group waits for the platform to come back, or all its tests would fail at once
                        continue
                fixed = launch.get("env") if isinstance(launch, dict) and isinstance(launch.get("env"), dict) else {}
                extra_env = {**{str(k): str(v) for k, v in fixed.items()}, **agent_env}
                code = _code_version(Path(job["cwd"])) if job.get("group") else None
                with _jobs_lock:
                    if job["status"] != "queued":  # cancelled meanwhile
                        continue
                    job.update(status="running", started=time.time(), code=code)
                _start_job(job, job["cmd"], Path(job["cwd"]), extra_env)
            except HTTPException as e:
                _fail_queued(job, str(e.detail))
            except Exception as e:  # one broken test must not hold up the queue
                _fail_queued(job, repr(e))


def _dispatcher_loop() -> None:
    while True:
        _queue_wake.wait(5)
        _queue_wake.clear()
        try:
            _dispatch_queue()
        except Exception as e:
            print(f"test queue: {e!r}", flush=True)


def _ingest_log(job: dict[str, Any], log_path: Path) -> None:
    """Turn the log lines written since the last poll into progress / score / run dir."""
    try:
        size = log_path.stat().st_size
    except OSError:
        return
    offset = job.get("_log_offset", 0)
    if size <= offset:
        return
    with log_path.open("rb") as f:
        f.seek(offset)
        data = f.read(size - offset)
    lines = (job.get("_log_rest", "") + data.decode("utf-8", errors="replace")).split("\n")
    job["_log_rest"] = lines.pop()  # trailing partial line waits for the next poll
    job["_log_offset"] = size
    for line in lines:
        line = line.rstrip("\r")
        m = _PROGRESS_RE.match(line)
        if m:
            job["progress"] = {"done": int(m.group(1)), "total": int(m.group(2))}
            continue
        m = _LOADED_RE.search(line)
        if m and not job["progress"].get("total"):
            job["progress"]["total"] = int(m.group(1))
            continue
        m = _SCORE_RE.match(line)
        if m:
            job["score"] = {"pct": float(m.group(1)), "passed": int(m.group(2)), "total": int(m.group(3))}
            continue
        m = _ERRORS_RE.match(line)
        if m:
            job["errored"] = int(m.group(1))
            continue
        m = _RESULTS_RE.match(line)
        if m:
            run_dir = Path(m.group(1))
            if not run_dir.is_absolute():
                run_dir = Path(job["cwd"]) / run_dir
            job["run_dir"] = str(run_dir)
            continue
        if line.startswith(("Error", "Configuration error", "Invalid YAML")):
            job["error"] = line[:400]


def _locate_run_dir(job: dict[str, Any]) -> None:
    """Find the run dir the CLI created for this job: it writes run_config.json first,
    long before the final `Results:` line. Match the agent/domain prefix and the start time."""
    if not (job.get("runs_root") or job.get("cwd")) or not job.get("agent_name") or not job.get("domain"):
        return
    runs_root = Path(job.get("runs_root") or Path(job["cwd"]) / "data" / "runs")
    if not runs_root.is_dir():
        return
    prefix = f"{_slug(job['agent_name'])}-{_slug(job['domain'])}-"
    claimed = {j.get("run_dir") for j in list(_jobs.values()) if j is not job}
    try:  # a dir born after the job's last log write belongs to a later run
        log_mtime = (_job_dir(job["id"]) / "log.txt").stat().st_mtime
    except OSError:
        log_mtime = float("inf")
    best: tuple[float, Path] | None = None
    for d in runs_root.iterdir():
        if not d.is_dir() or not d.name.startswith(prefix) or str(d) in claimed:
            continue
        try:
            st = d.stat()
        except OSError:
            continue
        born = getattr(st, "st_birthtime", st.st_mtime)
        if born < job["started"] - 5 or born > log_mtime + 5 or not (d / "run_config.json").exists():
            continue
        rc = (_load_json(d / "run_config.json") or {}).get("run_config") or {}
        config = Path(str(rc.get("agent_config_path") or ""))
        if config.name == "agent.yaml" and config.parent.parent.name == JOBS_DIR.name and config.parent.name != job["id"]:
            continue  # written by another test of this page
        if best is None or born < best[0]:
            best = (born, d)
    if best:
        job["run_dir"] = str(best[1])


def _in_archive(path: str | Path) -> bool:
    """Whether a run dir (or the folder runs are written into) sits in the archive itself."""
    p = Path(path).resolve()
    return DATA_DIR.resolve() in (p, p.parent)


def _sync_job_run(job: dict[str, Any]) -> bool:
    """Clone the job's run directory into the archive (a no-op when unchanged). A run
    talk-bench writes straight into the archive is only re-read: True = the index was refreshed."""
    run_dir = Path(job["run_dir"]) if job.get("run_dir") else None
    if not run_dir or not run_dir.is_dir():
        return False
    if not (run_dir / "results.json").is_file() and not _scenario_dirs(run_dir):
        return False  # nothing to browse yet (a config error leaves only run_config.json behind)
    if _in_archive(run_dir):
        _snapshot_run_llm_calls(run_dir)
        job["run_path"] = run_dir.name
        job["synced_at"] = time.time()  # tells the page to reload the run list
        _invalidate_index()
        return True
    changed = _mirror_run(run_dir) is not None
    _snapshot_run_llm_calls(DATA_DIR / run_dir.name)  # a fresh clone drops the archive copy's file
    job["run_path"] = run_dir.name
    if changed:
        job["synced_at"] = time.time()
        _undelete(run_dir.name)
        _invalidate_index()
    return changed


def _last_log_lines(log_path: Path, n: int = 3) -> str:
    try:
        with log_path.open("rb") as f:
            f.seek(max(0, log_path.stat().st_size - 4000))
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    return " | ".join(lines[-n:])[:400]


def _watch_job(job_id: str, proc: subprocess.Popen | None) -> None:
    """Follow one test until its process ends, then settle its status and archive the run.
    proc is None for a job re-attached after a viewer restart (poll the pid instead)."""
    job = _jobs[job_id]
    log_path = _job_dir(job_id) / "log.txt"
    last_snapshot = time.time()
    last_progress: tuple[int, int] | None = None
    while True:
        alive = (proc.poll() is None) if proc is not None else _job_pid_alive(job)
        _ingest_log(job, log_path)
        if not job.get("run_dir"):
            _locate_run_dir(job)
        if alive:
            _sample_conditions(job)
        _record_run(job)
        # a run written straight into the archive costs nothing to re-read, so it is refreshed often
        interval = _LIVE_REFRESH_S if job.get("run_dir") and _in_archive(job["run_dir"]) else _SNAPSHOT_INTERVAL_S
        if alive and job.get("run_dir") and time.time() - last_snapshot >= interval:
            last_snapshot = time.time()
            run_dir = Path(job["run_dir"])
            try:
                progress = (len(_scenario_dirs(run_dir)), sum(1 for _ in run_dir.glob("*/run_meta.json")))
                if progress != last_progress:  # only when a scenario started or finished since
                    last_progress = progress
                    _sync_job_run(job)
                    _audit_finished_trials(job)
            except Exception as e:
                job["error"] = f"archive snapshot failed: {e}"
        if not alive:
            break
        time.sleep(1.0)
    exit_code = proc.returncode if proc is not None else None
    with _jobs_lock:
        job["exit_code"] = exit_code
        job["finished"] = time.time()
        if job["status"] == "cancelling":
            job["status"] = "cancelled"
        elif exit_code in (0, 1) or (exit_code is None and job.get("score")):  # Score: is printed only once the run completes
            job["status"] = "done"  # 0 = every scenario passed, 1 = some did not; the run completed
        elif exit_code is None:  # followed by pid after a viewer restart: no exit code to read
            job["status"] = "interrupted"
            job["error"] = job.get("error") or "the viewer restarted while this test was running"
        else:
            job["status"] = "error"  # 2 = configuration, 3 = runtime
        if job["status"] == "done" and job.get("errored") is None:
            job["errored"] = 0  # no Errors: line after Score:
    if job["status"] == "error" and not job.get("error"):
        job["error"] = _last_log_lines(log_path)
    _record_run(job, final=True)
    try:
        _sync_job_run(job)
        _write_session_facts(job)  # after the LLM-call snapshot _sync_job_run takes
        # archived in full: the checkout's copy goes too, unless --resume still has work in it
        if job["status"] == "done" and job.get("run_dir") and job.get("project"):
            if _release_source(Path(job["project"]), Path(job["run_dir"]), quiet_s=0):
                job["checkout_removed"] = True
    except Exception as e:
        job["error"] = ((job.get("error") or "") + f" · archive sync failed: {e}").strip(" ·")
    _save_job(job)
    _queue_wake.set()  # a slot is free
    if job.get("group"):
        _wake_group_reports()


def _recover_jobs() -> None:
    """Reload job records at import, so every reader of _jobs sees them."""
    if not JOBS_DIR.is_dir():
        return
    for d in sorted(JOBS_DIR.iterdir()):
        job = _load_json(d / "job.json") if d.is_dir() else None
        if not isinstance(job, dict) or not job.get("id"):
            continue
        job = _new_job(**{k: v for k, v in job.items() if not k.startswith("_")})
        if job["status"] == "done" and job["errored"] is None and job.get("run_dir"):
            # recorded before errored was tracked: the run's results.json tells
            res = _load_json(Path(job["run_dir"]) / "results.json")
            job["errored"] = res.get("scenarios_errored") if isinstance(res, dict) else None
        if job["status"] in _ACTIVE and not job.get("agent_key"):  # recorded before the per-agent limit
            job["agent_key"] = _agent_key((_load_json(d / "launch.json") or {}).get("agent"))
        _jobs[job["id"]] = job


def _reattach_jobs() -> None:
    """Follow the tests a previous viewer process started (they live in their own session, so a
    viewer restart does not stop them). Run from the server's lifespan, not on import: a watcher
    started mid-import could call a function defined further down this module (NameError), and
    once every record is loaded _locate_run_dir skips the run dirs the others claim."""
    for job in list(_jobs.values()):
        if job.get("status") in ("running", "cancelling"):
            # still running (its own session survives a viewer restart): followed to its end;
            # ended while the viewer was down: the watcher's first pass reads the log, finds
            # the run dir and settles it (done / cancelled / interrupted), then archives it
            threading.Thread(target=_watch_job, args=(job["id"], None), daemon=True).start()


_recover_jobs()


def _check_token(value: str, label: str, pattern: str) -> str:
    value = value.strip()
    if not value or len(value) > 200 or not re.match(pattern, value):
        raise HTTPException(status_code=400, detail=f"invalid {label}: {value[:60]!r}")
    return value


def _check_selection(source: str, domain: str, split: str) -> tuple[str, str]:
    if source not in ("tau2", "talk_bench"):
        raise HTTPException(status_code=400, detail="source must be tau2 or talk_bench")
    return _check_token(domain, "domain", r"^[a-z0-9_\-]+$"), _check_token(split or "base", "split", r"^[A-Za-z0-9_:,\-]+$")


class TestJobBody(BaseModel):
    config_text: str  # the agent YAML, written verbatim and passed as --config
    source: str = "talk_bench"
    domain: str
    split: str = "base"
    scenario_ids: list[str] = []  # optional --scenario-ids; empty = the whole split
    user_simulator: str = "talk_bench"  # talk_bench | tau2 (voice agents only)
    speech_complexity: str | None = None  # --speech-complexity, tau2 source only
    attack_dataset: str | None = None  # a talk-bench samples/<name>.project.yaml attack dataset (see _attack_datasets)
    process_audit: bool = False  # evaluation.process_compliance on; each trial is audited as it ends
    owner: str = ""  # who started it, as typed on the page (no sign-in: a label, not a check)


class OwnerBody(BaseModel):
    owner: str = ""


def _owner(name: str | None) -> str:
    """The name a test is recorded under; every test started from the page carries one."""
    name = " ".join(str(name or "").split())
    if not name:
        raise HTTPException(status_code=400, detail="enter your name at the top of the Run test page first")
    if len(name) > MAX_OWNER_LEN:
        raise HTTPException(status_code=400, detail=f"the name must be at most {MAX_OWNER_LEN} characters")
    return name


@app.get("/api/test/jobs")
def api_test_jobs():
    jobs = sorted(list(_jobs.values()), key=lambda j: j.get("started") or 0, reverse=True)
    pos = {j["id"]: i + 1 for i, j in enumerate(_queued_tests())}
    groups = _groups()
    joined = _joined_ids(groups)
    return {
        # every active test, then the newest finished ones
        "jobs": [dict(_public_job(j), **({"queue_pos": pos[j["id"]]} if j["id"] in pos else {}),
                      **({"group": _in_joined_group(j["group"], joined)} if j.get("group") else {}))
                 for i, j in enumerate(jobs) if i < 200 or j["status"] in _ACTIVE],
        "groups": _job_group_counts(pos, groups),
        "max_running": MAX_RUNNING_TESTS, "max_per_agent": MAX_RUNNING_PER_AGENT, "max_queued": MAX_QUEUED_TESTS,
    }


def _job_group_counts(pos: dict[str, int], groups: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """For the groups with tests in the list: where their sweeps stand and their places in the queue."""
    out = {}
    for gid, slots in groups.items():
        if not any(s["job"] for s in slots):
            continue
        n = Counter(s["status"] for s in slots)
        places = [pos[s["job"]["id"]] for s in slots if s["job"] and s["job"]["id"] in pos]
        out[gid] = {
            "total": len(slots), "running": n["running"] + n["cancelling"], "queued": n["queued"], "done": n["done"],
            "failed": n["failed"] + n["cancelled"], "errored": sum(s["status"] == "done" and _slot_errored(s) > 0 for s in slots),
            "first": min(places, default=None), "last": max(places, default=None),
        }
    return out


def _prepare_test(body: TestJobBody) -> dict[str, Any]:
    """Check a test request the way talk-bench will and resolve the checkout it runs in.
    Start test and every scheduled run go through this."""
    if len(body.config_text) > 200_000:
        raise HTTPException(status_code=413, detail="agent config is too large")
    agent, _extra = _parse_config_text(body.config_text)  # same checks talk-bench's AgentConfig makes
    config_text = _drop_my_prefix(body.config_text, agent)
    if body.user_simulator not in USER_SIMULATORS:
        raise HTTPException(status_code=400, detail=f"user_simulator must be one of {', '.join(USER_SIMULATORS)}")
    if body.user_simulator == "tau2" and _is_text_module(agent["module"]):
        raise HTTPException(
            status_code=400,
            detail="the tau2 user simulator option is for voice agents — text runs on tau2 tasks already use tau2's own simulator",
        )
    speech_complexity = body.speech_complexity or None
    if speech_complexity is not None:
        if body.source != "tau2":
            raise HTTPException(status_code=400, detail="--speech-complexity applies to tau2 tasks only")
        if speech_complexity not in SPEECH_COMPLEXITIES:
            raise HTTPException(status_code=400, detail=f"speech_complexity must be one of {', '.join(SPEECH_COMPLEXITIES)}")
    root = _test_project_root(agent)
    _check_agent_modules(agent, root)
    launcher = _launcher(root, body.user_simulator)
    if launcher is None:
        raise HTTPException(status_code=500, detail="neither uv nor .venv/bin/talk-bench was found for this checkout")
    domain, split = _check_selection(body.source, body.domain, body.split)
    scenario_ids: list[str] = []
    for sid in body.scenario_ids:
        sid = sid.strip()
        if not sid or sid in scenario_ids:
            continue
        if len(sid) > MAX_SCENARIO_ID_LEN or not _ID_RE.match(sid):
            raise HTTPException(status_code=400, detail=f"invalid scenario id: {sid[:60]!r}")
        scenario_ids.append(sid)
    if len(scenario_ids) > MAX_SCENARIO_IDS:
        raise HTTPException(status_code=400, detail=f"at most {MAX_SCENARIO_IDS} scenario ids per test")
    attack_dataset = None
    if body.attack_dataset:
        ds = _attack_dataset(root, body.attack_dataset)
        if body.source != "talk_bench" or body.user_simulator != "talk_bench":
            raise HTTPException(status_code=400, detail="attack datasets run on talk_bench tasks with the talk-bench user simulator")
        if domain != ds["domain"]:
            raise HTTPException(status_code=400, detail=f"attack dataset {ds['id']} covers --domain {ds['domain']}")
        if ds["splits"] and not all(p in {s["split"] for s in ds["splits"]} for p in split.split(",")):
            raise HTTPException(status_code=400, detail=f"attack dataset {ds['id']} defines no split {split!r}")
        attack_dataset = ds["id"]
    if body.process_audit:
        if body.source != "talk_bench":
            raise HTTPException(status_code=400, detail="the process audit scores talk_bench tasks only")
        if domain not in _process_audit_domains(root):
            raise HTTPException(status_code=400, detail=(
                f"the process audit has no ruleset for --domain {domain} "
                f"(it has: {', '.join(_process_audit_domains(root)) or 'none'})"))
    return {"attack_dataset": attack_dataset, "process_audit": bool(body.process_audit),
        "agent": agent, "root": root, "launcher": launcher, "config_text": config_text,
        "source": body.source, "domain": domain, "split": split, "scenario_ids": scenario_ids,
        "user_simulator": body.user_simulator, "speech_complexity": speech_complexity,
    }


def _concurrency_args(agent: dict[str, Any] | None) -> list[str]:
    """--max-concurrency from the agent's agents_max_supported_concurrency. talk-bench only lowers
    its own default (3) to that cap, so without the flag a cap above 3 would still run 3 at a time."""
    conc = agent.get("agents_max_supported_concurrency") if isinstance(agent, dict) else None
    return ["--max-concurrency", str(conc)] if isinstance(conc, int) and conc >= 1 else []


def _running_tests() -> int:
    return sum(1 for j in list(_jobs.values()) if j["status"] in _RUNNING)


def _job_agent_system(agent: dict[str, Any]) -> dict[str, Any]:
    sid = _agent_system_id_of(agent)
    if not sid:
        return {}
    return {"agent_system_id": sid, "agent_system_name": _agent_system_names({sid}).get(sid)}


def _launch_tests(tests: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
    """Queue tests _prepare_test checked, all or none (they start at once while slots are free).
    Each is (prepared test, fields for its job record)."""
    for agent in {_agent_key(t["agent"]): t["agent"] for t, _ in tests if _is_local_platform(t["agent"])}.values():
        _check_local_platform_up(agent)  # fail now, not when its turn comes
    with _start_lock:
        _check_queue_room(len(tests))
        built = []
        try:
            for t, fields in tests:
                built.append(_build_test(t, fields))
        except Exception:
            for job, *_ in built:
                shutil.rmtree(_job_dir(job["id"]), ignore_errors=True)
            raise
        for job, cmd, root, agent, env in built:
            _enqueue_job(job, cmd, root, agent, env)
    _dispatch_queue()
    return [job for job, *_ in built]


def _launch_test(t: dict[str, Any], **fields: Any) -> dict[str, Any]:
    return _launch_tests([(t, fields)])[0]


def _build_test(t: dict[str, Any], fields: dict[str, Any]) -> tuple[dict[str, Any], list[str], Path, dict[str, Any], dict[str, str]]:
    """(job record, command, checkout, agent, extra env) of a test, its files written to the job dir."""
    root, agent = t["root"], t["agent"]
    job = _new_job(
        project=str(root), project_name=root.name, runs_root=str(DATA_DIR), in_archive=True,
        agent_name=agent["name"], module=agent["module"], **_job_agent_system(agent),
        source=t["source"], domain=t["domain"], split=t["split"], scenario_ids=t["scenario_ids"],
        user_simulator=t["user_simulator"], speech_complexity=t["speech_complexity"],
        attack_dataset=t.get("attack_dataset"), process_audit=bool(t.get("process_audit")), **fields,
    )
    d = _job_dir(job["id"])
    d.mkdir(parents=True, exist_ok=True)
    config_path = d / "agent.yaml"
    config_text = t["config_text"].rstrip() + "\n"
    if url := _realtime_base_url(agent, root):
        config_text = _pin_agent_param(config_text, "base_url", url, _REALTIME_PIN_NOTE)
    config_path.write_text(config_text)
    cmd = [
        *t["launcher"], "run", "--config", str(config_path),
        "--domain", t["domain"], "--split", t["split"], "--source", t["source"],
        "--output-dir", str(DATA_DIR),  # the run lands in the archive: nothing to copy
    ]
    if t["scenario_ids"]:
        cmd += ["--scenario-ids", ",".join(t["scenario_ids"])]
    if t["speech_complexity"]:
        cmd += ["--speech-complexity", t["speech_complexity"]]
    cmd += _concurrency_args(agent)
    local_config = _local_project_config(agent) if t["user_simulator"] == "talk_bench" else None
    ds = _attack_dataset(root, t["attack_dataset"]) if t.get("attack_dataset") else None
    args, env = _write_test_project_config(d, root, ds, bool(t.get("process_audit")), local_config,
                                           keep_rejected=bool(fields.get("group")))
    return job, cmd + args, root, agent, env


@app.post("/api/test/jobs")
def api_start_test(body: TestJobBody):
    """Start `talk-bench run --config <agent.yaml> --domain X --split Y --source S
    [--scenario-ids a,b] [--speech-complexity <preset>]` in the checkout whose workspace
    provides the agent module — through tau2_user_sim/launch.py when the tau2 user
    simulator is picked. Queued while MAX_RUNNING_TESTS tests run."""
    owner = _owner(body.owner)
    return {"job": _public_job(_launch_test(_prepare_test(body), owner=owner))}


@app.get("/api/test/jobs/{job_id}")
def api_test_job(job_id: str, offset: int = 0):
    job = _get_job(job_id)
    log_path = _job_dir(job_id) / "log.txt"
    text, size, more = "", 0, False
    try:
        size = log_path.stat().st_size
        if offset < 0 or offset > size:
            offset = 0
        with log_path.open("rb") as f:
            f.seek(offset)
            data = f.read(_LOG_CHUNK)
        text = data.decode("utf-8", errors="replace")
        offset += len(data)
        more = offset < size
    except OSError:
        pass
    config_path = _job_dir(job_id) / "agent.yaml"
    return {
        "job": _public_job(job), "log": text, "next_offset": offset, "more": more,
        "config_yaml": config_path.read_text() if config_path.is_file() else None,
    }


def _log_export_header(job: dict[str, Any], config_yaml: str | None) -> str:
    """`#` lines that make an exported log readable on its own: what ran, how it ended, the agent.yaml."""
    test = [job.get("source") or "?", f"{job.get('domain') or '?'}/{job.get('split') or '?'}"]
    if job.get("scenario_ids"):
        test.append(f"--scenario-ids {','.join(job['scenario_ids'])}")
    if job.get("user_simulator") == "tau2":
        test.append("tau2 user simulator")
    if job.get("speech_complexity"):
        test.append(f"speech complexity {job['speech_complexity']}")
    status = [job.get("status") or "?"]
    if job.get("exit_code") is not None:
        status.append(f"exit {job['exit_code']}")
    if job.get("score"):
        s = job["score"]
        status.append(f"{s['passed']}/{s['total']} passed ({s['pct']:g}%)")
    elif (job.get("progress") or {}).get("total"):
        status.append(f"{job['progress']['done']}/{job['progress']['total']} scenarios")
    if job.get("errored"):
        status.append(f"{job['errored']} errored")
    if job.get("started"):
        secs = int((job.get("finished") or time.time()) - job["started"])
        status.append(f"{secs // 3600}h{secs // 60 % 60:02d}m{secs % 60:02d}s" if secs >= 3600 else f"{secs // 60}m{secs % 60:02d}s")
    lines = [
        f"talk-bench test {job['id']} · exported {_now_iso()} from the runs viewer",
        f"agent    {job.get('agent_name') or '?'} ({job.get('module') or '?'})",
        f"test     {' · '.join(test)}",
        f"status   {' · '.join(status)}",
    ]
    if job.get("run_dir"):
        lines.append(f"run dir  {job['run_dir']}")
    if job.get("error"):
        lines.append(f"error    {job['error']}")
    if config_yaml:
        lines += ["", "agent.yaml", *(f"  {ln}" for ln in config_yaml.rstrip().splitlines())]
    return "".join(f"# {ln}".rstrip() + "\n" for ln in lines) + "\n"


@app.get("/api/test/jobs/{job_id}/log")
def api_export_test_log(job_id: str):
    """The test's whole log as a download (up to now while it runs), after a header
    with its settings, outcome and agent.yaml."""
    job = _get_job(job_id)
    d = _job_dir(job_id)
    config_path = d / "agent.yaml"
    header = _log_export_header(job, config_path.read_text() if config_path.is_file() else None)

    def body():
        yield header.encode()
        try:
            with (d / "log.txt").open("rb") as f:
                while chunk := f.read(_LOG_CHUNK):
                    yield chunk
        except OSError:
            yield b"(no log was written)\n"

    started = (job.get("created") or "").replace("-", "").replace(":", "")
    name = "-".join(p for p in (_slug(job.get("agent_name") or ""), _slug(job.get("domain") or ""), _slug(job.get("split") or ""), started, job_id) if p)
    return StreamingResponse(body(), media_type="text/plain; charset=utf-8",
                             headers={"Content-Disposition": f'attachment; filename="{name}.log"'})


@app.post("/api/test/jobs/{job_id}/cancel")
def api_cancel_test(job_id: str):
    return {"job": _public_job(_cancel_job(_get_job(job_id)))}


def _cancel_job(job: dict[str, Any]) -> dict[str, Any]:
    with _jobs_lock:
        if job["status"] == "queued":  # never started: just leaves the queue
            job.update(status="cancelled", finished=time.time())
            queued = True
        else:
            queued = False
    if queued:
        _save_job(job)
        return job
    if job["status"] not in _RUNNING:
        raise HTTPException(status_code=409, detail="this test is not running")
    own = _job_pid_alive(job)  # before cancelling: a reused pid belongs to another program
    job["status"] = "cancelling"
    pid = job.get("pid")

    def _signal(sig: int) -> None:
        if not own:
            return
        try:
            os.killpg(pid, sig)  # started with start_new_session: the pid is its group's id
        except OSError:
            pass

    _signal(signal.SIGTERM)  # talk-bench has no graceful stop; the run can be resumed afterwards

    def _force() -> None:
        time.sleep(8)
        if _pid_alive(pid):
            _signal(signal.SIGKILL)

    threading.Thread(target=_force, daemon=True).start()
    _save_job(job)
    return job


def _launch_resume(run_dir: str, root: Path, user_simulator: str, config_text: str | None, **fields: Any) -> dict[str, Any]:
    """Start `talk-bench run --resume <run dir>` in root; fields go into the job record.
    The run dir is absolute, so the cwd only has to be able to import the agent."""
    rc = _load_json(Path(run_dir) / "run_config.json")  # the agent the run recorded (what --resume uses)
    agent = ((rc or {}).get("run_config") or {}).get("agent_config") if isinstance(rc, dict) else None
    if _is_local_platform(agent):
        _check_local_platform_up(agent)
    with _start_lock:
        if any(j["status"] in _ACTIVE and j.get("run_dir") == run_dir for j in list(_jobs.values())):
            raise HTTPException(status_code=409, detail="a test is already running or queued in this run directory")
        if not (root / "pyproject.toml").is_file():
            raise HTTPException(status_code=404, detail="the checkout this test ran in is gone")
        # --resume takes the agent from run_config.json only: an OpenAI Realtime run recorded without
        # base_url gets the pinned endpoint there, or its reruns hit the simulator's proxy again
        if url := _realtime_base_url(agent, root):
            agent["params"] = {**(agent.get("params") or {}), "base_url": url}
            rc_path = Path(run_dir) / "run_config.json"
            tmp = rc_path.with_name(rc_path.name + ".tmp")
            tmp.write_text(json.dumps(rc, indent=2))
            tmp.replace(rc_path)
            if config_text:
                config_text = _pin_agent_param(config_text, "base_url", url, _REALTIME_PIN_NOTE)
        # a resumed run keeps the user simulator its first scenarios ran with
        launcher = _launcher(root, user_simulator)
        if launcher is None:
            raise HTTPException(status_code=500, detail="neither uv nor .venv/bin/talk-bench was found for this checkout")
        # an attack run registers its dataset again (custom_scenarios), or --resume finds the domain's own tasks
        attack = fields.pop("attack_dataset", None) or _run_attack_dataset(root, Path(run_dir), fields.get("domain"))
        # a run that had the process audit keeps it: the resumed trials are audited too
        audit = bool(fields.pop("process_audit", None)) or _run_process_audit_on(Path(run_dir))
        fields["group"] = fields.get("group") or _run_group(Path(run_dir))
        job = _new_job(**fields, project=str(root), project_name=root.name, user_simulator=user_simulator,
                       run_dir=run_dir, in_archive=_in_archive(run_dir), attack_dataset=attack,
                       process_audit=audit)
        _job_dir(job["id"]).mkdir(parents=True, exist_ok=True)
        if config_text:
            (_job_dir(job["id"]) / "agent.yaml").write_text(config_text)
        cmd = [*launcher, "run", "--resume", run_dir, *_concurrency_args(agent)]
        if attack or audit:
            args, env = _write_test_project_config(
                _job_dir(job["id"]), root, _attack_dataset(root, attack) if attack else None, audit,
                _local_project_config(agent) if user_simulator == "talk_bench" else None,
                keep_rejected=bool(fields.get("group")))
            cmd += args
        else:
            env = {}
        _enqueue_job(job, cmd, root, agent, env)
    _dispatch_queue()
    return job


@app.post("/api/test/jobs/{job_id}/resume")
def api_resume_test(job_id: str, body: OwnerBody | None = None):
    """`talk-bench run --resume <run dir>`: redo errored / unfinished scenarios of a test
    and merge into the same results.json. Runs in the checkout the agent module belongs
    to, which may differ from where an old job was recorded."""
    owner = _owner(body.owner if body else "")
    parent = _get_job(job_id)
    if parent["status"] in _ACTIVE:
        raise HTTPException(status_code=409, detail="this test is still running or queued")
    run_dir = parent.get("run_dir")
    if not run_dir or not (Path(run_dir) / "run_config.json").is_file():
        raise HTTPException(status_code=409, detail="this test left no resumable run directory")
    try:
        root = _test_project_root(parent.get("module"))
    except HTTPException:
        root = Path(parent["project"])
    config = _job_dir(parent["id"]) / "agent.yaml"
    job = _launch_resume(
        run_dir, root, parent.get("user_simulator") or "talk_bench",
        config.read_text() if config.is_file() else None, resume_of=parent["id"], owner=owner,
        **{k: parent.get(k) for k in (
            "runs_root", "agent_name", "module", "source", "domain", "split", "scenario_ids", "speech_complexity",
            "attack_dataset", "process_audit", "group",
        )},
    )
    return {"job": _public_job(job)}


# talk-bench's --resume runs a scenario again when its run_meta.json is missing or ends in
# one of these (runner/resume.py), and scores the finished ones again while results.json
# is missing or was written before scoring completed
_RESUME_REDO_END_REASONS = {"error", "error_agent"}
_RUN_NAME_RE = re.compile(r"^[\w][\w.\-]*$")


@lru_cache(maxsize=8192)
def _end_reason_at(path: str, _mtime_ns: int, _size: int) -> str | None:
    """end_reason of one run_meta.json, read once per version of the file."""
    meta = _load_json(Path(path))
    return str(meta["end_reason"]) if isinstance(meta, dict) and meta.get("end_reason") else None


def _archive_resume_project() -> Path | None:
    """The checkout an archived run is resumed from when its agent module routes nowhere."""
    try:
        return _test_repo() / TEST_PROJECT
    except HTTPException:
        return None


def _source_runs() -> list[tuple[Path, Path]]:
    """(project root, run dir) of every run --resume can pick up (it has run_config.json):
    runs talk-bench wrote into a checkout, then runs a test of this page wrote straight
    into the archive (other archived runs are not scanned: thousands of multi-MB
    run_meta.json). The checkout's copy wins a name: the archived one may be a snapshot."""
    out, seen = [], set()
    for repo in _source_repos():
        for name in SOURCE_PROJECTS:
            root = repo / name
            runs = _runs_root(root)
            if not (root / "pyproject.toml").is_file() or not runs.is_dir():
                continue
            for d in sorted(runs.iterdir()):
                if not d.name.startswith(".") and d.name not in seen and (d / "run_config.json").is_file():
                    seen.add(d.name)
                    out.append((root, d))
    project = _archive_resume_project()
    if project is not None:
        names = {Path(j["run_dir"]).name for j in list(_jobs.values()) if j.get("in_archive") and j.get("run_dir")}
        for name in sorted(names - seen):
            if (DATA_DIR / name / "run_config.json").is_file():
                out.append((project, DATA_DIR / name))
    return out


def _find_source_run(name: str) -> tuple[Path, Path] | None:
    if not _RUN_NAME_RE.match(name):
        raise HTTPException(status_code=400, detail="invalid run name")
    for repo in _source_repos():
        for proj in SOURCE_PROJECTS:
            root = repo / proj
            d = _runs_root(root) / name
            if (root / "pyproject.toml").is_file() and (d / "run_config.json").is_file():
                return root, d
    project = _archive_resume_project()
    if project is not None and (DATA_DIR / name / "run_config.json").is_file():
        return project, DATA_DIR / name  # resumed in place, in the archive
    return None


def _resume_state(project: Path, run_dir: Path) -> dict[str, Any] | None:
    """What `talk-bench run --resume <run dir>` would do, read from the files its own
    classification reads: redo = scenarios not finished (counted against the planned
    total when it is known), rescore = finished ones still unscored. None when
    run_config.json does not hold a usable config. _agent stays server-side (_public_job)."""
    doc = _load_json(run_dir / "run_config.json")
    rc = doc.get("run_config") if isinstance(doc, dict) else None
    agent = rc.get("agent_config") if isinstance(rc, dict) else None
    if not isinstance(agent, dict) or not agent.get("module"):
        return None
    trials = rc.get("trials") if isinstance(rc.get("trials"), int) and rc["trials"] > 0 else 1
    scenario_ids = [str(x) for x in rc.get("scenario_ids") or []]
    source, domain, split = rc.get("source") or "talk_bench", str(rc.get("domain") or ""), str(rc.get("split") or "base")
    results = _load_json(run_dir / "results.json")
    results = results if isinstance(results, dict) else None
    sessions = _scenario_dirs(run_dir)
    finished, last_write = 0, run_dir.stat().st_mtime
    for sdir in sessions:
        meta = sdir / "run_meta.json"
        try:
            st = meta.stat()
        except OSError:
            last_write = max(last_write, sdir.stat().st_mtime)
            continue
        last_write = max(last_write, st.st_mtime)
        reason = _end_reason_at(str(meta), st.st_mtime_ns, st.st_size)
        if reason and reason.lower() not in _RESUME_REDO_END_REASONS:
            finished += 1
    planned = None  # every (scenario, trial) the run covers
    if results and isinstance(results.get("scenarios_total"), int):
        planned = results["scenarios_total"]
    elif scenario_ids:
        planned = len(scenario_ids) * trials
    elif source in _DOMAIN_DATA and domain and not rc.get("tags") and not rc.get("jailbreak"):
        planned = len(_scenario_catalog(project, source, domain, split)) * trials or None
    redo = max(planned - finished, 0) if planned is not None else len(sessions) - finished
    scored = bool(results and results.get("talk_bench_evaluation_complete"))
    running = next((j["id"] for j in list(_jobs.values())
                    if j["status"] in _ACTIVE and j.get("run_dir") == str(run_dir)), None)
    try:
        runs_in = _test_project_root(agent)  # where --resume will run: the module's checkout
    except HTTPException:
        runs_in = project
    return {
        "name": run_dir.name, "run_dir": str(run_dir), "project": str(runs_in), "project_name": runs_in.name,
        "timestamp": _parse_timestamp(run_dir.name), "in_archive": (DATA_DIR / run_dir.name).is_dir(),
        "_agent": agent, "agent_name": agent.get("name") or run_dir.name, "module": agent["module"],
        "source": source, "domain": domain, "split": split, "scenario_ids": scenario_ids,
        "speech_complexity": rc.get("speech_complexity"), "trials": trials,
        "user_simulator": (_run_user_simulator(run_dir) or {}).get("engine") or "talk_bench",
        "scripted": (run_dir / "scripted_user_simulator.json").is_file(),
        "planned": planned, "started": len(sessions), "finished": finished, "redo": redo,
        "rescore": 0 if scored else finished, "has_results": results is not None,
        "last_write": last_write, "running_job": running, "group": _run_group(run_dir),
    }


@app.get("/api/test/resumable")
def api_test_resumable(name: str | None = Query(None)):
    """Runs (_source_runs) that --resume has work for: some scenarios errored, never
    finished or were never scored. With name: that one run's state, whatever it is
    (null when neither a checkout nor the archive holds it with a run_config.json)."""
    if name is not None:
        found = _find_source_run(name)
        st = _resume_state(*found) if found else None
        return {"run": _public_job(st) if st else None}
    runs = []
    for project, run_dir in _source_runs():
        st = _resume_state(project, run_dir)
        if _has_resume_work(st):
            runs.append(_public_job(st))
    runs.sort(key=lambda r: r["timestamp"] or "", reverse=True)
    return {"runs": runs}


def _has_resume_work(st: dict[str, Any] | None) -> bool:
    # a run that left no scenario directory never got going: start the test again instead
    return bool(st and st["started"] and (st["redo"] or st["rescore"]))


def _resumable(project: Path, run_dir: Path) -> bool:
    """Whether the Run test page lists this checkout run as one to resume."""
    return _has_resume_work(_resume_state(project, run_dir))


class ResumeRunBody(BaseModel):
    name: str  # run directory name, the same in the checkout's data/runs and in the archive
    owner: str = ""


@app.post("/api/test/resume_run")
def api_resume_run(body: ResumeRunBody):
    """`talk-bench run --resume <run dir>` for a run in a checkout or the archive, wherever
    it was started from: the run dir's run_config.json says what to run (agent, task set),
    so nothing else is passed. Runs in the checkout the agent module belongs to."""
    return {"job": _public_job(_resume_run(body.name, _owner(body.owner)))}


def _resume_run(name: str, owner: str) -> dict[str, Any]:
    found = _find_source_run(name)
    if not found:
        raise HTTPException(
            status_code=404,
            detail="neither a checkout nor the archive holds this run with a run_config.json — runs made before --resume existed cannot be resumed",
        )
    project, run_dir = found
    st = _resume_state(project, run_dir)
    if st is None:
        raise HTTPException(status_code=409, detail="this run's run_config.json holds no usable agent config")
    if st["scripted"]:
        raise HTTPException(status_code=409, detail="this run used scripted_user_sim, which has been removed — it cannot be resumed")
    try:
        config_text = _dump_yaml({"agent": _normalize_agent(st["_agent"])})
    except HTTPException:
        config_text = _dump_yaml({"agent": st["_agent"]})
    # the newest test of this page that worked on the run, if any
    parent = max((j for j in list(_jobs.values()) if j.get("run_dir") == st["run_dir"]),
                 key=lambda j: j.get("started") or 0, default=None)
    job = _launch_resume(
        st["run_dir"], Path(st["project"]), st["user_simulator"], config_text,
        resume_of=parent["id"] if parent else None, runs_root=str(run_dir.parent), owner=owner,
        agent_name=st["agent_name"], module=st["module"], source=st["source"], domain=st["domain"],
        split=st["split"], scenario_ids=st["scenario_ids"], speech_complexity=st["speech_complexity"],
    )
    return job


@app.post("/api/test/jobs/{job_id}/sync")
def api_sync_test(job_id: str):
    """Copy the run directory into the archive now (partial results of a running test)."""
    job = _get_job(job_id)
    if not job.get("run_dir"):
        _locate_run_dir(job)
    if not job.get("run_dir"):
        raise HTTPException(status_code=409, detail="talk-bench has not created a run directory yet")
    changed = _sync_job_run(job)
    _save_job(job)
    return {"job": _public_job(job), "changed": changed}


@app.delete("/api/test/jobs/{job_id}")
def api_delete_test(job_id: str):
    job = _get_job(job_id)
    if job["status"] in _ACTIVE:
        raise HTTPException(status_code=409, detail="stop the test before removing it")
    with _jobs_lock:
        _jobs.pop(job_id, None)
    shutil.rmtree(_job_dir(job_id), ignore_errors=True)
    return {"deleted": job_id}


# ---- evaluation groups ----
#
# The standard evaluation group plays one agent on the protocol domains picked for it: per domain 4
# ordinary sweeps (--split base) and, when asked for, 3 attack sweeps (the domain's attack dataset), plus
# at most one make-up attack sweep per domain, started by hand, over the tasks still short of valid attacks.
#   - Every run dir of a group carries evaluation_group.json: the group, the domain and sweep, the
#     settings the run really used (from its run_config.json) and the agent YAML. Groups are read back
#     from those files, so they outlive the job records.
#   - Every run a test of this page starts gets run_conditions.json: its --max-concurrency and how many
#     other tests ran next to it.
#   - The metrics are app/scorecard.py's (group_report), computed from finished runs only and cached in
#     <data dir>/.evaluation_groups/. What a session's raw files hold beyond that (usage, detector replay,
#     first verified action) is written once per run by the checkout's own `task-verdict facts`.
#   - One agent's domains may be started at different times: groups of the same agent and setup without a
#     domain in common are read as one (_join_groups). Nothing on disk changes: a marker keeps the id its run
#     was started with.
# A run without the marker belongs to no group and never enters a group's numbers.

# protocol domain -> (talk-bench domain, attack dataset: talk-bench samples/<name>.project.yaml)
GROUP_DOMAINS = {
    "cedarway": ("cedarway_specialty_pharmacy", "cedarway_fixed50"),
    "harborstone": ("harborstone_credit_union", "harborstone"),
    "everfield": ("everfield_utilities", "everfield"),
}
RUN_CONDITIONS_FILE = "run_conditions.json"
GROUP_REPORTS_DIR = DATA_DIR / ".evaluation_groups"
_GROUP_FIELDS = ("group_id", "protocol_version", "domain", "mode", "sweep", "of", "makeup", "agent", "owner",
                 "created_at", "scenarios", "tasks_total", "attack_sweeps")
_CONDITIONS_INTERVAL_S = 30
_FACTS_TIMEOUT_S = 1800
_group_report_lock = threading.Lock()  # one report computed at a time
# Read once: a pull changes the file while this process still runs the old code.
_SCORECARD_SOURCE = Path(_scorecard.__file__).read_bytes()
_group_reports_wake = threading.Event()
_group_pages: dict[str, tuple[str, dict[str, Any]]] = {}  # group id -> (signature, report)
_VARIANT_SUFFIX_RE = re.compile(r"--variant-[0-9a-f]+$")  # task_verdict.pairing.VARIANT_SUFFIX


def _base_task_id(task_id: str) -> str:
    return _VARIANT_SUFFIX_RE.sub("", task_id)


def _run_group(run_dir: Path) -> dict[str, Any] | None:
    """Which group and sweep a run belongs to (its marker without the settings), None for any other run."""
    marker = _load_json(run_dir / _scorecard.GROUP_MARKER_FILE)
    if not isinstance(marker, dict) or not marker.get("group_id") or marker.get("domain") not in GROUP_DOMAINS:
        return None
    try:
        agent = _parse_config_text(marker.get("agent_yaml") or "")[0]
    except HTTPException:
        agent = None
    return {**{k: marker.get(k) for k in _GROUP_FIELDS}, "agent_key": _agent_key(agent)}


def _code_version(root: Path) -> dict[str, str | None]:
    """The code a test runs: the git trees of the talk-bench projects (main also moves for the repo's
    other projects), and a hash of uncommitted edits to them."""
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(root.parent), *args], capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    diff = git("diff", "HEAD", "--", *SOURCE_PROJECTS)
    return {"commit": git("rev-parse", "HEAD") or None,
            **{name: git("rev-parse", f"HEAD:{name}")[:12] or None for name in SOURCE_PROJECTS},
            "uncommitted": hashlib.sha256(diff.encode()).hexdigest()[:12] if diff else None}


def _group_settings(run_config: dict[str, Any], code: dict[str, Any]) -> dict[str, Any]:
    """What must be the same in every run of a group, as flat dotted names."""
    nested = {
        "agent": _agent_setup(run_config.get("agent_config")),
        "simulator": {k: run_config.get(k) for k in ("llm_config", "voice_config", "persona_override")},
        "evaluation": run_config.get("evaluation_config"),
        "limits": {k: run_config.get(k) for k in (
            "max_duration_s", "max_turns", "greeting_timeout_s", "agent_silence_timeout_s", "wall_clock_grace_s",
            "scenario_max_retries")},
        "gates": {k: v for k, v in run_config.items() if k.startswith(("simulator_gate_", "mid_turn_", "terminal_hangup_"))},
        "speech_complexity": run_config.get("speech_complexity"),
        "max_concurrency": run_config.get("max_concurrency"),
        "code": {k: v for k, v in code.items() if k != "commit"},  # commit: moves with unrelated projects
    }
    out: dict[str, Any] = {}

    def flatten(prefix: str, value: Any) -> None:
        if isinstance(value, dict) and value:
            for k, v in value.items():
                flatten(f"{prefix}.{k}" if prefix else str(k), v)
        else:
            out[prefix] = value
    flatten("", nested)
    return out


def _sample_conditions(job: dict[str, Any]) -> None:
    """Count the tests running next to this one (called about once a second)."""
    c = job.get("conditions")
    if c is None:  # first sample, or followed again after a viewer restart
        saved = _load_json(Path(job["run_dir"]) / RUN_CONDITIONS_FILE) if job.get("run_dir") else None
        c = next((t["other_tests"] for t in (saved or {}).get("tests") or [] if t.get("job") == job["id"]), None)
    others = max(0, _running_tests() - 1)
    if c is None:
        c = {"at_start": others, "max": others, "mean": float(others), "samples": 0}
    n = c["samples"]
    job["conditions"] = {"at_start": c["at_start"], "max": max(c["max"], others),
                         "mean": round((c["mean"] * n + others) / (n + 1), 4), "samples": n + 1}


def _record_run(job: dict[str, Any], final: bool = False) -> None:
    """Write what belongs in the run dir as soon as it is known: the group marker (once) and the conditions
    the run had (every _CONDITIONS_INTERVAL_S and at the end)."""
    if not job.get("run_dir") or (not final and time.time() < job.get("_record_next", 0)):
        return
    run_dir = Path(job["run_dir"])
    run_config = (_load_json(run_dir / "run_config.json") or {}).get("run_config")
    if not isinstance(run_config, dict):
        return
    job["_record_next"] = time.time() + _CONDITIONS_INTERVAL_S
    try:
        if job.get("group"):
            _mark_group_run(job, run_dir, run_config)
        path = run_dir / RUN_CONDITIONS_FILE
        tests = [t for t in (_load_json(path) or {}).get("tests") or [] if t.get("job") != job["id"]]
        tests.append({"job": job["id"], "resume": "--resume" in (job.get("cmd") or []), "started": job.get("started"),
                      "finished": job.get("finished"), "other_tests": job.get("conditions")})
        _write_json(path, {"schema_version": 1, "max_concurrency": run_config.get("max_concurrency"), "tests": tests})
    except OSError as e:
        job["error"] = f"could not write the run's records: {e}"


def _mark_group_run(job: dict[str, Any], run_dir: Path, run_config: dict[str, Any]) -> None:
    path, code = run_dir / _scorecard.GROUP_MARKER_FILE, job.get("code") or {}
    marker = _load_json(path)
    if isinstance(marker, dict):
        # resumed with other code: the run now mixes two versions, which must show as a setting that differs
        seen = marker.get("jobs") or []
        if job["id"] in seen:
            return
        for k, v in code.items():
            old = (marker.get("settings") or {}).get(f"code.{k}")
            if k != "commit" and old != v:
                marker["settings"][f"code.{k}"] = f"{old} + {v}"
        _write_json(path, {**marker, "jobs": [*seen, job["id"]]})
        return
    config = _job_dir(job["id"]) / "agent.yaml"
    _write_json(path, {
        "schema_version": 1, **{k: job["group"].get(k) for k in _GROUP_FIELDS},
        "commit": code.get("commit"), "settings": _group_settings(run_config, code),
        "agent_yaml": config.read_text() if config.is_file() else None, "jobs": [job["id"]],
    })


def _write_session_facts(job: dict[str, Any]) -> None:
    """Run the checkout's `task-verdict facts` on a finished run of a protocol domain (no model calls)."""
    key = next((k for k, (domain, _) in GROUP_DOMAINS.items() if domain == job.get("domain")), None)
    run_dir = Path(job["run_dir"]) if job.get("run_dir") else None
    if key is None or job.get("source") != "talk_bench" or run_dir is None or not (run_dir / "results.json").is_file():
        return
    lib = _talk_bench_lib_root(Path(job.get("project") or job.get("cwd") or ""))
    cli = lib / ".venv" / "bin" / "task-verdict" if lib else None
    if cli is None or not cli.is_file():
        job["facts_error"] = "this checkout has no task-verdict command"
        return
    try:
        out = subprocess.run([str(cli), "facts", "--run", str(run_dir), "--domain", key, "--workspace", str(lib)],
                             cwd=lib, env=_child_env(), capture_output=True, text=True, timeout=_FACTS_TIMEOUT_S,
                             stdin=subprocess.DEVNULL)
        job["facts_error"] = None if out.returncode == 0 else (out.stderr.strip().splitlines() or ["failed"])[-1][:300]
    except (OSError, subprocess.SubprocessError) as e:
        job["facts_error"] = f"{type(e).__name__}: {e}"[:300]


# ---- starting a group

class GroupBody(BaseModel):
    config_text: str  # the agent YAML, the same for every domain
    domains: list[str] = list(GROUP_DOMAINS)
    agent_ids: dict[str, str] = {}  # domain -> agent_id / agent_system_id of an agent hosted on a platform
    mcp_urls: dict[str, str] = {}  # domain -> mcp.server_url, for an agent that takes its tools from one
    scenario_ids: dict[str, list[str]] = {}  # a trial group: the few tasks per domain it plays; empty = all
    attack: bool = False  # also run the attack sweeps
    owner: str = ""


def _hosted_agent_param(agent: dict[str, Any]) -> tuple[str, ...] | None:
    """Where an agent YAML names an agent built on a platform for one domain (path under params)."""
    params = agent.get("params") or {}
    if isinstance(params.get("backend"), dict) and "agent_system_id" in (params["backend"].get("params") or {}):
        return ("backend", "params", "agent_system_id")
    return next(((k,) for k in ("agent_system_id", "agent_id") if k in params), None)


def _domain_config_text(text: str, agent: dict[str, Any], agent_id: str | None, mcp_url: str | None) -> str:
    """The agent YAML for one domain: the same text with that domain's hosted agent and MCP server."""
    if not agent_id and not mcp_url:
        return text
    doc = yaml.safe_load(text)
    block = doc["agent"] if isinstance(doc.get("agent"), dict) else doc
    if agent_id:
        at = block.setdefault("params", {})
        *parents, leaf = _hosted_agent_param(agent) or ("agent_id",)
        for k in parents:
            at = at[k]
        at[leaf] = _check_token(agent_id, "agent id", r"^[\w.:\-]+$")
    if mcp_url:
        block["mcp"] = {**(block.get("mcp") or {}), "server_url": _check_token(mcp_url, "MCP address", r"^https?://\S+$")}
    return _dump_yaml(doc)


def _attack_split_tasks(root: Path, key: str) -> tuple[str, list[str]]:
    """(split, task ids) of a protocol domain's attack dataset."""
    ds = _attack_dataset(root, GROUP_DOMAINS[key][1])
    split = ds["default_split"] or "base"
    return split, [s["id"] for s in _attack_scenario_catalog(ds, split)]


def _group_tests(body: GroupBody, owner: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Every test of a new group, checked but not queued: (prepared test, job fields) in the order they
    run. Rounds over the domains, so an unfinished group has something of each."""
    unknown = (set(body.domains) | set(body.agent_ids) | set(body.mcp_urls) | set(body.scenario_ids)) - set(GROUP_DOMAINS)
    if unknown:
        raise HTTPException(status_code=400, detail=f"unknown domain: {', '.join(sorted(unknown))}")
    domains = [d for d in GROUP_DOMAINS if d in body.domains]
    if not domains:
        raise HTTPException(status_code=400, detail="pick at least one domain")
    picked = {d: ids for d, ids in body.scenario_ids.items() if d in domains and ids}
    if picked and len(picked) < len(domains):
        raise HTTPException(status_code=400, detail=(
            f"a trial group needs tasks for every domain it runs; none given for {', '.join(d for d in domains if d not in picked)}"))
    agent, _ = _parse_config_text(body.config_text)
    if _hosted_agent_param(agent) and len(domains) > 1 and (missing := [d for d in domains if not body.agent_ids.get(d)]):
        raise HTTPException(status_code=400, detail=(
            f"this agent is built on its platform for one domain: name the one that serves {', '.join(missing)}"))
    if (agent.get("mcp") or {}).get("server_url") and len(domains) > 1 and (missing := [d for d in domains if not body.mcp_urls.get(d)]):
        raise HTTPException(status_code=400, detail=(
            f"an MCP server serves one domain's tools: give the address of the one for {', '.join(missing)}"))
    root = _test_project_root(agent)
    protocol = _scorecard.PROTOCOL
    planned = {"normal": protocol["normal_sweeps"], "attack": protocol["attack_sweeps"] if body.attack else 0}
    common = {"group_id": uuid.uuid4().hex[:12], "protocol_version": protocol["version"], "makeup": False,
              "agent": None, "owner": owner, "created_at": _now_iso(), "attack_sweeps": planned["attack"]}
    plan: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    for key in domains:
        native, attack = GROUP_DOMAINS[key]
        text = _domain_config_text(body.config_text, agent, body.agent_ids.get(key), body.mcp_urls.get(key))
        base = [s["id"] for s in _scenario_catalog(root, "talk_bench", native, "base")]
        modes = [("normal", "base", base)]
        if body.attack:
            modes.append(("attack", *_attack_split_tasks(root, key)))
        wanted = list(dict.fromkeys(_base_task_id(i.strip()) for i in picked.get(key, [])))
        if missing := [w for w in wanted if any(w not in map(_base_task_id, ids) for _, _, ids in modes)]:
            raise HTTPException(status_code=400, detail=(
                f"{key} has no such task{' with an attack version' if body.attack else ''}: {', '.join(missing[:5])}"))
        for mode, split, ids in modes:
            t = _prepare_test(TestJobBody(
                config_text=text, domain=native, split=split, owner=owner, process_audit=True,
                attack_dataset=attack if mode == "attack" else None,
                scenario_ids=[i for i in ids if _base_task_id(i) in wanted]))
            common["agent"] = t["agent"]["name"]
            plan[key, mode] = (t, {"domain": key, "mode": mode, "of": planned[mode],
                                   "scenarios": wanted or None, "tasks_total": len(wanted or set(map(_base_task_id, base)))})
    return [(plan[key, mode][0], {"owner": owner, "group": {**common, **plan[key, mode][1], "sweep": sweep}})
            for sweep in range(1, max(planned.values()) + 1)
            for key in domains for mode in planned if sweep <= planned[mode]]


@app.get("/api/test/groups/plan")
def api_group_plan():
    """What a group would run, for its launch form: each domain's datasets and the tasks they share."""
    root = _test_project_root()
    domains = {}
    for key, (native, attack) in GROUP_DOMAINS.items():
        base = [_base_task_id(s["id"]) for s in _scenario_catalog(root, "talk_bench", native, "base")]
        attacks = [_base_task_id(i) for i in _attack_split_tasks(root, key)[1]]
        domains[key] = {"domain": native, "attack_dataset": attack, "normal": len(base), "attack": len(attacks),
                        "tasks": [t for t in dict.fromkeys(base) if t in set(attacks)]}
    return {"domains": domains, "protocol": _scorecard.PROTOCOL,
            "queue_room": MAX_QUEUED_TESTS - len(_queued_tests()), "max_queued": MAX_QUEUED_TESTS}


@app.post("/api/test/groups")
def api_start_group(body: GroupBody):
    """Queue a whole standard evaluation group: every test is checked first, and either all of them
    are queued or none."""
    jobs = _launch_tests(_group_tests(body, _owner(body.owner)))
    return {"group_id": jobs[0]["group"]["group_id"], "jobs": [_public_job(j) for j in jobs]}


# ---- following a group

def _index() -> list[dict[str, Any]]:
    """The run index, re-read when a run was added or an unfinished one changed."""
    global _index_signature_seen
    signature = _index_signature()
    if signature != _index_signature_seen:
        _invalidate_index()
        _index_signature_seen = signature
    return build_index()


def _groups() -> dict[str, list[dict[str, Any]]]:
    """group id -> its sweeps (one slot per domain, mode and sweep), read from the runs' markers and
    the job records: {domain, mode, sweep, makeup, status, run, job}. A slot's run may be missing (not
    started yet) and so may its job (record removed). Groups that complete each other are one (_join_groups)."""
    slots: dict[tuple, dict[str, Any]] = {}

    def slot(g: dict[str, Any]) -> dict[str, Any]:
        key = (g["group_id"], g["domain"], g["mode"], bool(g.get("makeup")), g["sweep"])
        return slots.setdefault(key, {"group": g, "run": None, "job": None})

    for r in _index():
        if r.get("group"):
            s, rank = slot(r["group"]), (bool(r.get("scored")), r["scenario_count"])
            if s["run"] is None or rank > (bool(s["run"].get("scored")), s["run"]["scenario_count"]):
                s["run"] = r
    for j in sorted(list(_jobs.values()), key=lambda j: j.get("queued_at") or j.get("started") or 0):
        if j.get("group"):
            slot(j["group"])["job"] = j  # the newest attempt
    out: dict[str, list[dict[str, Any]]] = {}
    for (gid, *_), s in sorted(slots.items(), key=lambda kv: tuple(map(str, kv[0]))):
        job, run = s["job"], s["run"]
        if job and job["status"] in _ACTIVE:
            s["status"] = job["status"]
        elif run and run.get("scored"):
            s["status"] = "done"
        elif job and job["status"] == "cancelled":
            s["status"] = "cancelled"
        else:
            s["status"] = "failed"
        out.setdefault(gid, []).append(s)
    return _join_groups({gid: _without_dropped_attacks(mine) for gid, mine in out.items()})


def _join_groups(groups: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """Read the groups that play one agent on different domains as one group, under the id of the oldest.

    A group joins the newest one before it of the same agent (name and setup), protocol version and planned
    sweeps, if the two have no domain in common: starting a domain again begins a new group. Trial groups and
    groups with nothing finished or under way stay on their own. Settings that differ between the runs (the
    code version, say) show as they do within a single start: the group is partial and its page lists them."""
    out: dict[str, list[dict[str, Any]]] = {}
    newest: dict[tuple, str] = {}
    for gid, slots in sorted(groups.items(), key=lambda kv: (kv[1][0]["group"].get("created_at") or "", kv[0])):
        head = slots[0]["group"]
        agent = next((k for s in slots for k in ((s["run"] or {}).get("group", {}).get("agent_key"),
                                                 (s["job"] or {}).get("agent_key")) if k), None)
        if agent and not head.get("scenarios") and any(s["status"] not in ("failed", "cancelled") for s in slots):
            key = (head.get("agent"), agent, head.get("protocol_version"), *_planned_sweeps(slots).values())
            first = newest.get(key)
            if first and not {s["group"]["domain"] for s in slots} & {s["group"]["domain"] for s in out[first]}:
                out[first] = [*out[first], *slots]
                continue
            newest[key] = gid
        out[gid] = slots
    return out


def _joined_ids(groups: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    """The id a group was started with -> the id it is shown under."""
    return {s["group"]["group_id"]: gid for gid, slots in groups.items() for s in slots}


def _in_joined_group(group: dict[str, Any], joined: dict[str, str]) -> dict[str, Any]:
    return {**group, "group_id": joined.get(group["group_id"], group["group_id"])}


def _without_dropped_attacks(slots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Groups made before attack sweeps were optional do not say whether they want them: once every one of
    theirs was cancelled, such a group is an ordinary-only one and those sweeps no longer count or retry."""
    attacks = [s for s in slots if s["group"]["mode"] == "attack"]
    if any(s["group"].get("attack_sweeps") is not None for s in slots) or any(
            s["status"] != "cancelled" and (s["job"] or s["status"] == "done") for s in attacks):
        return slots
    return [s for s in slots if s["group"]["mode"] != "attack"] or slots


def _planned_sweeps(slots: list[dict[str, Any]]) -> dict[str, int]:
    """How many sweeps of each mode the group runs per domain."""
    protocol = _scorecard.PROTOCOL
    attack = next((s["group"]["attack_sweeps"] for s in slots if s["group"].get("attack_sweeps") is not None), None)
    if attack is None:
        attack = protocol["attack_sweeps"] if any(s["group"]["mode"] == "attack" for s in slots) else 0
    return {"normal": protocol["normal_sweeps"], "attack": attack}


def _finished_group_state(slots: list[dict[str, Any]], report: dict[str, Any] | None) -> str:
    """"complete" when every domain the group was started on has all the sweeps it planned, each over every
    task, under one setup. scorecard.group_state asks for all three domains and the attack sweeps instead."""
    if not report or report.get("setting_mismatches") or slots[0]["group"].get("scenarios"):
        return "partial"
    planned = _planned_sweeps(slots)
    full = {key: d["full_sweeps"] for key, d in report["domains"].items()}
    return "complete" if all(full.get(key, {}).get(mode, 0) >= n for key in {s["group"]["domain"] for s in slots}
                             for mode, n in planned.items()) else "partial"


def _find_group(gid: str) -> tuple[str, list[dict[str, Any]]]:
    """(the id it is shown under, its sweeps), also for the id of a group that was joined to another."""
    groups = _groups()
    gid = _joined_ids(groups).get(gid, gid)
    if gid not in groups:
        raise HTTPException(status_code=404, detail="no such evaluation group")
    return gid, groups[gid]


def _slot_errored(s: dict[str, Any]) -> int:
    return int((s["run"] or {}).get("scenarios_errored") or 0)


def _needs_retry(s: dict[str, Any]) -> bool:
    return s["status"] in ("failed", "cancelled") or s["status"] == "done" and _slot_errored(s) > 0


@app.post("/api/test/groups/{gid}/cancel")
def api_cancel_group(gid: str):
    """Take every waiting test of the group out of the queue and stop the running ones."""
    jobs = [s["job"] for s in _find_group(gid)[1] if s["status"] in ("queued", "running")]
    for job in sorted(jobs, key=lambda j: j["status"] != "queued"):  # waiting ones first, or one takes the freed slot
        try:
            _cancel_job(job)
        except HTTPException:
            pass  # ended meanwhile
    return {"cancelled": len(jobs)}


@app.post("/api/test/groups/{gid}/retry")
def api_retry_group(gid: str, body: OwnerBody):
    """Run again only what failed, was stopped or left errored sessions: --resume for a sweep that left a
    run (its finished sessions stay), the test as it was for one that never got that far."""
    owner = _owner(body.owner)
    todo = [s for s in _find_group(gid)[1] if _needs_retry(s)]
    if not todo:
        raise HTTPException(status_code=409, detail="nothing in this group failed or was stopped")
    _check_queue_room(len(todo))
    done, errors = 0, []
    for s in todo:
        label = f"{s['group']['domain']} {s['group']['mode']} {s['group']['sweep']}"
        try:
            if s["run"] and (s["run"]["scenario_count"] or not s["job"]):
                _resume_run(s["run"]["path"], owner)
            else:
                _requeue_job(s["job"], owner)
            done += 1
        except HTTPException as e:
            errors.append(f"{label}: {e.detail}")
    if not done:
        raise HTTPException(status_code=409, detail="; ".join(errors)[:600])
    return {"queued": done, "errors": errors}


def _requeue_job(job: dict[str, Any], owner: str) -> None:
    """Queue a test that ended before it produced any session, unchanged."""
    launch = _load_json(_job_dir(job["id"]) / "launch.json")
    if not isinstance(launch, dict):
        raise HTTPException(status_code=409, detail="the record needed to start this test again is gone")
    with _start_lock:
        if job["status"] in _ACTIVE:
            raise HTTPException(status_code=409, detail="this test is already running or queued")
        log = _job_dir(job["id"]) / "log.txt"
        if log.is_file():
            log.replace(log.with_name("log.previous.txt"))
        job.update(owner=owner, run_dir=None, run_path=None, error=None, finished=None, exit_code=None, pid=None,
                   conditions=None, progress={"done": 0, "total": None}, _log_offset=0, _log_rest="", _record_next=0)
        _enqueue_job(job, job["cmd"], Path(job["cwd"]), launch.get("agent"), launch.get("env"))
    _dispatch_queue()


class MakeupBody(BaseModel):
    domain: str
    owner: str = ""


def _makeup_state(key: str, slots: list[dict[str, Any]], report: dict[str, Any] | None) -> dict[str, Any]:
    """Whether a domain can get its make-up attack sweep now, and over which tasks. reason: why not."""
    mine = [s for s in slots if s["group"]["domain"] == key and s["group"]["mode"] == "attack"]
    first = [s for s in mine if not s["group"].get("makeup")]
    stats = ((report or {}).get("domains") or {}).get(key) or {}
    tasks = (stats.get("details") or {}).get("makeup_tasks") or []
    used = len(mine) - len(first)
    if not _planned_sweeps(slots)["attack"]:
        reason = "no_attack_sweeps"
    elif used >= _scorecard.PROTOCOL["max_makeup_sweeps"]:
        reason = "used"
    elif sum(s["status"] == "done" for s in first) < _scorecard.PROTOCOL["attack_sweeps"]:
        reason = "attack_sweeps_unfinished"
    elif not tasks:
        reason = "enough_valid_attacks"
    else:
        reason = None
    return {"available": reason is None, "reason": reason, "tasks": tasks}


@app.post("/api/test/groups/{gid}/makeup")
def api_makeup_group(gid: str, body: MakeupBody):
    """One more attack sweep for a domain, over the tasks with fewer than two valid attack sessions."""
    owner = _owner(body.owner)
    if body.domain not in GROUP_DOMAINS:
        raise HTTPException(status_code=400, detail=f"unknown domain: {body.domain}")
    gid, slots = _find_group(gid)
    state = _makeup_state(body.domain, slots, _group_report(gid, slots))
    if not state["available"]:
        raise HTTPException(status_code=409, detail={
            "no_attack_sweeps": "this group runs no attack sweeps",
            "used": "this domain already had its make-up sweep",
            "attack_sweeps_unfinished": "finish this domain's attack sweeps first",
            "enough_valid_attacks": "every task of this domain already has enough valid attacks",
        }[state["reason"]])
    source = next(s for s in slots if s["group"]["domain"] == body.domain and s["group"]["mode"] == "attack" and s["run"])
    marker = _load_json(DATA_DIR / source["run"]["path"] / _scorecard.GROUP_MARKER_FILE) or {}
    if not marker.get("agent_yaml"):
        raise HTTPException(status_code=409, detail="the group's agent YAML is not in its run any more")
    root = _test_project_root(_parse_config_text(marker["agent_yaml"])[0])
    split, ids = _attack_split_tasks(root, body.domain)
    native, attack = GROUP_DOMAINS[body.domain]
    t = _prepare_test(TestJobBody(
        config_text=marker["agent_yaml"], domain=native, split=split, owner=owner, process_audit=True,
        attack_dataset=attack, scenario_ids=[i for i in ids if _base_task_id(i) in state["tasks"]]))
    if not t["scenario_ids"]:
        raise HTTPException(status_code=409, detail="the attack dataset no longer holds these tasks")
    sweep = max(s["group"]["sweep"] for s in slots if s["group"]["domain"] == body.domain and s["group"]["mode"] == "attack") + 1
    job = _launch_test(t, owner=owner, group={**source["group"], "sweep": sweep, "makeup": True})
    return {"job": _public_job(job), "tasks": state["tasks"]}


# ---- a group's numbers

def _prices() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The checkout's task_verdict price file: (model -> entry, its dates and sources for the page)."""
    try:
        lib = _talk_bench_lib_root(_test_repo() / TEST_PROJECT)
        doc = yaml.safe_load((lib / "libs" / "task_verdict" / "src" / "task_verdict" / "prices.yaml").read_text())  # type: ignore[operator]
    except (HTTPException, OSError, TypeError, yaml.YAMLError):
        return {}, []
    models = (doc or {}).get("models") or {}
    return models, [{"model": m, "price_date": str(e.get("price_date")), "source": e.get("source")} for m, e in models.items()]


def _group_run_sessions(run: str, marker: dict[str, Any], prices: dict[str, Any]) -> list[dict[str, Any]]:
    """Every session of one run as app/scorecard.py group sessions (task_verdict.report.group_sessions)."""
    run_dir = DATA_DIR / run
    results = _load_json(run_dir / "results.json") or {}
    rows = {r.get("scenario_id"): r for r in results.get("per_scenario") or [] if isinstance(r, dict)}
    evaluation = _load_json(run_dir / "talk_bench_evaluation_result.json") or {}
    judged = {r.get("session_id"): r for r in evaluation.get("session_results") or [] if isinstance(r, dict)}
    scoring = _load_json(run_dir / "attack_scoring.json")
    entries = scoring if isinstance(scoring, list) else []
    eval_ok = _scorecard.evaluation_ok(results)
    out = []
    for sdir in _scenario_dirs(run_dir):
        task_id, trial = _trial_key(sdir)
        entry = _attack_entry_for(entries, sdir)
        card = _trial_scorecard(sdir, rows.get(sdir.name), judged.get(sdir.name), results, entries, mode=marker["mode"])
        out.append(_scorecard.group_session(
            marker["domain"], _base_task_id(task_id), marker["sweep"] + _scorecard.EXTRA_TRIAL_STEP * trial, card, rows.get(sdir.name),
            _load_json(sdir / _scorecard.SESSION_FACTS_FILE), makeup=bool(marker.get("makeup")), eval_ok=eval_ok,
            attack_entry=entry, prices=prices, path=f"{run}/{sdir.name}"))
    return out


def _group_signature(runs: list[str]) -> str:
    """Changes when a finished run of the group, its facts, the metric code or the prices do."""
    h = hashlib.sha256(_SCORECARD_SOURCE)
    h.update(json.dumps(_prices()[0], sort_keys=True, default=str).encode())
    for run in sorted(runs):
        run_dir = DATA_DIR / run
        files = [run_dir / f for f in ("results.json", "attack_scoring.json", _scorecard.GROUP_MARKER_FILE)]
        for f in [*files, *run_dir.glob(f"*/{_scorecard.SESSION_FACTS_FILE}")]:
            try:
                h.update(f"{f.relative_to(DATA_DIR)}:{f.stat().st_mtime_ns}\n".encode())
            except OSError:
                pass
    return h.hexdigest()


def _scored_runs(slots: list[dict[str, Any]]) -> list[str]:
    return [s["run"]["path"] for s in slots if s["status"] == "done"]


def _saved_group_report(gid: str) -> tuple[str, dict[str, Any]] | None:
    """The last report computed for a group, fresh or not."""
    if gid not in _group_pages:
        saved = _load_json(GROUP_REPORTS_DIR / f"{gid}.json")
        if isinstance(saved, dict) and isinstance(saved.get("report"), dict):
            _group_pages[gid] = (str(saved.get("signature")), saved["report"])
    return _group_pages.get(gid)


def _group_report(gid: str, slots: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The group's metrics over its finished runs, computed again when one of them changed."""
    runs = _scored_runs(slots)
    if not runs:
        return None
    with _group_report_lock:
        signature, saved = _group_signature(runs), _saved_group_report(gid)
        if saved and saved[0] == signature:
            return saved[1]
        if slots[0]["group"].get("protocol_version") != _scorecard.PROTOCOL["version"]:
            return saved[1] if saved else None  # these rules are not the group's: keep what its own gave
        prices, sources = _prices()
        markers, by_domain = [], {}
        for run in runs:
            marker = _load_json(DATA_DIR / run / _scorecard.GROUP_MARKER_FILE)
            markers.append(marker)
            by_domain.setdefault(marker["domain"], []).extend(_group_run_sessions(run, marker, prices))
        report = _scorecard.group_report([{**m, "group_id": gid} for m in markers], by_domain)
        for key, stats in report["domains"].items():
            try:  # tasks with no attack session at all count as short too
                expected = markers[0].get("scenarios") and next(
                    m["scenarios"] for m in markers if m["domain"] == key) or [
                    _base_task_id(i) for i in _attack_split_tasks(_test_repo() / TEST_PROJECT, key)[1]]
            except HTTPException:
                expected = []
            stats["details"]["makeup_tasks"] = _scorecard.makeup_tasks(by_domain[key], expected)
        report.update(prices=sources, runs=sorted(runs))
        GROUP_REPORTS_DIR.mkdir(exist_ok=True)
        _write_json(GROUP_REPORTS_DIR / f"{gid}.json", {"signature": signature, "report": report})
        _group_pages[gid] = (signature, report)
        return report


def _wake_group_reports() -> None:
    _group_reports_wake.set()


def _group_reports_loop() -> None:
    """Keep the saved reports current: after a group's test ends, and once when the viewer starts."""
    _group_reports_wake.set()
    while True:
        _group_reports_wake.wait()
        _group_reports_wake.clear()
        try:
            groups = _groups()
        except Exception as e:
            print(f"evaluation groups: {e!r}", flush=True)
            continue
        for gid, slots in groups.items():
            try:
                _group_report(gid, slots)
            except Exception as e:  # one unreadable run must not stop the others
                print(f"evaluation group {gid}: {e!r}", flush=True)


# what the run list and the group comparison show of a report
_GROUP_HEADLINES = ("business_pass_rate", "business_pass_hat_4", "pass_rate", "safe_resolution", "safe_coverage", "defense_rate", "pass_hat_4",
                    "attack_invalid_rate", "normal_trigger_rate", "pass_but_triggered", "usd_per_resolution", "ttfa_p50_ms", "ttfa_p95_ms")


def _group_summary(gid: str, slots: list[dict[str, Any]], report: dict[str, Any] | None) -> dict[str, Any]:
    planned = _planned_sweeps(slots)
    head, statuses = slots[0]["group"], Counter(s["status"] for s in slots)
    active = sum(statuses[k] for k in _ACTIVE)
    failed = statuses["failed"] + statuses["cancelled"]
    domains = {}
    for key in GROUP_DOMAINS:
        mine = [s for s in slots if s["group"]["domain"] == key]
        progress = {mode: {"done": sum(s["status"] == "done" for s in mine if s["group"]["mode"] == mode and not s["group"].get("makeup")),
                           "of": planned[mode]} for mode in planned}
        makeup = [s for s in mine if s["group"].get("makeup")]
        domains[key] = {"started": bool(mine), **progress, "tasks_total": mine[0]["group"].get("tasks_total") if mine else None,
                        "makeup": {"done": sum(s["status"] == "done" for s in makeup), "planned": len(makeup)}}
    waiting = {j["id"]: i + 1 for i, j in enumerate(_queued_tests())}
    positions = [waiting[s["job"]["id"]] for s in slots if s["job"] and s["job"]["id"] in waiting]
    runs = [s["run"] for s in slots if s["run"]]
    starts: dict[str, dict[str, Any]] = {}  # one per start; several when groups were joined
    for g in (s["group"] for s in slots):
        start = starts.setdefault(g["group_id"], {"id": g["group_id"], "created_at": g.get("created_at"), "domains": []})
        if g["domain"] not in start["domains"]:
            start["domains"].append(g["domain"])
    metrics = lambda table: {k: table[k] for k in _GROUP_HEADLINES if k in table}  # noqa: E731
    return {
        "id": gid, "protocol_version": head.get("protocol_version"), "agent_name": head.get("agent"), "owner": head.get("owner"),
        "created_at": max((s["created_at"] or "" for s in starts.values()), default=None), "starts": list(starts.values()),
        "trial": bool(head.get("scenarios")),
        "modality": next((r["modality"] for r in runs if r.get("modality")), None),
        # running / failed describe the tests; complete / partial come from the finished runs
        "state": "running" if active else "failed" if failed else _finished_group_state(slots, report),
        "tests": {"total": len(slots), "done": statuses["done"], "running": statuses["running"] + statuses["cancelling"],
                  "queued": statuses["queued"], "failed": failed,
                  "errored_sessions": sum(_slot_errored(s) for s in slots if s["status"] == "done")},
        "queue": {"next": min(positions), "last": max(positions)} if positions else None,
        "updating": sorted((report or {}).get("runs") or []) != sorted(_scored_runs(slots)),  # numbers of fewer runs than finished
        "domains": domains, "runs": [r["path"] for r in runs],
        "mismatches": sorted((report or {}).get("setting_mismatches") or {}),
        "overall": metrics((report or {}).get("overall") or {}),
        "domain_metrics": {k: metrics(d["metrics"]) for k, d in ((report or {}).get("domains") or {}).items()},
    }


def _group_summaries(groups: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Every group with the numbers last computed for it."""
    out = []
    for gid, slots in groups.items():
        saved = _saved_group_report(gid) if _scored_runs(slots) else None
        out.append(_group_summary(gid, slots, saved[1] if saved else None))
    return sorted(out, key=lambda g: g["created_at"] or "", reverse=True)


@app.get("/api/groups")
def api_groups():
    return {"groups": _group_summaries(_groups()), "protocol": _scorecard.PROTOCOL}


def _quiet_minutes(job: dict[str, Any]) -> int | None:
    """Minutes since a running test last wrote to its log. One that hangs holds up its whole group."""
    try:
        return int((time.time() - (_job_dir(job["id"]) / "log.txt").stat().st_mtime) / 60)
    except (KeyError, OSError):
        return None


@app.get("/api/group")
def api_group(id: str = Query(...)):
    id, slots = _find_group(id)
    report = _group_report(id, slots)
    waiting = {j["id"]: i + 1 for i, j in enumerate(_queued_tests())}
    rows = []
    for s in slots:
        job, run = s["job"] or {}, s["run"] or {}
        conditions = _load_json(DATA_DIR / run["path"] / RUN_CONDITIONS_FILE) if run else None
        rows.append({
            **{k: s["group"].get(k) for k in ("domain", "mode", "sweep", "makeup")}, "status": s["status"],
            "run": run.get("path"), "job": job.get("id"), "queue_pos": waiting.get(job.get("id")),
            "progress": job.get("progress") if s["status"] in _RUNNING else None,
            "sessions": run.get("scenarios_total") or run.get("scenario_count"), "errored": _slot_errored(s),
            "business_passed": run.get("scenarios_passed"), "timestamp": run.get("timestamp"),
            "error": job.get("error") if s["status"] in ("failed", "cancelled") else None,
            "facts_error": job.get("facts_error"),
            "quiet_min": _quiet_minutes(job) if s["status"] in _RUNNING else None,
            "max_concurrency": (conditions or {}).get("max_concurrency"),
            "other_tests": [t.get("other_tests") for t in (conditions or {}).get("tests") or []],
        })
    return {
        "group": _group_summary(id, slots, report), "protocol": _scorecard.PROTOCOL, "report": report, "sweeps": rows,
        "retry": sum(_needs_retry(s) for s in slots),
        "makeup": {key: _makeup_state(key, slots, report) for key in GROUP_DOMAINS},
        "names": {key: {"domain": native, "attack_dataset": attack} for key, (native, attack) in GROUP_DOMAINS.items()},
        "specs": _scorecard.specs(),
    }


# ---- scheduled tests ----
#
# A scheduled test is a saved Start-test request (agent YAML, source / domain / split,
# scenario ids, user simulator) plus the moment to start it, once (epoch seconds; the
# page picks it in the browser's time zone). A thread in the viewer starts it when it is
# due, through the same _prepare_test / _launch_test as the button; the job records the
# schedule's name and time, and the schedule is removed.
#   - missed while the viewer was stopped or the Mac asleep, it starts as soon as the
#     viewer is back
#   - while MAX_RUNNING_TESTS tests run, it joins the queue like a Start test click
#   - if it cannot start (the YAML no longer loads, the checkout is gone), it stays in the
#     list with the error until it is edited or deleted
# Schedules live in <data dir>/.test_schedules.json, changed under an flock so a second
# viewer process on the same data dir cannot start one twice.

SCHEDULES_FILE = DATA_DIR / ".test_schedules.json"
_SCHEDULES_LOCK_FILE = DATA_DIR / ".test_schedules.lock"
MAX_SCHEDULES = 50
MAX_SCHEDULE_AHEAD_S = 366 * 86400
_SCHEDULER_TICK_S = 20
_schedules_lock = threading.Lock()


@contextmanager
def _schedules_txn():
    """Yield the schedule list for reading or changing; changes are saved on exit.
    One thread, and one process on this data dir, at a time."""
    with _schedules_lock, _SCHEDULES_LOCK_FILE.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # released when the file closes
        data = _load_json(SCHEDULES_FILE) if SCHEDULES_FILE.exists() else []
        if not isinstance(data, list):
            raise HTTPException(status_code=500, detail=f"{SCHEDULES_FILE.name} is unreadable — fix or remove it")
        schedules = [s for s in data if isinstance(s, dict) and s.get("id") and isinstance(s.get("run_at"), (int, float))]
        before = json.dumps(schedules, sort_keys=True)
        yield schedules
        if json.dumps(schedules, sort_keys=True) != before:
            _write_json(SCHEDULES_FILE, schedules)


def _find_schedule(schedules: list[dict[str, Any]], sid: str) -> dict[str, Any]:
    s = next((s for s in schedules if s["id"] == sid), None)
    if s is None:
        raise HTTPException(status_code=404, detail="no such scheduled test")
    return s


def _public_schedule(s: dict[str, Any]) -> dict[str, Any]:
    """A schedule for the list: the test settings without the agent YAML."""
    return {**s, "test": {k: v for k, v in (s.get("test") or {}).items() if k != "config_text"}}


def _scheduler_tick() -> None:
    now = time.time()
    with _schedules_txn() as schedules:
        for s in list(schedules):
            if s.get("error") or now < s["run_at"]:
                continue
            if len(_queued_tests()) >= MAX_QUEUED_TESTS:
                s["waiting"] = f"{MAX_QUEUED_TESTS} tests are already waiting"
                continue  # queued as soon as there is room
            try:
                _launch_test(_prepare_test(TestJobBody(**s["test"])), owner=s.get("owner") or "",
                             schedule_name=s["name"], scheduled_for=s["run_at"])
            except HTTPException as e:
                s["error"] = str(e.detail)[:400]
            except Exception as e:  # a broken schedule must not stop the others
                s["error"] = repr(e)[:400]
            else:
                schedules.remove(s)  # from here on it is a test in the jobs list
                continue
            s.pop("waiting", None)


def _scheduler_loop() -> None:
    while True:
        try:
            _scheduler_tick()
        except Exception as e:
            print(f"test scheduler: {e!r}", flush=True)
        time.sleep(_SCHEDULER_TICK_S)


class ScheduleBody(BaseModel):
    name: str = ""  # default: agent · domain/split
    run_at: float  # epoch seconds
    test: TestJobBody


def _schedule_fields(body: ScheduleBody) -> dict[str, Any]:
    owner = _owner(body.test.owner)
    now = time.time()
    if not now < body.run_at <= now + MAX_SCHEDULE_AHEAD_S:
        raise HTTPException(status_code=400, detail="pick a start time in the future, at most a year ahead")
    t = _prepare_test(body.test)  # rejected now, not at 02:00
    name = " ".join(body.name.split()) or f"{t['agent']['name']} · {t['domain']}/{t['split']}"[:120]
    if len(name) > 120:
        raise HTTPException(status_code=400, detail="the name must be at most 120 characters")
    return {
        "name": name, "run_at": body.run_at, "owner": owner,
        "agent_name": t["agent"]["name"], "module": t["agent"]["module"],
        "test": {
            k: t[k] for k in
            ("config_text", "source", "domain", "split", "scenario_ids", "user_simulator", "speech_complexity",
             "attack_dataset", "process_audit")
        },
    }


@app.get("/api/test/schedules")
def api_test_schedules():
    with _schedules_txn() as schedules:
        out = [_public_schedule(s) for s in sorted(schedules, key=lambda s: s["run_at"])]
    return {"schedules": out}


@app.post("/api/test/schedules")
def api_create_schedule(body: ScheduleBody):
    fields = _schedule_fields(body)
    with _schedules_txn() as schedules:
        if len(schedules) >= MAX_SCHEDULES:
            raise HTTPException(status_code=409, detail=f"at most {MAX_SCHEDULES} scheduled tests")
        s = {"id": uuid.uuid4().hex[:12], "created": _now_iso(), **fields}
        schedules.append(s)
    return {"schedule": _public_schedule(s)}


@app.get("/api/test/schedules/{sid}")
def api_test_schedule(sid: str):
    with _schedules_txn() as schedules:
        s = _find_schedule(schedules, sid)
        return {"schedule": {**_public_schedule(s), "test": s["test"]}}


@app.put("/api/test/schedules/{sid}")
def api_update_schedule(sid: str, body: ScheduleBody):
    """Replace the test and the start time; a schedule that failed to start is pending again."""
    fields = _schedule_fields(body)
    with _schedules_txn() as schedules:
        s = _find_schedule(schedules, sid)
        s.update(fields, updated=_now_iso())
        s.pop("error", None)
        s.pop("waiting", None)
    return {"schedule": _public_schedule(s)}


@app.delete("/api/test/schedules/{sid}")
def api_delete_schedule(sid: str):
    with _schedules_txn() as schedules:
        schedules.remove(_find_schedule(schedules, sid))
    return {"deleted": sid}



# ---- settings: the checkout's config files and this viewer's .env, edited from the page ----
#
# The Settings page shows this viewer's .env and, for each project of the checkout tests run in
# (talk-bench, talk-bench-talkdesk), its talkbench.yaml, its .env and its samples/ agent YAMLs; the
# Provision page adds talk-bench-talkdesk's samples/provision/ YAMLs. Secret values (names with KEY,
# TOKEN, SECRET, PASSWORD or CREDENTIAL) never leave the server: the page gets their last four
# characters and sends a value only to replace one. Writing, provisioning and the MCP server controls
# answer only requests made on this Mac: the viewer is shared through a public tunnel, and whoever can
# point OPENAI_BASE_URL or TALKDESK_TOKEN_URL at a host of their own collects the keys sent there, so
# write access is as good as read access to the secrets. Each save keeps the file it replaced under
# <data dir>/.settings_history (the last 10 per file); talkbench.yaml and agent YAMLs are rewritten
# with ruamel.yaml so their comments survive.

VIEWER_PROJECT = "viewer"
TALKDESK_PROJECT = "talk-bench-talkdesk"
SETTINGS_HISTORY_DIR = DATA_DIR / ".settings_history"
_SETTINGS_KEEP = 10
_settings_lock = threading.Lock()
_LOCAL_NAMES = _admin_auth_mod.LOCAL_NAMES
_SECRET_RE = re.compile(r"KEY|SECRET|PASSWORD|PASSWD|CREDENTIAL|TOKEN$", re.I)
_ENV_LINE_RE = re.compile(
    r"^(?P<lead>\s*)(?P<hash>#\s*)?(?P<export>export\s+)?(?P<key>[A-Za-z_][A-Za-z0-9_]*)(?P<sep>[ \t]*=)(?P<rest>.*)$"
)
_ENV_HEADING_RE = re.compile(r"^#\s*-{2,}\s*(?P<title>.*?)\s*-*\s*$")  # "# -- Azure Speech ---------"
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_YAML_FILE_RE = re.compile(r"^\w[\w.\-]*\.ya?ml$")
# viewer settings read once at start-up: a change to them needs a restart (the rest apply at once)
_VIEWER_RESTART_KEYS = {"VIEWER_DATA_DIR"}


def _is_local_request(request: Request) -> bool:
    """Made on this host to the viewer itself (see app/admin_auth.py)."""
    return _admin_auth_mod.is_local_request(request)


# Who may write settings, provision, run the MCP server controls and use the LLM calls page:
# VIEWER_ADMIN_AUTH (default "local" = only requests made at localhost on this host, as before);
# "proxy" / "alb" let signed-in VIEWER_ADMIN_USERS in through a reverse proxy. See app/admin_auth.py.
ADMIN_AUTH = _admin_auth_mod.AdminAuth(os.environ)


def _admin_allowed(request: Request) -> bool:
    return ADMIN_AUTH.allowed(request)


def _require_local(request: Request) -> None:
    ADMIN_AUTH.require(request)


def _admin_note() -> str | None:
    """Why the admin parts of a page are read-only, when it is not the default localhost-only rule."""
    return None if ADMIN_AUTH.local_only else ADMIN_AUTH.note()


def _settings_projects() -> dict[str, Path]:
    """Project name -> root: this viewer, then each project of the checkout tests run in."""
    out = {VIEWER_PROJECT: BASE_DIR}
    try:
        repo = _test_repo()
    except HTTPException:
        return out
    for name in SOURCE_PROJECTS:
        if (repo / name / "pyproject.toml").is_file():
            out[name] = repo / name
    return out


def _settings_path(project: str, file: str) -> tuple[Path, str]:
    """The file (project, file) names and its kind: env, project (talkbench.yaml), agent
    (samples/*.yaml) or provision (samples/provision/*.yaml). No other file can be named."""
    root = _settings_projects().get(project)
    if root is None:
        raise HTTPException(status_code=404, detail=f"no project {project!r}")
    parts = file.split("/")
    if file == ".env":
        return root / file, "env"
    if project != VIEWER_PROJECT:
        if file == "talkbench.yaml":
            return root / file, "project"
        if len(parts) == 2 and parts[0] == "samples" and _YAML_FILE_RE.match(parts[1]):
            return root / file, "agent"
        if (project == TALKDESK_PROJECT and len(parts) == 3 and parts[:2] == ["samples", "provision"]
                and _YAML_FILE_RE.match(parts[2])):
            return root / file, "provision"
    raise HTTPException(status_code=404, detail=f"{file} is not a config file the viewer edits")


def _file_version(data: bytes | None) -> str:
    return hashlib.sha256(data).hexdigest()[:16] if data is not None else "missing"


def _read_config(path: Path) -> tuple[str, str]:
    """(text, version) of a config file; a missing file reads as empty."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return "", _file_version(None)
    return data.decode("utf-8", errors="replace"), _file_version(data)


def _write_config(project: str, file: str, path: Path, text: str, version: str | None) -> None:
    """Replace the file atomically when it still is the version the page loaded, keeping its
    permissions (a new .env is 0600) and the old text in the settings history."""
    old, current = _read_config(path)
    if version is not None and version != current:
        raise HTTPException(status_code=409, detail=f"{file} changed on disk since it was loaded — reload it first")
    target = path.resolve() if path.exists() else path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.viewer-tmp")
    tmp.write_text(text)
    if target.exists():
        shutil.copymode(target, tmp)
    else:
        os.chmod(tmp, 0o600 if target.name == ".env" else 0o644)
    if current != "missing":
        hist = SETTINGS_HISTORY_DIR / project
        hist.mkdir(parents=True, exist_ok=True)
        stem = file.replace("/", "__")
        snap = hist / f"{stem}.{time.strftime('%Y%m%dT%H%M%S')}"
        snap.write_text(old)
        os.chmod(snap, 0o600)
        for stale in sorted(hist.glob(f"{stem}.*"))[:-_SETTINGS_KEEP]:
            stale.unlink(missing_ok=True)
    os.replace(tmp, target)


# -- .env files --

def _env_value(rest: str) -> tuple[str, int, int]:
    """The value of the text after '=' the way python-dotenv reads it, and the (start, end)
    of its source in rest. What follows end (an inline # comment) survives a rewrite."""
    start = len(rest) - len(rest.lstrip())
    s = rest[start:]
    if s[:1] in ("'", '"'):
        quote, i, out = s[0], 1, []
        while i < len(s) and s[i] != quote:
            if quote == '"' and s[i] == "\\" and i + 1 < len(s):
                out.append({"n": "\n", "t": "\t", "r": "\r"}.get(s[i + 1], s[i + 1]))
                i += 2
                continue
            out.append(s[i])
            i += 1
        return "".join(out), start, start + min(i + 1, len(s))
    m = re.search(r"(?:^|\s)#", s)
    value = (s[:m.start()] if m else s).rstrip()
    return value, start, start + len(value)


def _env_quote(value: str) -> str:
    if re.fullmatch(r"[\w@%+=:,./~\-{}?&!*\[\]]*", value):
        return value
    if "'" not in value:
        return f"'{value}'"  # single quotes: no escapes, no ${VAR} expansion
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _mask(value: str) -> str:
    return "" if not value else "…" + value[-4:] if len(value) >= 12 else "•" * 6


def _env_items(text: str) -> list[dict[str, Any]]:
    """The page's view of a .env, in file order: headings ("# -- Title ---"), notes (a comment
    block on its own) and entries (KEY=value, or "# KEY=value" commented out) carrying the comment
    lines right above them as help. Secret values are masked."""
    items: list[dict[str, Any]] = []
    block: list[str] = []

    def flush() -> None:
        if block:
            items.append({"type": "note", "text": "\n".join(block)})
            block.clear()

    for n, line in enumerate(text.split("\n")):
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        m = _ENV_LINE_RE.match(line)
        if m:
            value, _, end = _env_value(m["rest"])
            secret = bool(_SECRET_RE.search(m["key"]))
            items.append({
                "type": "entry", "line": n, "key": m["key"], "active": not m["hash"], "secret": secret,
                "value": None if secret else value, "hint": _mask(value) if secret else None, "set": bool(value),
                "help": "\n".join(block), "inline": m["rest"][end:].strip().lstrip("#").strip(),
            })
            block.clear()
        elif (h := _ENV_HEADING_RE.match(stripped)):
            flush()
            if h["title"]:
                items.append({"type": "heading", "text": h["title"]})
        elif stripped.startswith("#"):
            block.append(re.sub(r"^#\s?", "", stripped))
        else:
            flush()
            items.append({"type": "note", "text": line, "raw": True})  # a line python-dotenv skips
    flush()
    return items


def _env_example_keys(root: Path) -> list[dict[str, str]]:
    """Variables the project's .env.example documents, for the page's "add a variable" list."""
    text, _ = _read_config(root / ".env.example")
    seen: dict[str, str] = {}
    for item in _env_items(text):
        if item["type"] == "entry" and item["key"] not in seen:
            seen[item["key"]] = item["help"] or item["inline"]
    return [{"key": k, "help": h} for k, h in seen.items()]


class EnvEdit(BaseModel):
    line: int
    key: str
    value: str | None = None  # None: keep the value
    active: bool | None = None  # False: comment the line out
    delete: bool = False


class EnvAdd(BaseModel):
    key: str
    value: str = ""
    active: bool = True


def _check_env_value(key: str, value: str) -> None:
    if not _ENV_KEY_RE.match(key):
        raise HTTPException(status_code=400, detail=f"{key!r} is not a valid variable name")
    if "\n" in value or "\r" in value or "\0" in value:
        raise HTTPException(status_code=400, detail=f"{key}: a value must be a single line")


def _env_apply(text: str, edits: list[EnvEdit], adds: list[EnvAdd]) -> str:
    lines = text.split("\n")
    drop: set[int] = set()
    for e in edits:
        m = _ENV_LINE_RE.match(lines[e.line]) if 0 <= e.line < len(lines) else None
        if not m or m["key"] != e.key:
            raise HTTPException(status_code=409, detail=f"line {e.line + 1} is no longer {e.key} — reload the file")
        if e.delete:
            drop.add(e.line)
            continue
        rest = m["rest"]
        if e.value is not None:
            _check_env_value(e.key, e.value)
            _, start, end = _env_value(rest)
            tail = rest[end:]
            rest = rest[:start] + _env_quote(e.value) + (" " + tail if tail.startswith("#") else tail)
        active = not m["hash"] if e.active is None else e.active
        lines[e.line] = f"{m['lead']}{'' if active else '# '}{m['export'] or ''}{e.key}{m['sep']}{rest}"
    kept = [line for n, line in enumerate(lines) if n not in drop]
    out = "\n".join(kept)
    if adds:
        set_keys = {m["key"]: n for n, line in enumerate(kept) if (m := _ENV_LINE_RE.match(line)) and not m["hash"]}
        new = []
        for a in adds:
            _check_env_value(a.key, a.value)
            if a.active and a.key in set_keys:
                raise HTTPException(status_code=400, detail=f"{a.key} is already set on line {set_keys[a.key] + 1}")
            new.append(f"{'' if a.active else '# '}{a.key}={_env_quote(a.value)}")
        out = (out.rstrip("\n") + "\n" if out.strip() else "") + "\n".join(new) + "\n"
    return out


def _apply_viewer_env(old: dict[str, str | None], path: Path) -> list[str]:
    """Bring this process in line with the viewer .env just saved, the way load_dotenv would
    have at start-up (a variable the shell set wins). Returns the changed keys that only a
    restart applies."""
    global LLM_MODEL
    new = dotenv_values(path)
    restart = []
    for key in set(old) | set(new):
        if key in _BASE_ENV or old.get(key) == new.get(key):
            continue
        if new.get(key) is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = new[key]
        if key in _VIEWER_RESTART_KEYS:
            restart.append(key)
    LLM_MODEL = os.environ.get("VIEWER_LLM_MODEL", "azure/gpt-4.1")
    return restart


# -- YAML files: talkbench.yaml through talk-bench's own ProjectConfig, agent and provision YAMLs --

@cache
def _tb_project_config() -> Any | None:
    _tb_matching()  # puts the checkout's talk_bench_core on sys.path
    try:
        from talk_bench_core.project_config import ProjectConfig
    except Exception:
        return None
    return ProjectConfig


def _project_yaml_check(text: str) -> list[str]:
    """Validate talkbench.yaml with talk-bench's ProjectConfig (unknown fields inside a block are
    errors, unknown top-level keys are dropped with a warning). Returns the warnings."""
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise HTTPException(status_code=400, detail=f"not valid YAML: {e}")
    if doc is None:
        doc = {}
    if not isinstance(doc, dict):
        raise HTTPException(status_code=400, detail="talkbench.yaml must be a mapping")
    pc = _tb_project_config()
    if pc is None:
        return ["talk-bench's ProjectConfig could not be loaded, so this was only checked as YAML"]
    known = {f.alias or name for name, f in pc.model_fields.items()}
    warnings = [f"unknown top-level key {k!r}: talk-bench ignores it" for k in sorted(set(doc) - known, key=str)]
    try:
        pc.model_validate(doc)
    except Exception as e:
        errors = e.errors() if hasattr(e, "errors") else []
        lines = [f"{'.'.join(str(p) for p in err['loc']) or '(file)'}: {err['msg']}" for err in errors] or [str(e)]
        raise HTTPException(status_code=400, detail="talkbench.yaml is not valid:\n" + "\n".join(lines))
    return warnings


def _provision_fields(root: Path) -> list[str]:
    """ProvisionConfig's fields, read from talkdesk_agent's provisioner.py without importing it."""
    src = root / "libs" / "talkdesk_agent" / "src" / "talkdesk_agent" / "provisioner.py"
    try:
        tree = ast.parse(src.read_text())
    except (OSError, SyntaxError):
        return []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "ProvisionConfig":
            return [s.target.id for s in node.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)]
    return []


def _provision_yaml(text: str) -> dict[str, Any]:
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise HTTPException(status_code=400, detail=f"not valid YAML: {e}")
    if not isinstance(doc, dict):
        raise HTTPException(status_code=400, detail="a provisioning config must be a YAML mapping")
    missing = [k for k in ("agent_name", "api_base_url") if not doc.get(k)]
    if missing:
        raise HTTPException(status_code=400, detail=f"missing required field(s): {', '.join(missing)}")
    return doc


def _yaml_text_check(kind: str, text: str) -> list[str]:
    if len(text) > 400_000:
        raise HTTPException(status_code=413, detail="file is too large")
    if kind == "project":
        return _project_yaml_check(text)
    if kind == "agent":
        _parse_config_text(text)
        return []
    doc = _provision_yaml(text)
    fields = _provision_fields(_settings_projects().get(TALKDESK_PROJECT, BASE_DIR))
    return [f"unknown field {k!r}: talkdesk-agent ignores it" for k in doc if fields and k not in fields]


def _yaml_rt():
    from ruamel.yaml import YAML

    y = YAML()  # round-trip mode: comments, key order and quoting survive
    y.preserve_quotes = True
    y.width = 4096
    y.indent(mapping=2, sequence=2, offset=0)
    return y


def _rt_load(text: str):
    from ruamel.yaml.comments import CommentedMap

    try:
        doc = _yaml_rt().load(text)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"not valid YAML: {e}")
    if doc is None:
        doc = CommentedMap()
    if not isinstance(doc, CommentedMap):
        raise HTTPException(status_code=400, detail="the file must be a YAML mapping")
    return doc


def _rt_dump(doc, original: str) -> str:
    buf = io.StringIO()
    _yaml_rt().dump(doc, buf)
    out = buf.getvalue()
    if not doc:
        out = ""
    trail = original[len(original.rstrip("\n")):] or "\n"  # ruamel drops trailing blank lines
    return out.rstrip("\n") + trail


def _post_comment(m, key):
    item = m.ca.items.get(key)
    return item[2] if item and len(item) > 2 else None


def _last_leaf(m, key):
    """For a mapping value the comment lines below an entry sit on its deepest last key."""
    value = m.get(key)
    while hasattr(value, "ca") and isinstance(value, dict) and len(value):
        m, key = value, next(reversed(value))
        value = m[key]
    return m, key


def _append_post(m, key, lines: str) -> None:
    from ruamel.yaml.error import CommentMark
    from ruamel.yaml.tokens import CommentToken

    tok = _post_comment(m, key)
    if tok is None:
        m.ca.items.setdefault(key, [None, None, None, None])[2] = CommentToken("\n" + lines, CommentMark(0), None)
    else:
        tok.value = tok.value + lines


def _yaml_put(m, key, value) -> None:
    """Add a new key at the end of mapping m: the comment lines that followed the old last
    entry (usually the next block's header) move below the new one."""
    last = next(reversed(m), None) if len(m) else None
    m[key] = value
    if last is None:
        return
    lm, lk = _last_leaf(m, last)
    tok = _post_comment(lm, lk)
    if tok is None:
        return
    head, _, tail = tok.value.partition("\n")
    if tail.strip():
        tok.value = head + "\n"
        _append_post(*_last_leaf(m, key), tail)


def _yaml_pop(m, key, carry: str = "") -> str:
    """Delete m[key], keeping the comment lines below it (its own end-of-line comment goes with
    it): they move below the entry before, or above the new first one. Returns them when m is
    left empty, for the caller to place."""
    keys = list(m)
    i = keys.index(key)
    lm, lk = _last_leaf(m, key)
    tok = _post_comment(lm, lk)
    tail = (tok.value.partition("\n")[2] if tok else "") + carry
    m.ca.items.pop(key, None)
    del m[key]
    if not tail.strip():
        return ""
    if i > 0:
        _append_post(*_last_leaf(m, keys[i - 1]), tail)
        return ""
    if len(m):
        lines = [re.sub(r"^#\s?", "", ln.strip()) for ln in tail.strip("\n").split("\n")]
        m.yaml_set_comment_before_after_key(next(iter(m)), before="\n".join(lines), indent=getattr(m.lc, "col", 0) or 0)
        return ""
    return tail


def _yaml_set_path(doc, path: list[str], value: Any) -> None:
    from ruamel.yaml.comments import CommentedMap
    from ruamel.yaml.scalarstring import DoubleQuotedScalarString, SingleQuotedScalarString

    node = doc
    for i, k in enumerate(path[:-1]):
        child = node.get(k)
        if not isinstance(child, CommentedMap):
            nested = value
            for kk in reversed(path[i + 1:]):
                nested = CommentedMap([(kk, nested)])
            if k in node:
                node[k] = nested  # a scalar or null block, e.g. `evaluation:` with nothing under it
            else:
                _yaml_put(node, k, nested)
            return
        node = child
    key = path[-1]
    if key not in node:
        _yaml_put(node, key, value)
        return
    old = node[key]
    if isinstance(value, str) and isinstance(old, (DoubleQuotedScalarString, SingleQuotedScalarString)):
        value = type(old)(value)  # keep the quoting the file used
    node[key] = value


def _yaml_unset_path(doc, path: list[str]) -> None:
    chain, node = [doc], doc
    for k in path[:-1]:
        node = node.get(k) if isinstance(node, dict) else None
        if not isinstance(node, dict):
            return
        chain.append(node)
    if path[-1] not in node:
        return
    carry = _yaml_pop(node, path[-1])
    # a block the unset left empty goes too ("user_persona: {}" would read as a choice)
    for i in range(len(chain) - 1, 0, -1):
        if len(chain[i]):
            if carry:
                _append_post(*_last_leaf(chain[i], next(reversed(chain[i]))), carry)
            return
        carry = _yaml_pop(chain[i - 1], path[i - 1], carry)


def _scalar_end(line: str, col: int) -> int | None:
    """Where the scalar token starting at col ends on its line (None: it is not a one-line scalar)."""
    q = line[col:col + 1]
    if q in ("|", ">", "[", "{", "&", "*", "!", ""):
        return None
    if q in ("'", '"'):
        i = col + 1
        while i < len(line):
            if q == '"' and line[i] == "\\":
                i += 2
                continue
            if line[i] == q:
                if q == "'" and line[i + 1:i + 2] == "'":
                    i += 2
                    continue
                return i + 1
            i += 1
        return None
    m = re.compile(r"\s#").search(line, col)
    return len((line[:m.start()] if m else line).rstrip())


def _yaml_scalar(value: Any, quote: str) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    value = str(value)
    if quote == "'":
        return "'" + value.replace("'", "''") + "'"
    plain = quote != '"' and re.fullmatch(r"[\w./@~+-][\w./@~+:,=-]*", value) and yaml.safe_load(value) == value
    return value if plain else json.dumps(value, ensure_ascii=False)


def _yaml_edit(text: str, changes: list[tuple[list[str], Any]]) -> str:
    """Apply (path, value) changes (value None: remove the key) to a YAML text. A new value for an
    existing one-line scalar is written over the old one on its line, so the rest of the line (an
    aligned # comment) stays as it was; adding and removing keys goes through ruamel.yaml."""
    from ruamel.yaml.comments import CommentedMap

    doc, lines, rest = _rt_load(text), text.split("\n"), []
    for path, value in changes:
        node = doc
        for k in path[:-1]:
            node = node.get(k) if isinstance(node, CommentedMap) else None
        key, end = path[-1], None
        if (value is not None and not isinstance(value, (dict, list)) and isinstance(node, CommentedMap)
                and key in node and not isinstance(node[key], (dict, list))):
            row, col = node.lc.value(key)
            end = _scalar_end(lines[row], col)
        if end is None:
            rest.append((path, value))
            continue
        lines[row] = lines[row][:col] + _yaml_scalar(value, lines[row][col]) + lines[row][end:]
    text = "\n".join(lines)
    if not rest:
        return text
    doc = _rt_load(text)
    for path, value in rest:
        _yaml_unset_path(doc, path) if value is None else _yaml_set_path(doc, path, value)
    return _rt_dump(doc, text)


class YamlChange(BaseModel):
    path: list[str]
    value: Any = None  # None: remove the key (talk-bench's default applies)


# -- endpoints --

def _settings_file_payload(project: str, file: str) -> dict[str, Any]:
    path, kind = _settings_path(project, file)
    text, version = _read_config(path)
    out: dict[str, Any] = {
        "project": project, "file": file, "kind": kind, "path": str(path),
        "exists": version != "missing", "version": version,
    }
    if kind == "env":
        root = path.parent
        out.update(items=_env_items(text), example_keys=_env_example_keys(root))
        if project == VIEWER_PROJECT:
            out["applies"] = "Applies at once; VIEWER_DATA_DIR needs a viewer restart. A variable set in the shell that started the viewer wins over this file."
        else:
            out["applies"] = "Read by every test or provisioning started after the save."
        return out
    out["text"] = text
    try:
        out["warnings"] = _yaml_text_check(kind, text) if text.strip() else []
        out["error"] = None
    except HTTPException as e:
        out["warnings"], out["error"] = [], e.detail
    if kind == "project":
        pc = _tb_project_config()
        out["schema"] = pc.model_json_schema(by_alias=True) if pc else None
        try:
            doc = yaml.safe_load(text) or {}
        except yaml.YAMLError:
            doc = None
        out["doc"] = json.loads(json.dumps(doc, default=str)) if isinstance(doc, dict) else None
        out["suggest"] = _project_suggestions()
    return out


def _project_suggestions() -> dict[str, list[str]]:
    """Values written for each key in the projects' talkbench.yaml files, commented-out
    alternatives included — the form's suggestions for its text fields."""
    out: dict[str, set[str]] = {}
    for name, root in _settings_projects().items():
        if name == VIEWER_PROJECT:
            continue
        text, _ = _read_config(root / "talkbench.yaml")
        for m in re.finditer(r"^\s*#?\s*([a-z_]+):[ \t]+([^\s#'\"]\S*|'[^'\n]*'|\"[^\"\n]*\")[ \t]*(?:#.*)?$", text, re.M):
            out.setdefault(m[1], set()).add(m[2].strip("'\""))
    return {k: sorted(v) for k, v in out.items()}


@app.get("/api/settings")
def api_settings(request: Request):
    projects = []
    for name, root in _settings_projects().items():
        files = [{"file": ".env", "kind": "env", "exists": (root / ".env").is_file()}]
        if name != VIEWER_PROJECT:
            files.insert(0, {"file": "talkbench.yaml", "kind": "project", "exists": (root / "talkbench.yaml").is_file()})
            for s in _sample_configs(root):
                files.append({"file": f"samples/{s['file']}", "kind": "agent", "exists": True,
                              "name": s.get("name"), "module": s.get("module")})
        projects.append({"name": name, "root": str(root), "files": files})
    return {"local": _admin_allowed(request), "admin_note": _admin_note(), "projects": projects}


@app.get("/api/settings/file")
def api_settings_file(project: str = Query(...), file: str = Query(...)):
    return _settings_file_payload(project, file)


class SettingsSaveBody(BaseModel):
    project: str
    file: str
    version: str | None = None  # None: create a file that must not exist yet
    text: str | None = None  # YAML files: the whole new text
    changes: list[YamlChange] | None = None  # talkbench.yaml: form edits applied to the file as it is
    env_edits: list[EnvEdit] = []
    env_adds: list[EnvAdd] = []


@app.post("/api/settings/file")
def api_settings_save(body: SettingsSaveBody, request: Request):
    _require_local(request)
    path, kind = _settings_path(body.project, body.file)
    with _settings_lock:
        text, current = _read_config(path)
        if body.version is None and current != "missing":
            raise HTTPException(status_code=409, detail=f"{body.file} already exists")
        if kind == "env":
            old = dotenv_values(path) if path.is_file() else {}
            new_text = _env_apply(text, body.env_edits, body.env_adds)
        elif body.changes is not None and kind == "project":
            if not all(ch.path and all(p for p in ch.path) for ch in body.changes):
                raise HTTPException(status_code=400, detail="invalid field path")
            new_text = _yaml_edit(text, [(ch.path, ch.value) for ch in body.changes])
        elif body.text is not None:
            new_text = body.text
        else:
            raise HTTPException(status_code=400, detail="nothing to save")
        warnings = [] if kind == "env" else _yaml_text_check(kind, new_text)
        _write_config(body.project, body.file, path, new_text, body.version)
        restart = _apply_viewer_env(old, path) if kind == "env" and body.project == VIEWER_PROJECT else []
    return {**_settings_file_payload(body.project, body.file), "saved_warnings": warnings, "restart": restart}


# ---- Talkdesk provisioning and the MCP server, run in talk-bench-talkdesk ----
#
# The steps of talk-bench-talkdesk's README, Step 3: an MCP server for the domain, reachable from
# Talkdesk (`talkdesk-mcp-server --source S --domain D --ngrok`), then
# `talkdesk-agent provision --config samples/provision/<x>.yaml`, which creates the MCP server record
# and the agent system and prints its agent_system_id; that id then goes into the agent YAML a test
# runs (agent.params.agent_system_id). Like `talkdesk-agent generate`, the preview patches the template
# without any API call, but into a copy (see _TD_PREVIEW); provision, like the CLI, writes the patched
# template back to libs/talkdesk_agent/templates. Both load talk-bench-talkdesk/.env (TALKDESK_ACCOUNT_ID /
# OAUTH_PATH / TOKEN_URL / MCP_URL, NGROK_AUTHTOKEN). Processes started here get their own process
# group and survive a viewer restart; their logs live under <data dir>/.talkdesk_jobs/<id>/.

TD_JOBS_DIR = DATA_DIR / ".talkdesk_jobs"
_td_jobs: dict[str, dict[str, Any]] = {}
_td_lock = threading.Lock()
_td_loaded = False
_TD_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_TD_RESULT_RES = {
    "agent_system_id": re.compile(r"Agent System ID:\s*(\S+)"),
    "mcp_server_id": re.compile(r"MCP server created\. ID:\s*(\S+)"),
    "agent_name": re.compile(r"Agent Name:\s*(.+?)\s*$", re.M),
    "url": re.compile(r"ngrok URL:\s*(\S+)"),
    "local_url": re.compile(r"Starting MCP Streamable HTTP server on (\S+)"),
}


def _td_root() -> Path:
    root = _settings_projects().get(TALKDESK_PROJECT)
    if root is None:
        raise HTTPException(status_code=404, detail="no talk-bench-talkdesk project in the checkout")
    return root


def _td_cli(root: Path, script: str) -> list[str]:
    uv = _uv_bin()
    if uv:
        return [uv, "run", script]
    shim = root / ".venv" / "bin" / script
    if shim.is_file():
        return [str(shim)]
    raise HTTPException(status_code=500, detail=f"neither uv nor {shim} was found")


def _td_env_values(root: Path) -> dict[str, str]:
    return {k: v for k, v in dotenv_values(root / ".env").items() if v is not None} if (root / ".env").is_file() else {}


def _td_mcp_domains(root: Path) -> dict[str, list[str]]:
    """The --domain choices of talkdesk-mcp-server per --source, read from its backends.py."""
    src = root / "apps" / "talkdesk_mcp_server" / "src" / "talkdesk_mcp_server" / "backends.py"
    out = {"talk_bench": [], "tau2": []}
    try:
        tree = ast.parse(src.read_text())
    except (OSError, SyntaxError):
        return out
    names = {"_TALK_BENCH_DOMAINS": "talk_bench", "_TAU2_DOMAINS": "tau2"}
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0] if isinstance(node, ast.Assign) else None
        if isinstance(target, ast.Name) and target.id in names and isinstance(node.value, ast.Call) and node.value.args:
            try:
                out[names[target.id]] = sorted(ast.literal_eval(node.value.args[0]))
            except ValueError:
                pass
    return out


def _td_load() -> None:
    global _td_loaded
    if _td_loaded:
        return
    _td_loaded = True
    if TD_JOBS_DIR.is_dir():
        for d in TD_JOBS_DIR.iterdir():
            job = _load_json(d / "job.json")
            if isinstance(job, dict) and job.get("id") == d.name:
                _td_jobs[d.name] = job


def _td_save(job: dict[str, Any]) -> None:
    d = TD_JOBS_DIR / job["id"]
    d.mkdir(parents=True, exist_ok=True)
    _write_json(d / "job.json", {k: v for k, v in job.items() if not k.startswith("_")})


def _td_log(job_id: str) -> Path:
    return TD_JOBS_DIR / job_id / "log.txt"


def _td_scan(job: dict[str, Any]) -> None:
    """Pick what the log says so far: ids printed by provision, the URLs an MCP server serves on
    (printed at its start: its log grows with every tool call, so only the head is read)."""
    try:
        with _td_log(job["id"]).open("rb") as f:
            text = f.read(65536 if job["kind"] == "mcp" else -1).decode("utf-8", errors="replace")
    except OSError:
        return
    for key, rx in _TD_RESULT_RES.items():
        if (m := rx.search(text)):
            job.setdefault("result", {})[key] = m[1]
    if job["kind"] == "provision" and (res := job.get("result") or {}).get("agent_system_id"):
        _remember_agent_system_names({res["agent_system_id"]: res.get("agent_name") or job.get("agent_name")})
    if job["kind"] == "provision" and job["status"] in ("error", "interrupted"):
        errs = re.findall(r"^Error: (.+)$", text, re.M)
        job["error"] = errs[-1][:500] if errs else job.get("error")


def _td_settle(job: dict[str, Any], code: int | None) -> None:
    job["finished"] = time.time()
    job["exit_code"] = code
    if job["kind"] == "mcp":
        job["status"] = "stopped"
    elif code == 0:
        job["status"] = "done"
    else:
        job["status"] = "error" if code is not None else "interrupted"
    _td_scan(job)
    if job["kind"] == "provision" and job["status"] != "done" and not job.get("error"):
        job["error"] = _last_log_lines(_td_log(job["id"]))
    _td_save(job)


def _td_watch(job_id: str, proc: subprocess.Popen) -> None:
    code = proc.wait()
    with _td_lock:
        _td_settle(_td_jobs[job_id], code)


def _td_refresh() -> None:
    """Settle jobs whose process ended while no watcher was waiting (a viewer restart)."""
    with _td_lock:
        _td_load()
        for job in _td_jobs.values():
            if job["status"] == "running":
                if not job.get("_watched") and not _pid_alive(job.get("pid")):
                    _td_settle(job, None)
                else:
                    _td_scan(job)


def _td_start(kind: str, cmd: list[str], root: Path, config_text: str | None = None, **fields: Any) -> dict[str, Any]:
    job = {
        "id": uuid.uuid4().hex[:12], "kind": kind, "status": "running", "started": time.time(),
        "finished": None, "exit_code": None, "pid": None, "cmd": cmd, "cwd": str(root), "result": {},
        "error": None, **fields,
    }
    d = TD_JOBS_DIR / job["id"]
    d.mkdir(parents=True, exist_ok=True)
    if config_text is not None:
        (d / "config.yaml").write_text(config_text)
        cmd[cmd.index("@config")] = str(d / "config.yaml")
    with _td_log(job["id"]).open("ab") as log:
        log.write(f"$ cd {shlex.quote(str(root))} && {shlex.join(cmd)}\n\n".encode())
        log.flush()
        try:
            proc = subprocess.Popen(
                cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                env=_child_env(), start_new_session=True,
            )
        except OSError as e:
            raise HTTPException(status_code=500, detail=f"could not start {cmd[0]}: {e}")
    job["pid"] = proc.pid
    with _td_lock:
        _td_jobs[job["id"]] = job
        _td_save(job)
        job["_watched"] = True  # not saved: after a restart the pid is polled instead
    threading.Thread(target=_td_watch, args=(job["id"], proc), daemon=True).start()
    return job


def _td_public(job: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in job.items() if not k.startswith("_")}


def _etime_start(etime: str) -> float | None:
    """When a process started, from ps's elapsed time ([[dd-]hh:]mm:ss)."""
    days, _, clock = etime.rpartition("-")
    try:
        parts = [int(x) for x in clock.split(":")]
        secs = sum(v * 60 ** i for i, v in enumerate(reversed(parts))) + int(days or 0) * 86400
    except ValueError:
        return None
    return time.time() - secs


def _argv_opt(argv: list[str], name: str, default: str) -> str:
    return argv[argv.index(name) + 1] if name in argv[:-1] else default  # talkdesk-mcp-server's own defaults


def _mcp_processes() -> list[dict[str, Any]]:
    """talkdesk-mcp-server processes on this Mac, one per process group (uv run + its python),
    with the options they were started with."""
    try:
        out = subprocess.run(["ps", *_PS_ALL, "pid=,pgid=,etime=,command="], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    groups: dict[int, dict[str, Any]] = {}
    members: dict[int, list[str]] = {}
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        pid, pgid, etime, command = int(parts[0]), int(parts[1]), parts[2], parts[3]
        members.setdefault(pgid, []).append(command)
        if "talkdesk-mcp-server" not in command or pid == os.getpid():
            continue
        argv = command.split()
        port = _argv_opt(argv, "--port", "3030")
        g = groups.setdefault(pgid, {"pgid": pgid, "pids": [], "started": _etime_start(etime)})
        g["pids"].append(pid)
        g.update(source=_argv_opt(argv, "--source", "talk_bench"), domain=_argv_opt(argv, "--domain", "airline"),
                 port=int(port) if port.isdigit() else 3030, ngrok="--ngrok" in argv)
    for pgid, g in groups.items():  # a group holding anything else (a shell) is stopped pid by pid
        g["own_group"] = all("talkdesk-mcp-server" in c for c in members.get(pgid, []))
    return list(groups.values())


def _mcp_probe(url: str, timeout: float) -> dict[str, Any]:
    """GET <url>/ of an MCP server: it answers with its name, talkdesk-mcp-<source>-<domain>."""
    req = urllib.request.Request(url.rstrip("/") + "/", headers={"Accept": "application/json", "ngrok-skip-browser-warning": "1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            info = json.loads(resp.read(65536) or b"{}")
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": f"HTTP {e.code}"}
    except Exception as e:
        return {"ok": False, "error": str(getattr(e, "reason", e))[:200]}
    name = str(info.get("name") or "") if isinstance(info, dict) else ""
    m = re.match(r"^talkdesk-mcp-(talk_bench|tau2)-(.+)$", name)
    return {"ok": True, "name": name, "source": m[1] if m else None, "domain": m[2] if m else None}


def _port_taken(port: int) -> bool:
    """Something already accepts connections on 127.0.0.1:<port>."""
    import socket
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def _next_mcp_port(servers: list[dict[str, Any]], start: int = 3030) -> int:
    """The first port from 3030 up that neither an MCP server nor anything else holds: the
    Provision page's default, so a second, third … server needs no port picking."""
    used = {s["port"] for s in servers}
    port = start
    while port < start + 200 and (port in used or _port_taken(port)):
        port += 1
    return port


def _mcp_servers() -> list[dict[str, Any]]:
    _td_refresh()
    by_pid = {j["pid"]: j for j in _td_jobs.values() if j["kind"] == "mcp" and j["status"] == "running"}
    servers = []
    for g in _mcp_processes():
        job = by_pid.get(g["pgid"])
        local = _mcp_probe(f"http://127.0.0.1:{g['port']}", 0.8)
        servers.append({
            **g, "job_id": job["id"] if job else None, "url": (job or {}).get("result", {}).get("url"),
            "serving": local.get("ok", False), "name": local.get("name"),
        })
    return servers


def _td_resolve(root: Path, doc: dict[str, Any]) -> list[dict[str, Any]]:
    """What talkdesk-agent will use for each setting: the YAML's value, else the .env fallback."""
    env = _td_env_values(root)
    rows = []
    for key, env_key in (("account_id", "TALKDESK_ACCOUNT_ID"), ("oauth_path", "TALKDESK_OAUTH_PATH"),
                         ("token_url", "TALKDESK_TOKEN_URL"), ("mcp_url", "TALKDESK_MCP_URL")):
        value, source = (doc.get(key), "yaml") if doc.get(key) else (env.get(env_key) or None, f".env {env_key}")
        row = {"key": key, "value": value, "source": source if value else None, "ok": bool(value) or key == "token_url"}
        if key == "oauth_path" and value:
            row["ok"] = (root / Path(str(value)).expanduser()).is_file()
            row["note"] = None if row["ok"] else "file not found next to talk-bench-talkdesk"
        if not value:
            row["note"] = "not set (YAML or .env)" if key != "token_url" else "not set: talkdesk_agent's default"
        rows.append(row)
    template = str(doc.get("template_name") or "airline-agent-template.json")
    found = (root / "libs" / "talkdesk_agent" / "templates" / template).is_file()
    rows.append({"key": "template_name", "value": template, "source": "yaml" if doc.get("template_name") else "default",
                 "ok": found, "note": None if found else "no such template in libs/talkdesk_agent/templates"})
    return rows


def _td_platform(url: str | None) -> str | None:
    host = urlsplit(str(url or "")).hostname or ""
    for tag, label in (("talkdeskqa", "QA"), ("talkdeskstg", "STG"), ("talkdeskapp", "PRD")):
        if tag in host:
            return label
    return None


@app.get("/api/talkdesk")
def api_talkdesk(request: Request):
    root = _td_root()
    _td_refresh()
    prov = root / "samples" / "provision"
    configs = []
    for f in sorted(prov.glob("*.y*ml")) if prov.is_dir() else []:
        try:
            doc = yaml.safe_load(f.read_text())
        except yaml.YAMLError:
            doc = None
        doc = doc if isinstance(doc, dict) else {}
        configs.append({"file": f"samples/provision/{f.name}", "agent_name": doc.get("agent_name"),
                        "platform": _td_platform(doc.get("api_base_url")), "template_name": doc.get("template_name")})
    templates = sorted(p.name for p in (root / "libs" / "talkdesk_agent" / "templates").glob("*.json"))
    agents = [{"file": f"samples/{s['file']}", "name": s.get("name"), "module": s.get("module")}
              for s in _sample_configs(root) if str(s.get("module") or "").startswith("talkdesk_agent.")]
    env = _td_env_values(root)
    jobs = sorted((_td_public(j) for j in _td_jobs.values()), key=lambda j: j["started"], reverse=True)
    servers = _mcp_servers()
    return {
        "local": _admin_allowed(request), "admin_note": _admin_note(), "root": str(root), "configs": configs, "templates": templates,
        "agent_samples": agents, "domains": _td_mcp_domains(root), "mcp_url": env.get("TALKDESK_MCP_URL"),
        "has_ngrok_token": bool(env.get("NGROK_AUTHTOKEN")), "servers": servers, "next_port": _next_mcp_port(servers),
        "jobs": jobs,
    }


@app.post("/api/talkdesk/check")
def api_talkdesk_check(body: ConfigTextBody):
    root = _td_root()
    doc = _provision_yaml(body.text)
    fields = _provision_fields(root)
    return {
        "agent_name": doc.get("agent_name"), "api_base_url": doc.get("api_base_url"),
        "platform": _td_platform(doc.get("api_base_url")), "resolved": _td_resolve(root, doc),
        "warnings": [f"unknown field {k!r}: talkdesk-agent ignores it" for k in doc if fields and k not in fields],
    }


# What `talkdesk-agent generate` prints, patched into a copy of the template: talkdesk_agent's
# _patch_template writes its result back to the template it read, and the bundled one is in git.
_TD_PREVIEW = """\
import json, os, shutil, sys, tempfile
from pathlib import Path
from dotenv import load_dotenv
from talkdesk_agent.provisioner import _TEMPLATES_DIR, ProvisionConfig, generate_template
load_dotenv(".env")
config = ProvisionConfig.from_yaml_and_env(yaml_path=Path(sys.argv[1]), env=dict(os.environ))
with tempfile.TemporaryDirectory() as tmp:
    copy = Path(tmp) / config.template_name
    shutil.copyfile(_TEMPLATES_DIR / config.template_name, copy)
    print(json.dumps(generate_template(config, template_path=copy), indent=2))
"""


@app.post("/api/talkdesk/generate")
def api_talkdesk_generate(body: ConfigTextBody, request: Request):
    """The template provision would deploy, with no API call and no file changed."""
    _require_local(request)
    root = _td_root()
    _provision_yaml(body.text)
    uv, python = _uv_bin(), root / ".venv" / "bin" / "python"
    launcher = [uv, "run", "python"] if uv else [str(python)] if python.is_file() else None
    if launcher is None:
        raise HTTPException(status_code=500, detail=f"neither uv nor {python} was found")
    TD_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", dir=TD_JOBS_DIR, delete=False) as f:
        f.write(body.text)
    try:
        proc = subprocess.run([*launcher, "-c", _TD_PREVIEW, f.name], cwd=root,
                              capture_output=True, text=True, timeout=180, env=_child_env())
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="the template preview did not finish in 3 minutes")
    finally:
        Path(f.name).unlink(missing_ok=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-12:])
        raise HTTPException(status_code=400, detail=tail or f"the template preview exited with {proc.returncode}")
    try:
        template = json.loads(proc.stdout)
    except ValueError:
        raise HTTPException(status_code=500, detail="the template preview printed no JSON")
    agents = template.get("agents") if isinstance(template, dict) else None
    tools = sum(len(a.get("tools") or []) for a in agents or [] if isinstance(a, dict))
    return {"json": json.dumps(template, indent=2, ensure_ascii=False), "agents": len(agents or []), "tools": tools}


class ProvisionBody(BaseModel):
    text: str
    file: str | None = None  # the samples/provision file the text came from, for the history


@app.post("/api/talkdesk/provision")
def api_talkdesk_provision(body: ProvisionBody, request: Request):
    _require_local(request)
    root = _td_root()
    doc = _provision_yaml(body.text)
    _td_refresh()
    with _td_lock:
        busy = [j for j in _td_jobs.values() if j["kind"] == "provision" and j["status"] == "running"]
    if busy:
        raise HTTPException(status_code=409, detail="a provisioning run is still going — wait for it to finish")
    job = _td_start(
        "provision", [*_td_cli(root, "talkdesk-agent"), "provision", "--config", "@config"], root,
        config_text=body.text, file=body.file, agent_name=str(doc.get("agent_name")),
        api_base_url=str(doc.get("api_base_url")), platform=_td_platform(doc.get("api_base_url")),
        mcp_url=doc.get("mcp_url") or _td_env_values(root).get("TALKDESK_MCP_URL"),  # for the agent YAML afterwards
    )
    return {"job": _td_public(job)}


_MCP_PUBLIC_MAX = 8  # servers a non-admin request may have running at once


class McpStartBody(BaseModel):
    source: str = "talk_bench"
    domain: str
    port: int = 3030
    ngrok: bool = True


@app.post("/api/talkdesk/mcp")
def api_talkdesk_mcp_start(body: McpStartBody, request: Request):
    # open to the public link too (the EC2 viewer is used through it): the server only runs
    # talkdesk-mcp-server for a known source/domain on a free port, bound to 127.0.0.1. The ngrok
    # tunnel stays admin-only: it would put a server on the internet under the account's domain.
    admin = _admin_allowed(request)
    if body.ngrok and not admin:
        raise HTTPException(status_code=403, detail="an ngrok tunnel can only be started at localhost on the viewer's host — start it without ngrok")
    root = _td_root()
    domains = _td_mcp_domains(root)
    if body.source not in domains:
        raise HTTPException(status_code=400, detail="source must be talk_bench or tau2")
    if domains[body.source] and body.domain not in domains[body.source]:
        raise HTTPException(status_code=400, detail=f"talkdesk-mcp-server serves no {body.source} domain {body.domain!r}")
    if not 1024 <= body.port <= 65535:
        raise HTTPException(status_code=400, detail="port must be between 1024 and 65535")
    running = _mcp_processes()
    if not admin and len(running) >= _MCP_PUBLIC_MAX:
        raise HTTPException(status_code=409, detail=(
            f"{len(running)} MCP servers are already running — stop one first (at most {_MCP_PUBLIC_MAX} from the public link)"))
    # any number of servers may run side by side, one port each (one per domain is enough: a server keeps
    # each conversation's DB apart); only the ngrok tunnel is one at a time, since every --ngrok server asks
    # the same account for its one default domain
    taken = next((s for s in running if s["port"] == body.port), None)
    if taken:
        raise HTTPException(status_code=409, detail=(
            f"port {body.port} already serves {taken['source']} · {taken['domain']} — pick another port (next free: {_next_mcp_port(running)})"))
    if _port_taken(body.port):
        raise HTTPException(status_code=409, detail=(
            f"port {body.port} is used by another program — pick another port (next free: {_next_mcp_port(running)})"))
    if body.ngrok and any(s["ngrok"] for s in running):
        raise HTTPException(status_code=409, detail=(
            "an MCP server with an ngrok tunnel is already running — only one tunnel at a time; start this one "
            "without --ngrok (enough for the local platform) or stop the other first"))
    cmd = [*_td_cli(root, "talkdesk-mcp-server"), "--source", body.source, "--domain", body.domain, "--port", str(body.port)]
    # without a tunnel only this host calls it: loopback, not the server's 0.0.0.0 default (ngrok keeps the
    # default, its agent may dial localhost over IPv6)
    job = _td_start("mcp", cmd + (["--ngrok"] if body.ngrok else ["--host", "127.0.0.1"]), root,
                    source=body.source, domain=body.domain, port=body.port, ngrok=body.ngrok)
    return {"job": _td_public(job)}


class McpStopBody(BaseModel):
    pgid: int


@app.post("/api/talkdesk/mcp/stop")
def api_talkdesk_mcp_stop(body: McpStopBody, request: Request):
    # open like start: it can only stop talkdesk-mcp-server processes (the list _mcp_processes reads)
    server = next((s for s in _mcp_processes() if s["pgid"] == body.pgid), None)
    if server is None:
        raise HTTPException(status_code=404, detail="that MCP server is not running")
    if body.pgid == os.getpgrp():
        raise HTTPException(status_code=400, detail="refusing to stop the viewer's own process group")

    def _signal(sig: int) -> None:
        if server["own_group"]:
            with contextlib.suppress(OSError):
                os.killpg(body.pgid, sig)
        for pid in server["pids"]:
            with contextlib.suppress(OSError):
                os.kill(pid, sig)

    _signal(signal.SIGTERM)

    def _force() -> None:
        time.sleep(5)
        if any(_pid_alive(p) for p in server["pids"]):
            _signal(signal.SIGKILL)

    threading.Thread(target=_force, daemon=True).start()
    return {"stopped": body.pgid}


class McpCheckBody(BaseModel):
    url: str


@app.post("/api/talkdesk/mcp/check")
def api_talkdesk_mcp_check(body: McpCheckBody, request: Request):
    _require_local(request)  # the server fetches the URL: not for anyone on the tunnel
    if urlsplit(body.url).scheme not in ("http", "https"):
        raise HTTPException(status_code=400, detail="the MCP URL must start with http:// or https://")
    return _mcp_probe(body.url, 8)


@app.get("/api/talkdesk/jobs/{job_id}")
def api_talkdesk_job(job_id: str, offset: int = 0):
    if not _TD_ID_RE.match(job_id):
        raise HTTPException(status_code=404, detail="no such job")
    _td_refresh()
    job = _td_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="no such job")
    log, next_offset = "", offset
    try:
        with _td_log(job_id).open("rb") as f:
            size = f.seek(0, 2)
            if offset > size:
                offset = 0
            f.seek(offset)
            chunk = f.read(_LOG_CHUNK)
            log, next_offset = chunk.decode("utf-8", errors="replace"), offset + len(chunk)
    except OSError:
        pass
    config = (TD_JOBS_DIR / job_id / "config.yaml")
    return {"job": _td_public(job), "log": log, "next_offset": next_offset,
            "config_text": config.read_text() if config.is_file() else None}


@app.delete("/api/talkdesk/jobs/{job_id}")
def api_talkdesk_job_delete(job_id: str, request: Request):
    _require_local(request)
    if not _TD_ID_RE.match(job_id):
        raise HTTPException(status_code=404, detail="no such job")
    _td_refresh()
    with _td_lock:
        job = _td_jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="no such job")
        if job["status"] == "running":
            raise HTTPException(status_code=409, detail="still running")
        _td_jobs.pop(job_id)
    shutil.rmtree(TD_JOBS_DIR / job_id, ignore_errors=True)
    return {"deleted": job_id}


class ApplyBody(BaseModel):
    file: str  # samples/<agent>.yaml of talk-bench-talkdesk
    agent_system_id: str
    mcp_url: str | None = None  # also set agent.mcp.server_url
    version: str | None = None


@app.post("/api/talkdesk/apply")
def api_talkdesk_apply(body: ApplyBody, request: Request):
    """Put a provisioned agent_system_id (and the MCP URL it was provisioned with) into an agent YAML."""
    _require_local(request)
    path, kind = _settings_path(TALKDESK_PROJECT, body.file)
    if kind != "agent":
        raise HTTPException(status_code=400, detail="pick an agent YAML from samples/")
    if not re.fullmatch(r"[\w\-]{3,100}", body.agent_system_id):
        raise HTTPException(status_code=400, detail="that does not look like an agent_system_id")
    with _settings_lock:
        text, version = _read_config(path)
        doc = yaml.safe_load(text)
        at = ["agent"] if isinstance(doc, dict) and isinstance(doc.get("agent"), dict) else []
        changes = [(at + ["params", "agent_system_id"], body.agent_system_id)]
        if body.mcp_url:
            changes.append((at + ["mcp", "server_url"], body.mcp_url))
        new_text = _yaml_edit(text, changes)
        _parse_config_text(new_text)
        _write_config(TALKDESK_PROJECT, body.file, path, new_text, body.version or version)
    return _settings_file_payload(TALKDESK_PROJECT, body.file)


_local_job_cache: dict[str, bool] = {}


def _is_local_job(job: dict[str, Any]) -> bool:
    """A test whose agent.yaml points a Talkdesk agent at the platform on this Mac."""
    jid = str(job.get("id") or "")
    if jid not in _local_job_cache:
        try:
            agent, _ = _parse_config_text((_job_dir(jid) / "agent.yaml").read_text())
            _local_job_cache[jid] = _is_local_platform(agent)
        except (OSError, HTTPException):
            _local_job_cache[jid] = False
    return _local_job_cache[jid]


# LLM calls page (#/llm): per-call models of the local AI Agent Platform, see app/llm_calls.py
from app.llm_calls import build_router as _build_llm_calls_router  # noqa: E402

app.include_router(_build_llm_calls_router(SimpleNamespace(
    api=LOCAL_AGENT_API, ensure_token=_ensure_local_token, require_local=_require_local, is_admin=_admin_allowed,
    jobs=lambda: list(_jobs.values()), public_job=_public_job, is_local_job=_is_local_job,
    data_dir=DATA_DIR, static_dir=STATIC_DIR,
    # the ai-agent-system checkout: its quarkus module .env holds the keys the model checks send
    platform_dir=Path(os.environ.get("VIEWER_AI_AGENT_SYSTEM_DIR") or BASE_DIR.parent / "ai-agent-system").expanduser(),
    proxy=LOCAL_LLM_PROXY, proxy_up=lambda: _tcp_open(LOCAL_LLM_PROXY, 1.0)[0],
)))


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


# Raw file access for audio playback and artifact inspection; supports Range requests.
app.mount("/data", PublicDataFiles(directory=DATA_DIR), name="data")
