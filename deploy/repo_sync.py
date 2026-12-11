#!/usr/bin/env python3
"""Keep git checkouts current with their upstream branch, safely.

For each checkout: fetch, then fast-forward to the tracked upstream branch.
Uncommitted work is kept:
  * dirty files the update does not touch are left alone (plain --ff-only);
  * dirty files the update does touch are carried over with --autostash, but only
    after `git merge-tree` proves the carry-over merges cleanly;
  * anything else (local commits, a conflicting carry-over, an untracked file the
    update would overwrite) is skipped and reported — never forced.

On the EC2 host (--restart) it also restarts the services whose code changed;
restarts that would cut a running test are deferred to a later run. A checkout
its service hot-reloads (HOT_RELOADED) is not even pulled while a test runs.

Runs on the Mac from launchd (deploy/launchd/) and on EC2 from
talkbench-repo-sync.timer. Python 3.9+, stdlib only.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Which services to restart when a checkout changes, by checkout folder name.
# (path prefix → units); "" matches any change. Only used with --restart.
RESTARTS: dict[str, list[tuple[str, list[str]]]] = {
    "talkbench-runs-viewer": [
        ("app/", ["talkbench-viewer.service"]),
        ("pyproject.toml", ["talkbench-viewer.service"]),
        ("uv.lock", ["talkbench-viewer.service"]),
        ("tools/llm_proxy.py", ["talkbench-llm-proxy@*.service"]),
    ],
    "ai-ds-research": [
        ("talk-bench-talkdesk/", ["talkbench-mcp@*.service"]),
        ("talk-bench/", ["talkbench-mcp@*.service"]),
    ],
    # Quarkus dev mode hot-reloads small edits, but a pull of many commits (or a
    # pom change) leaves it half-reloaded — a restart is the dependable path.
    "ai-agent-system": [("", ["ai-agent-system.service"])],
}
# Restarting these mid-test kills the test; the viewer itself uses KillMode=process.
TEST_SENSITIVE = ("talkbench-mcp@", "ai-agent-system", "talkbench-llm-proxy@")
# Checkouts a running service reloads by itself (Quarkus dev mode recompiles changed
# sources on the next request), so deferring the restart is not enough: the pull
# itself waits until no test is running. On 2026-12-11 a mid-test pull of an
# openai-java major bump broke the build and every later trial got a 500.
HOT_RELOADED = ("ai-agent-system",)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class Git:
    def __init__(self, repo: Path, as_user: str | None):
        self.repo = repo
        self.prefix: list[str] = []
        if as_user:
            home = os.path.expanduser(f"~{as_user}")
            self.prefix = ["runuser", "-u", as_user, "--", "env", f"HOME={home}"]

    def run(self, *args: str, check: bool = True, timeout: int = 180) -> subprocess.CompletedProcess:
        p = subprocess.run(self.prefix + ["git", "-C", str(self.repo), *args],
                           capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        if check and p.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)}: {(p.stderr or p.stdout).strip()[:400]}")
        return p

    def out(self, *args: str) -> str:
        return self.run(*args).stdout.strip()


def sync_repo(repo: Path, as_user: str | None) -> dict:
    """Return {"state": ..., "changed": [...], "detail": ...}."""
    g = Git(repo, as_user)
    try:
        branch = g.out("symbolic-ref", "--short", "-q", "HEAD")
    except RuntimeError:
        return {"state": "skipped", "detail": "detached HEAD"}
    up = g.run("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", check=False).stdout.strip()
    if not up:
        return {"state": "skipped", "detail": f"{branch} has no upstream branch"}
    remote = up.split("/", 1)[0]
    g.run("fetch", "--quiet", "--prune", remote, timeout=300)
    head, target = g.out("rev-parse", "HEAD"), g.out("rev-parse", up)
    if head == target:
        return {"state": "current", "head": head[:9]}
    if g.run("merge-base", "--is-ancestor", target, head, check=False).returncode == 0:
        return {"state": "ahead", "head": head[:9], "detail": f"local commits not on {up}"}
    if g.run("merge-base", "--is-ancestor", head, target, check=False).returncode != 0:
        return {"state": "skipped", "detail": f"{branch} has diverged from {up}; needs a manual rebase/merge"}

    changed = [f for f in g.out("diff", "--name-only", head, target).splitlines() if f]
    status = g.run("status", "--porcelain=v1", "-z", "--untracked-files=all").stdout
    dirty, untracked = set(), set()
    for entry in status.split("\0"):
        if len(entry) > 3:
            (untracked if entry[:2] == "??" else dirty).add(entry[3:])
    added = {f for f in g.out("diff", "--name-only", "--diff-filter=A", head, target).splitlines() if f}
    if added & untracked:
        clash = sorted(added & untracked)
        return {"state": "skipped", "detail": f"untracked files would be overwritten: {', '.join(clash[:5])}"}

    overlap = sorted(dirty & set(changed))
    if overlap:
        # Snapshot the working tree as a commit (nothing on disk moves) and test-merge it.
        snap = g.out("stash", "create")
        mt = g.run("merge-tree", "--write-tree", "--no-messages", target, snap, check=False)
        if mt.returncode != 0:
            return {"state": "skipped",
                    "detail": f"local edits conflict with {up} in: {', '.join(overlap[:5])}"}
        stashes = g.out("stash", "list")
        g.run("merge", "--ff-only", "--autostash", "--quiet", target)
        conflicted = g.out("diff", "--name-only", "--diff-filter=U")
        if conflicted or g.out("stash", "list") != stashes:
            return {"state": "error", "changed": changed,
                    "detail": f"carrying local edits over failed ({conflicted or 'stash kept'}); fix by hand"}
    else:
        g.run("merge", "--ff-only", "--quiet", target)
    return {"state": "updated", "from": head[:9], "head": target[:9], "changed": changed,
            "kept_local_edits": overlap}


def tests_running() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8377/api/test/jobs", timeout=10) as r:
            jobs = json.load(r).get("jobs", [])
        if any(j.get("status") in ("running", "queued", "starting") for j in jobs):
            return True
    except Exception:
        pass
    return subprocess.run(["pgrep", "-f", "talk-bench (run|resume)"], capture_output=True).returncode == 0


def units_for(name: str, changed: list[str]) -> set[str]:
    units: set[str] = set()
    for prefix, us in RESTARTS.get(name, []):
        if any(f.startswith(prefix) for f in changed):
            units.update(us)
    return units


def expand(unit: str) -> list[str]:
    if "*" not in unit:
        return [unit]
    out = subprocess.run(["systemctl", "list-units", "--plain", "--no-legend", "--state=active", unit],
                         capture_output=True, text=True).stdout
    return [line.split()[0] for line in out.splitlines() if line.strip()]


def notify(title: str, msg: str) -> None:
    if sys.platform == "darwin":
        script = f"display notification {json.dumps(msg[:220])} with title {json.dumps(title)}"
        subprocess.run(["osascript", "-e", script], capture_output=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("repos", nargs="+", type=Path)
    ap.add_argument("--as-user", help="run git as this user (EC2: talkbench)")
    ap.add_argument("--restart", action="store_true", help="restart services whose code changed (EC2)")
    ap.add_argument("--state", type=Path, help="JSON file for status + deferred restarts")
    ap.add_argument("--notify", action="store_true", help="macOS notification when a checkout is skipped")
    a = ap.parse_args()

    state = {}
    if a.state and a.state.exists():
        try:
            state = json.loads(a.state.read_text())
        except ValueError:
            state = {}
    pending: set[str] = set(state.get("pending_restarts", []))
    results, problems = {}, []
    busy: bool | None = None  # tests_running(), asked once and only when needed
    for repo in a.repos:
        if repo.name in HOT_RELOADED:
            busy = tests_running() if busy is None else busy
        if repo.name in HOT_RELOADED and busy:
            r = {"state": "deferred", "detail": "a test is running; the service would hot-reload the pull mid-test"}
        else:
            try:
                r = sync_repo(repo.expanduser().resolve(), a.as_user)
            except Exception as e:  # network blips, auth, timeouts: report and move on
                r = {"state": "error", "detail": str(e)[:400]}
        r["at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        results[repo.name] = r
        line = f"{repo.name}: {r['state']}"
        if r["state"] == "updated":
            line += f" {r['from']}→{r['head']} ({len(r['changed'])} files"
            line += f", kept local edits in {len(r['kept_local_edits'])})" if r["kept_local_edits"] else ")"
            if a.restart:
                pending |= units_for(repo.name, r["changed"])
        if r.get("detail"):
            line += f" — {r['detail']}"
        log(line)
        if r["state"] in ("skipped", "error"):
            problems.append(line)

    if a.restart and pending:
        busy = tests_running() if busy is None else busy
        for unit in sorted(pending):
            if busy and unit.startswith(TEST_SENSITIVE):
                log(f"restart of {unit} deferred: a test is running")
                continue
            for u in expand(unit):
                p = subprocess.run(["systemctl", "restart", "--no-block", u], capture_output=True, text=True)
                log(f"restart {u}: {'ok' if p.returncode == 0 else p.stderr.strip()}")
            pending.discard(unit)

    if a.state:
        prev = state.get("repos", {})
        for name, r in results.items():  # keep the last update's details visible
            if r["state"] in ("current", "deferred") and prev.get(name, {}).get("last_update"):
                r["last_update"] = prev[name]["last_update"]
            elif r["state"] == "updated":
                r["last_update"] = {k: r[k] for k in ("at", "from", "head")}
        a.state.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.state.with_suffix(".tmp")
        tmp.write_text(json.dumps({"repos": results, "pending_restarts": sorted(pending)}, indent=2))
        tmp.replace(a.state)
    if problems and a.notify:
        notify("repo sync", "; ".join(problems))
    return 1 if any(r["state"] == "error" for r in results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
