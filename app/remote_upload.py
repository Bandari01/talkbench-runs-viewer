"""Copy finished runs from this viewer's data dir to another viewer's data dir over SSH.

Configured in .env (read on every request, so a Settings edit applies at once):
  VIEWER_UPLOAD_TARGET  ssh-host:/absolute/data/dir of the other viewer, e.g. talkbench-ec2:/var/lib/talkbench/data
  VIEWER_UPLOAD_NAME    label on the buttons (default: the ssh host)
  VIEWER_UPLOAD_URL     that viewer's address, for "open there" links (optional)
  VIEWER_UPLOAD_SUDO    1 = run the remote rsync/mv with sudo -n and give the run the data dir's owner

A run is rsynced into <data>/.incoming/<run> (a dotdir, so the other viewer never lists a half-copied
run, and on the same filesystem as <data>) and then renamed into place. An interrupted upload keeps
what it already sent: the next try rsyncs only the rest. Uploads run one at a time, in order.
"""
from __future__ import annotations

import contextlib
import json
import os
import pty
import re
import shlex
import signal
import subprocess
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

_SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30"]
_TARGET_RE = re.compile(r"^([A-Za-z0-9_.@-]+):(/[^\0]*)$")
_ACTIVE = ("queued", "running")
_EXISTS_CODE = 17  # the finalize script's exit code when the run is already there and replace is off


def config() -> dict[str, Any] | None:
    """The configured target, or None when uploads are off (the setting is unset or malformed)."""
    m = _TARGET_RE.match((os.environ.get("VIEWER_UPLOAD_TARGET") or "").strip())
    if not m:
        return None
    host, data = m.group(1), m.group(2).rstrip("/") or "/"
    return {
        "host": host,
        "data": data,
        "name": (os.environ.get("VIEWER_UPLOAD_NAME") or "").strip() or host,
        "url": (os.environ.get("VIEWER_UPLOAD_URL") or "").strip().rstrip("/") or None,
        "sudo": (os.environ.get("VIEWER_UPLOAD_SUDO") or "").strip().lower() in ("1", "true", "yes"),
    }


def _tree_size(run_dir: Path) -> tuple[int, dict[str, int]]:
    sizes: dict[str, int] = {}
    for f in run_dir.rglob("*"):
        if f.is_file() and not f.is_symlink():
            sizes[f.relative_to(run_dir).as_posix()] = f.stat().st_size
    return sum(sizes.values()), sizes


class Uploader:
    """The queue and each run's last upload, kept in <data dir>/.remote_uploads.json across restarts."""

    def __init__(self, data_dir: Path, state_file: Path):
        self.data_dir = data_dir
        self.state_file = state_file
        self.lock = threading.Lock()
        self.queue: deque[str] = deque()
        self.worker: threading.Thread | None = None
        self.proc: subprocess.Popen | None = None
        self.state: dict[str, dict[str, Any]] = {}
        try:
            self.state = json.loads(state_file.read_text())
        except (OSError, ValueError):
            pass
        for st in self.state.values():  # the viewer stopped mid-upload: the next try resumes it
            if st.get("status") in _ACTIVE:
                st.update(status="error", error="the viewer restarted during the upload — upload again to finish it")

    def _save(self) -> None:
        tmp = self.state_file.with_name(self.state_file.name + ".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, sort_keys=True))
        tmp.replace(self.state_file)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self.lock:
            return {k: dict(v) for k, v in self.state.items()}

    def enqueue(self, names: list[str], replace: bool, cfg: dict[str, Any]) -> None:
        with self.lock:
            for name in names:
                if self.state.get(name, {}).get("status") in _ACTIVE:
                    continue
                self.state[name] = {"status": "queued", "replace": replace, "target": f"{cfg['host']}:{cfg['data']}",
                                    "queued_at": time.time()}
                self.queue.append(name)
            self._save()
            if not (self.worker and self.worker.is_alive()):
                self.worker = threading.Thread(target=self._work, name="remote-upload", daemon=True)
                self.worker.start()

    def cancel(self, name: str) -> bool:
        with self.lock:
            st = self.state.get(name)
            if not st or st.get("status") not in _ACTIVE:
                return False
            if st["status"] == "queued":
                try:
                    self.queue.remove(name)
                except ValueError:
                    pass
            st.update(status="cancelled", finished_at=time.time())
            proc = self.proc if st.get("started_at") else None
            self._save()
        if proc and proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)  # rsync and the ssh it started
        return True

    def forget(self, name: str) -> None:
        """The run was deleted here: its upload record goes too (unless it is still going)."""
        with self.lock:
            if self.state.get(name, {}).get("status") not in _ACTIVE and self.state.pop(name, None) is not None:
                self._save()

    def _update(self, name: str, **kw: Any) -> bool:
        """False once the upload was cancelled, so the worker stops."""
        with self.lock:
            st = self.state.get(name)
            if not st or st.get("status") == "cancelled":
                return False
            st.update(kw)
            if "progress" not in kw or kw.get("status"):
                self._save()
            return True

    def _work(self) -> None:
        while True:
            with self.lock:
                if not self.queue:
                    self.worker = None
                    return
                name = self.queue.popleft()
                replace = bool(self.state.get(name, {}).get("replace"))
            try:
                self._upload(name, replace)
            except Exception as e:  # noqa: BLE001 — reported on the run, the queue goes on
                self._update(name, status="error", error=str(e)[:500], finished_at=time.time())

    def _run(self, name: str, argv: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)

    def _upload(self, name: str, replace: bool) -> None:
        cfg = config()
        if not cfg:
            raise RuntimeError("VIEWER_UPLOAD_TARGET is no longer set")
        run_dir = self.data_dir / name
        if not run_dir.is_dir():
            raise RuntimeError("the run is no longer in this viewer's archive")
        total, sizes = _tree_size(run_dir)
        if not self._update(name, status="running", started_at=time.time(), total=total, sent=0, progress=0.0,
                            phase="checking", target=f"{cfg['host']}:{cfg['data']}"):
            return
        host, data = cfg["host"], cfg["data"]
        sudo = "sudo -n " if cfg["sudo"] else ""
        q_data, q_name = shlex.quote(data), shlex.quote(name)
        stage = f"{data}/.incoming"
        # an rsync left receiving this run on the other host (a cancel, a dropped link, a viewer restart):
        # over EC2 Instance Connect it may never notice its client is gone, and would share the staging dir
        stale = f"{sudo}pkill -f {shlex.quote(f'[r]sync --server.* {stage}/{name}/')}; "

        # 1) already there? (checked first so an unwanted copy costs no transfer)
        r = self._run(name, ["ssh", *_SSH_OPTS, host,
                             f"test -d {q_data} || exit 3; {stale}{sudo}mkdir -p {shlex.quote(stage)}; "
                             f"test -e {q_data}/{q_name} && exit {_EXISTS_CODE}; exit 0"], timeout=120)
        if r.returncode == 3:
            raise RuntimeError(f"{data} does not exist on {host}")
        if r.returncode not in (0, _EXISTS_CODE):
            raise RuntimeError(_ssh_error(r, host))
        there = r.returncode == _EXISTS_CODE
        if there and not replace:
            self._update(name, status="exists", phase=None, finished_at=time.time(), progress=1.0)
            return

        # 2) rsync into the staging dir; -v lists each file as it goes, which gives the progress (on a
        # pseudo-terminal: into a pipe, rsync buffers that list until it ends).
        # Replacing: files unchanged since the copy already there are hard-linked from it, not sent again.
        if not self._update(name, phase="copying"):
            return
        argv = ["rsync", "-a", "-v", "-z", "--partial", "--delete", "--timeout=300", "-e", "ssh " + " ".join(_SSH_OPTS)]
        if cfg["sudo"]:
            argv += ["--rsync-path", "sudo -n rsync"]
        if there:
            argv += [f"--link-dest={data}/{name}"]
        argv += [f"{run_dir}/", f"{host}:{stage}/{name}/"]
        with self.lock:
            if self.state.get(name, {}).get("status") == "cancelled":
                return
            master, slave = pty.openpty()
            try:
                self.proc = proc = subprocess.Popen(argv, stdout=slave, stderr=subprocess.PIPE, text=True,
                                                    stdin=subprocess.DEVNULL, start_new_session=True)
            except BaseException:
                os.close(master)
                raise
            finally:
                os.close(slave)
        sent, last = 0, 0.0
        err_lines: deque[str] = deque(maxlen=20)
        threading.Thread(target=lambda: err_lines.extend(proc.stderr), daemon=True).start()
        with open(master, "r", encoding="utf-8", errors="replace", newline="") as out:
            try:
                for line in out:
                    size = sizes.get(line.rstrip("\r\n"))
                    if size is not None:
                        sent += size
                        if time.monotonic() - last > 1:
                            last = time.monotonic()
                            self._update(name, sent=sent, progress=round(sent / total, 4) if total else 1.0)
            except OSError:  # EIO: the terminal closes when rsync exits
                pass
        proc.wait()
        with self.lock:
            self.proc = None
            cancelled = self.state.get(name, {}).get("status") == "cancelled"
        if cancelled:
            with contextlib.suppress(Exception):  # stop the receiving rsync there too (see `stale`)
                self._run(name, ["ssh", *_SSH_OPTS, host, stale + "true"], timeout=120)
            return
        if proc.returncode:
            raise RuntimeError(f"rsync exited {proc.returncode}: " + " ".join(l.strip() for l in err_lines)[-400:])

        # 3) give it the data dir's owner and move it into place (the old copy aside first when replacing)
        if not self._update(name, phase="finishing", sent=total, progress=1.0):
            return
        aside = shlex.quote(f"{data}/.deleting-upload-{uuid.uuid4().hex[:12]}")
        staged = shlex.quote(f"{stage}/{name}")
        script = "set -e; "
        if cfg["sudo"]:
            script += f"{sudo}chown -R --reference={q_data} {staged}; "
        script += (f"if [ -e {q_data}/{q_name} ]; then "
                   + (f"{sudo}mv -T {q_data}/{q_name} {aside}; " if replace else f"exit {_EXISTS_CODE}; ")
                   + f"fi; {sudo}mv -T {staged} {q_data}/{q_name}; "
                   + (f"{sudo}rm -rf {aside}" if replace else "true"))
        r = self._run(name, ["ssh", *_SSH_OPTS, host, script], timeout=600)
        if r.returncode == _EXISTS_CODE:
            self._update(name, status="exists", phase=None, finished_at=time.time())
            return
        if r.returncode:
            raise RuntimeError(_ssh_error(r, host))
        self._update(name, status="done", phase=None, finished_at=time.time())


def _ssh_error(r: subprocess.CompletedProcess, host: str) -> str:
    msg = (r.stderr or r.stdout or "").strip().splitlines()
    tail = " ".join(msg[-3:])[-400:]
    if r.returncode == 255:
        return f"cannot reach {host} over SSH (an expired AWS SSO login?): {tail}"
    return f"exit {r.returncode} on {host}: {tail}"
