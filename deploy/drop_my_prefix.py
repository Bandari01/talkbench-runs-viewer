#!/usr/bin/env python3
"""One-off (2026-12-18): rename the archive's `my-<agent>-…` runs to `<agent>-…`.

The Run test presets used to name every agent `my-…`, and talk-bench names a run dir after its agent.
This renames those run dirs, drops the prefix from the agent name the run's top-level JSON files record
(results.json, run_config.json, talk_bench_evaluation_result.json), and points the viewer's own records
(.test_jobs, .stars.json, .run_notes.json, .remote_uploads.json) at the new names. Mtimes are kept.
.deleted_runs.json is left alone: it lists the names Sync must skip in the checkouts.

Stop the viewer first; refuses while a test job is queued or running.
    python3 deploy/drop_my_prefix.py <data dir> [--dry-run]
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

RUN_RE = re.compile(r"^my-.+-\d+trials-")
# a renamed run's old name anywhere in a text file (not "…-my-…" inside another name)
OLD_NAME_RE = re.compile(r"(?<![A-Za-z0-9_.-])my-([A-Za-z0-9_.-]+-\d+trials-[A-Za-z0-9_.-]+)")
ACTIVE = {"queued", "running", "cancelling"}


def rewrite(path: Path, fn, dry: bool) -> bool:
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError):
        return False
    new = fn(text)
    if new == text:
        return False
    if not dry:
        st = path.stat()
        tmp = path.with_name(path.name + ".tmp-drop-my")
        tmp.write_text(new)
        os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
        tmp.replace(path)
    return True


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--dry-run"]
    dry = "--dry-run" in sys.argv[1:]
    if len(args) != 1:
        print(__doc__)
        return 2
    data = Path(args[0]).resolve()
    jobs = sorted((data / ".test_jobs").glob("*/job.json"))
    busy = [j.parent.name for j in jobs if (json.loads(j.read_text()).get("status") in ACTIVE)]
    if busy:
        print(f"test jobs still active: {', '.join(busy)} — wait for them to finish")
        return 1

    runs = sorted(p for p in data.iterdir() if p.is_dir() and RUN_RE.match(p.name))
    renamed: set[str] = set()
    for run in runs:
        new = run.with_name(run.name[3:])
        if new.exists():
            print(f"skip {run.name}: {new.name} exists")
            continue
        agents = set()
        for f, keys in (("results.json", ("agent_name",)), ("run_config.json", ("run_config", "agent", "name"))):
            try:
                v = json.loads((run / f).read_text())
                for k in keys:
                    v = v[k]
                if isinstance(v, str) and v.startswith("my-"):
                    agents.add(v)
            except (OSError, ValueError, KeyError, TypeError):
                pass

        def fix_run_file(text: str, old=run.name, new_name=new.name, agents=agents) -> str:
            text = text.replace(old, new_name)
            for a in agents:
                text = text.replace(json.dumps(a), json.dumps(a[3:]))
            return text

        for f in sorted(run.glob("*.json")):
            rewrite(f, fix_run_file, dry)
        if not dry:
            st = run.stat()
            run.rename(new)
            os.utime(new, ns=(st.st_atime_ns, st.st_mtime_ns))
        renamed.add(new.name)
        print(f"{run.name} -> {new.name}")

    def fix_names(text: str) -> str:
        return OLD_NAME_RE.sub(lambda m: m.group(1) if m.group(1) in renamed else m.group(0), text)

    def fix_job(text: str) -> str:
        text = fix_names(text)
        return re.sub(r'("agent_name": ")my-', r"\1", text)

    def fix_agent_yaml(text: str) -> str:
        return re.sub(r"^(\s*name:\s*[\"']?)my-", r"\1", text, count=1, flags=re.M)

    changed = []
    for j in jobs:
        if rewrite(j, fix_job, dry):
            changed.append(str(j.relative_to(data)))
        if rewrite(j.parent / "agent.yaml", fix_agent_yaml, dry):
            changed.append(str((j.parent / "agent.yaml").relative_to(data)))
    for name in (".stars.json", ".run_notes.json", ".remote_uploads.json"):
        if (data / name).is_file() and rewrite(data / name, fix_names, dry):
            changed.append(name)
    print(f"{'would rename' if dry else 'renamed'} {len(renamed)} runs; updated {len(changed)} viewer records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
