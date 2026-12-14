"""Score one finished trial with talk-bench's process audit, right after it ends.

talk-bench audits process compliance only once the whole run is over
(Runner._attach_process_compliance → process_audit.judge.score_run). The viewer runs this script
on each trial as soon as it finishes, so its verdict shows during the run. It picks the judge
model, temperature, rules and prompt version the way that runner method does, from the run's own
run_config.json, and writes its answers to the run's process_judge_cache.jsonl: the judge prompt
depends only on the trial's conversation and tool calls, so the end-of-run pass finds every
answer there and makes no second call.

Run in the checkout's venv, with the checkout as cwd and the test's environment:
    python process_audit_trial.py <trial dir> <run dir>
Prints one JSON line: the trial's summary, or {"error": ...}. Exit code 0 either way, 2 when the
run has the process audit off.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _load_env(cwd: Path) -> None:
    """The .env files the talk-bench CLI would load from this cwd, without overriding the environment."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for p in (cwd / ".env", cwd.parent / "talk-bench" / ".env"):
        if p.is_file():
            load_dotenv(p, override=False)


def main() -> int:
    trial, run_dir = Path(sys.argv[1]), Path(sys.argv[2])
    _load_env(Path.cwd())
    rc = json.loads((run_dir / "run_config.json").read_text()).get("run_config") or {}
    ec = rc.get("evaluation_config") or {}
    pc = ec.get("process_compliance") or {}
    if not pc.get("enabled"):
        print(json.dumps({"error": "process audit is off for this run"}))
        return 2

    from process_audit.judge import DEFAULT_JUDGE_PROMPT_VERSION, score_scenario
    from process_audit.llm import DEFAULT_JUDGE_MODEL, LiteLLMClient, LockedJudgeCache, resolve_llm_env_config

    # Same resolution as talk_bench.runner.runner.Runner._attach_process_compliance.
    env_cfg = resolve_llm_env_config()
    env_model = os.environ.get("PROCESS_AUDIT_LLM_MODEL", "").strip() or None
    env_temp_raw = os.environ.get("PROCESS_AUDIT_LLM_TEMPERATURE", "").strip()
    model = (pc.get("judge_model") or env_model or ec.get("judge_model")
             or (rc.get("llm_config") or {}).get("model") or DEFAULT_JUDGE_MODEL)
    temperature = env_cfg.temperature if env_temp_raw else ec.get("temperature")
    rules = pc.get("rules")
    rules_path = None if not rules or rules == "auto" else Path(rules)
    client = LiteLLMClient(model=model, temperature=temperature)

    report = score_scenario(
        trial, client=client, rules_path=rules_path,
        prompt_version=pc.get("prompt_version") or DEFAULT_JUDGE_PROMPT_VERSION,
        cache=LockedJudgeCache(str(run_dir / "process_judge_cache.jsonl")),
    )
    s = report.summary
    print(json.dumps({"status": s.status.value, "process_compliant": s.process_compliant,
                      "model": client.model, "cache_hit": report.judge.cache_hit}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001 — one line for the viewer's log, never a traceback
        print(json.dumps({"error": f"{type(e).__name__}: {e}"[:600]}))
        sys.exit(0)
