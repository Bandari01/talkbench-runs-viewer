#!/usr/bin/env bash
# Swap the running :8399 LLM proxy for a fresh one right after a talk-bench trial ends (the next trial's first LLM call
# comes seconds later), then keep running as the proxy. Usage: restart_llm_proxy_8399.sh [<test-job log.txt>]
set -u
LOG=${1:-}
if [ -n "$LOG" ]; then
  n0=$(grep -c " END: " "$LOG")
  echo "waiting for the next trial end in $LOG ($n0 so far)"
  while [ "$(grep -c " END: " "$LOG")" -le "$n0" ]; do sleep 0.3; done
fi
old=$(lsof -nP -t -iTCP:8399 -sTCP:LISTEN)
[ -n "$old" ] && kill $old && while lsof -nP -t -iTCP:8399 -sTCP:LISTEN >/dev/null; do sleep 0.1; done
echo "$(date +%H:%M:%S) stopped old proxy ${old:-none}, starting new one"
export OPENSSL_CONF=$HOME/.config/openssl/p256-first.cnf
cd "$(dirname "$0")/.." && exec uv run --script tools/llm_proxy.py --upstream https://jackey-gpt-resource.openai.azure.com \
  --port 8399 --max-inflight 2 --rate-limit-wait 14
