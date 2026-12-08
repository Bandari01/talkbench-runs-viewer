#!/usr/bin/env bash
# Swap the running LLM proxy (default :8399) for a fresh one right after a talk-bench trial ends (the next trial's
# first LLM call comes seconds later), then keep running as the proxy. Usage: restart_llm_proxy_8399.sh [<test-job log.txt>]
#
# Settings come from the environment, else from the viewer's .env:
#   LLM_PROXY_UPSTREAM     Azure OpenAI resource URL (https://<resource>.openai.azure.com), or another proxy (required)
#   LLM_PROXY_PORT         default 8399
#   LLM_PROXY_ARGS         extra llm_proxy.py options, default "--max-inflight 2 --rate-limit-wait 14"
#   LLM_PROXY_OPENSSL_CONF OpenSSL config for the proxy's TLS to Azure, default ~/.config/openssl/p256-first.cnf
#                          when that file exists (a P-256-first key share for a network that resets X25519)
set -u
cd "$(dirname "$0")/.."
env_get() { [ -f .env ] && sed -n "s/^$1=//p" .env | tail -1 | sed "s/^['\"]//; s/['\"]\$//"; }
UPSTREAM=${LLM_PROXY_UPSTREAM:-$(env_get LLM_PROXY_UPSTREAM)}
PORT=${LLM_PROXY_PORT:-$(env_get LLM_PROXY_PORT)}; PORT=${PORT:-8399}
ARGS=${LLM_PROXY_ARGS:-$(env_get LLM_PROXY_ARGS)}; ARGS=${ARGS:---max-inflight 2 --rate-limit-wait 14}
OSSL=${LLM_PROXY_OPENSSL_CONF:-$(env_get LLM_PROXY_OPENSSL_CONF)}; OSSL=${OSSL:-$HOME/.config/openssl/p256-first.cnf}
[ -n "$UPSTREAM" ] || { echo "set LLM_PROXY_UPSTREAM (env or the viewer's .env)" >&2; exit 2; }

# pid listening on the port: lsof (macOS, most Linux), else ss (iproute2)
listener() {
  if command -v lsof >/dev/null; then lsof -nP -t -iTCP:"$PORT" -sTCP:LISTEN
  else ss -Hltnp "sport = :$PORT" 2>/dev/null | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1; fi
}

LOG=${1:-}
if [ -n "$LOG" ]; then
  n0=$(grep -c " END: " "$LOG")
  echo "waiting for the next trial end in $LOG ($n0 so far)"
  while [ "$(grep -c " END: " "$LOG")" -le "$n0" ]; do sleep 0.3; done
fi
old=$(listener)
[ -n "$old" ] && kill $old && while [ -n "$(listener)" ]; do sleep 0.1; done
echo "$(date +%H:%M:%S) stopped old proxy ${old:-none}, starting new one"
[ -f "$OSSL" ] && export OPENSSL_CONF=$OSSL
# shellcheck disable=SC2086
exec uv run --script tools/llm_proxy.py --upstream "$UPSTREAM" --port "$PORT" $ARGS
