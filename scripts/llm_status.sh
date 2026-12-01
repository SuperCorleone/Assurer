#!/usr/bin/env bash
# One-shot status of the vLLM server (no polling).
cd "$(dirname "$0")/.."
PORT="${PORT:-8000}"
if [[ -f results/vllm.pid ]] && kill -0 "$(cat results/vllm.pid)" 2>/dev/null; then
  echo "process : running (pid $(cat results/vllm.pid))"
else
  echo "process : not running"
fi
OUT="$(curl --noproxy '*' -sf -m 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null)"
if [[ -n "$OUT" ]]; then
  echo "server  : READY on port $PORT -> ${OUT:0:200}"
else
  echo "server  : not ready yet (still loading, or crashed: see the log below)"
fi
echo "--- last lines of results/vllm.log:"
tail -n "${N:-8}" results/vllm.log 2>/dev/null || echo "(no log yet)"
