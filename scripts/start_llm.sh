#!/usr/bin/env bash
# Start the vLLM server in the background (keeps running after logout; no tmux needed).
#   bash scripts/start_llm.sh [extra vLLM flags, e.g. --quantization fp8]
# Log: results/vllm.log   Status: bash scripts/llm_status.sh   Stop: bash scripts/stop_llm.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
PIDF=results/vllm.pid
if [[ -f "$PIDF" ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "vLLM is already running (pid $(cat "$PIDF")); stop it first with: bash scripts/stop_llm.sh"; exit 0
fi
SETSID=""; command -v setsid >/dev/null 2>&1 && SETSID=setsid   # own process group -> clean stop
nohup $SETSID bash scripts/serve_llm.sh "$@" > results/vllm.log 2>&1 < /dev/null &
echo $! > "$PIDF"
echo "vLLM starting (pid $!). The first start downloads the model (~19 GB)."
echo "  follow the log : tail -f results/vllm.log      (ready at 'Application startup complete'; Ctrl-c to stop following)"
echo "  check          : bash scripts/llm_status.sh"
