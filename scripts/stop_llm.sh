#!/usr/bin/env bash
# Stop the background vLLM server started by start_llm.sh (whole process group).
cd "$(dirname "$0")/.."
PIDF=results/vllm.pid
[[ -f "$PIDF" ]] || { echo "no results/vllm.pid: nothing to stop"; exit 0; }
PID="$(cat "$PIDF")"
if kill -0 "$PID" 2>/dev/null; then
  kill -TERM -- "-$PID" 2>/dev/null || kill -TERM "$PID"
  for _ in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  kill -0 "$PID" 2>/dev/null && { kill -KILL -- "-$PID" 2>/dev/null || kill -KILL "$PID"; }
  echo "stopped vLLM (pid $PID)"
else
  echo "vLLM (pid $PID) was not running"
fi
rm -f "$PIDF"
