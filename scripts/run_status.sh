#!/usr/bin/env bash
# One-shot status of a background experiment started with run_bg.sh (no polling).
#   bash scripts/run_status.sh pilot
cd "$(dirname "$0")/.."
NAME="${1:?usage: run_status.sh <config-name, e.g. pilot>}"
PIDF="results/$NAME.pid"
if [[ -f "$PIDF" ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "status : RUNNING (pid $(cat "$PIDF"))"
else
  echo "status : not running (finished, failed or never started)"
fi
LOG="$(cat "results/$NAME.logpath" 2>/dev/null || ls -t results/logs/${NAME}_*.log 2>/dev/null | head -1)"
if [[ -n "$LOG" && -f "$LOG" ]]; then
  echo "log    : $LOG"
  echo "--- progress (last ${N:-12} lines):"
  grep -E '^\[|Error|Traceback|advice|FAILED' "$LOG" | tail -n "${N:-12}"
else
  echo "no log yet; startup output:"; tail -n 20 "results/logs/${NAME}_bg.out" 2>/dev/null
fi
