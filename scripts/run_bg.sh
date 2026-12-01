#!/usr/bin/env bash
# Run an experiment in the background (keeps running after logout; no tmux needed).
#   bash scripts/run_bg.sh configs/pilot.yaml [runner args]
# Status: bash scripts/run_status.sh <name>          Stop: kill -- -$(cat results/<name>.pid)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG="${1:?usage: run_bg.sh <config.yaml> [runner args]}"
NAME="$(basename "$CFG" .yaml)"
mkdir -p results/logs
if [[ -f "results/$NAME.pid" ]] && kill -0 "$(cat "results/$NAME.pid")" 2>/dev/null; then
  echo "$NAME is already running (pid $(cat "results/$NAME.pid"))"; exit 1
fi
SETSID=""; command -v setsid >/dev/null 2>&1 && SETSID=setsid
export LOG="results/logs/${NAME}_$(date +%m%d_%H%M%S).log"
nohup $SETSID bash scripts/run.sh "$@" > "results/logs/${NAME}_bg.out" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "results/$NAME.pid"
echo "$LOG" > "results/$NAME.logpath"
for _ in $(seq 1 20); do [[ -f "$LOG" ]] && break; sleep 0.5; done   # wait until the log exists
echo "started $NAME in the background (pid $PID)"
echo "  follow : tail -f $LOG      (Ctrl-c stops following, not the run)"
echo "  status : bash scripts/run_status.sh $NAME"
echo "  when finished: bash scripts/push_results.sh <run_id>   (pilot.yaml -> pilot, main.yaml -> main)"
