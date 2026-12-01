#!/usr/bin/env bash
# Run an experiment in the background (keeps running after logout; no tmux needed).
#   bash scripts/run_bg.sh configs/pilot.yaml [runner args]
# Progress: tail -f results/logs/<name>_*.log      Stop: kill -- -$(cat results/<name>.pid)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG="${1:?usage: run_bg.sh <config.yaml> [runner args]}"
NAME="$(basename "$CFG" .yaml)"
mkdir -p results/logs
if [[ -f "results/$NAME.pid" ]] && kill -0 "$(cat "results/$NAME.pid")" 2>/dev/null; then
  echo "$NAME is already running (pid $(cat "results/$NAME.pid"))"; exit 1
fi
SETSID=""; command -v setsid >/dev/null 2>&1 && SETSID=setsid
nohup $SETSID bash scripts/run.sh "$@" > "results/logs/${NAME}_bg.out" 2>&1 < /dev/null &
echo $! > "results/$NAME.pid"
echo "started $NAME in the background (pid $!)"
echo "  progress : tail -f results/logs/${NAME}_*.log     (Ctrl-c stops following, not the run)"
echo "  running? : kill -0 \$(cat results/$NAME.pid) && echo running || echo finished"
