#!/usr/bin/env bash
# Run an experiment end to end (vLLM server must be up for the plan/selfcheck stages).
#   tmux new -s exp 'bash scripts/run.sh configs/pilot.yaml'
#   bash scripts/run.sh configs/main.yaml --stages assure,decisions,oracle,merge,analyze   # partial re-run
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
[[ -x "$PY" ]] || PY=python
CFG="${1:?usage: run.sh <config.yaml> [runner args]}"; shift || true
mkdir -p results/logs
LOG="results/logs/$(basename "$CFG" .yaml)_$(date +%m%d_%H%M).log"
echo "log: $LOG"
{
  "$PY" -m ebe.runner --config "$CFG" "$@"
  RUN_DIR="$("$PY" -c "from ebe.config import load_config, run_dir; print(run_dir(load_config('$CFG')))")"
  "$PY" -m ebe.analysis.pilot --run-dir "$RUN_DIR"
} 2>&1 | tee "$LOG"
