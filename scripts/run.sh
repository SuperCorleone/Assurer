#!/usr/bin/env bash
# Run an experiment end to end (vLLM server must be up for the plan/selfcheck stages).
#   bash scripts/run_bg.sh configs/pilot.yaml          # same, in the background (survives logout)
#   bash scripts/run.sh configs/main.yaml --stages assure,decisions,oracle,merge,analyze   # partial re-run
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_env.sh
PY="$(ebe_python)" || { echo "ebe environment not found: run  bash scripts/setup_env.sh"; exit 1; }
CFG="${1:?usage: run.sh <config.yaml> [runner args]}"; shift || true
mkdir -p results/logs
LOG="${LOG:-results/logs/$(basename "$CFG" .yaml)_$(date +%m%d_%H%M).log}"
echo "log: $LOG"
{
  "$PY" -m ebe.runner --config "$CFG" "$@"
  RUN_DIR="$("$PY" -c "from ebe.config import load_config, run_dir; print(run_dir(load_config('$CFG')))")"
  "$PY" -m ebe.analysis.pilot --run-dir "$RUN_DIR"
} 2>&1 | tee "$LOG"
