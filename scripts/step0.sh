#!/usr/bin/env bash
# Step 0 (oracle verification). Already done on 2026-11-27 (results/step0); re-run only to reproduce.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_env.sh
PY="$(ebe_python)" || { echo "ebe environment not found: run  bash scripts/setup_env.sh"; exit 1; }
"$PY" -m ebe.oracle.step0 --n "${N:-300}" --reps 2 --n-feas 200 --out "${OUT:-results/step0}"
