#!/usr/bin/env bash
# Create the "ebe" environment (Python 3.11: simulator + Assurer + runner + analysis + Jupyter kernel).
# Usage (from code/):  bash scripts/setup_env.sh [uv|conda|pip]
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-auto}"
if [[ "$MODE" == "auto" ]]; then
  if command -v uv >/dev/null 2>&1; then MODE=uv
  elif command -v conda >/dev/null 2>&1; then MODE=conda
  else MODE=pip; fi
fi
PKGS=(-r envs/requirements-ebe.txt envs/mdp_simulator-0.1.12-py3-none-any.whl -e .)
case "$MODE" in
  uv)
    uv venv .venv --python 3.11
    uv pip install --python .venv/bin/python "${PKGS[@]}"
    PY=.venv/bin/python ;;
  conda)
    conda create -y -n ebe python=3.11
    PY="$(conda run -n ebe python -c 'import sys; print(sys.executable)')"
    "$PY" -m pip install "${PKGS[@]}" ;;
  pip)   # needs python3.11 on PATH
    python3.11 -m venv .venv
    .venv/bin/python -m pip install -U pip
    .venv/bin/python -m pip install "${PKGS[@]}"
    PY=.venv/bin/python ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
"$PY" -m ipykernel install --user --name ebe --display-name "Python 3.11 (ebe)"
"$PY" -m pytest -q -p no:cacheprovider tests
echo "OK. Interpreter: $PY   (Jupyter kernel: 'Python 3.11 (ebe)')"
