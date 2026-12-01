#!/usr/bin/env bash
# Create (or reuse) the "ebe" environment: Python 3.11 + simulator + Assurer + runner + analysis.
# Whatever tool is used, afterwards it is reachable as .venv/bin/python.
# Usage (repo root):  bash scripts/setup_env.sh [uv|conda|venv]
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_env.sh
mkdir -p results/logs

main() {
  MODE="${1:-auto}"
  UV="$(uv_exe || true)"; CONDA="$(conda_exe || true)"
  PKGS=(-r envs/requirements-ebe.txt envs/mdp_simulator-0.1.12-py3-none-any.whl -e .)
  works() { [[ -x .venv/bin/python ]] && .venv/bin/python -c "import ebe, mdp_simulator, sklearn, openai" 2>/dev/null; }

  create() {   # create .venv with the given tool
    case "$1" in
      uv)    [[ -n "$UV" ]] && "$UV" venv --no-project .venv --python 3.11 ;;
      conda) [[ -n "$CONDA" ]] && "$CONDA" create -y -p "$PWD/.venv" -c conda-forge --override-channels python=3.11 ;;
      venv)  command -v python3.11 >/dev/null && python3.11 -m venv .venv ;;
    esac
  }

  if works; then
    echo "[setup] .venv already works"
  else
    if [[ ! -e .venv ]] && OLD="$(conda_env_dir ebe 2>/dev/null)" && [[ -x "$OLD/bin/python" ]]; then
      ln -sfn "$OLD" .venv && echo "[setup] reusing the existing conda env 'ebe' (linked as .venv)"
    fi
    if [[ ! -x .venv/bin/python ]]; then
      rm -rf .venv
      TRY=("$MODE"); [[ "$MODE" == auto ]] && TRY=(uv conda venv)
      for m in "${TRY[@]}"; do
        echo "[setup] creating .venv with $m ..."
        if create "$m" && [[ -x .venv/bin/python ]]; then break; fi
        echo "[setup] $m failed or unavailable"; rm -rf .venv
      done
      [[ -x .venv/bin/python ]] || { echo "[setup] FAILED: need uv, conda or python3.11"; exit 1; }
    fi
    if [[ -n "$UV" ]]; then "$UV" pip install --python .venv/bin/python "${PKGS[@]}"
    else .venv/bin/python -m pip install -U pip && .venv/bin/python -m pip install "${PKGS[@]}"; fi
  fi
  works || { echo "[setup] FAILED: .venv/bin/python cannot import the packages (see above)"; exit 1; }
  .venv/bin/python -c "import sys; assert sys.version_info[:2] == (3, 11), sys.version" \
    || { echo "[setup] FAILED: .venv is not Python 3.11 (mdp_simulator needs 3.11)"; exit 1; }
  .venv/bin/python -m pytest -q -p no:cacheprovider tests
  [[ "${REGISTER_KERNEL:-0}" == 1 ]] && .venv/bin/python -m ipykernel install --user --name ebe --display-name "Python 3.11 (ebe)"
  echo "[setup] OK  .venv/bin/python = $(.venv/bin/python -c 'import sys; print(sys.executable)')"
}

main "$@" 2>&1 | tee results/logs/setup_env.log
exit "${PIPESTATUS[0]}"
