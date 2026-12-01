#!/usr/bin/env bash
# Create (or reuse) the vLLM environment, kept apart from "ebe" (vLLM pins its own torch/numpy).
# Afterwards vLLM is reachable as .venv-llm/bin/vllm.
# Usage (repo root):  bash scripts/setup_llm_env.sh [uv|conda]
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_env.sh
mkdir -p results/logs

main() {
  MODE="${1:-auto}"
  UV="$(uv_exe || true)"; CONDA="$(conda_exe || true)"
  VLLM_SPEC="${VLLM_SPEC:-vllm>=0.17}"
  works() { [[ -x .venv-llm/bin/vllm ]] && .venv-llm/bin/python -c "import vllm" 2>/dev/null; }

  if ! works; then
    if [[ ! -e .venv-llm ]] && OLD="$(conda_env_dir ebe-llm 2>/dev/null)" && [[ -x "$OLD/bin/vllm" ]]; then
      ln -sfn "$OLD" .venv-llm && echo "[setup-llm] reusing the existing conda env 'ebe-llm' (linked as .venv-llm)"
    fi
  fi
  if ! works && [[ -e .venv-llm ]]; then
    # never delete an existing environment automatically (vLLM is several GB)
    echo "[setup-llm] .venv-llm exists but 'import vllm' fails. Error:"
    .venv-llm/bin/python -c "import vllm" 2>&1 | tail -5 || true
    echo "[setup-llm] to reinstall from scratch:  rm -rf .venv-llm && bash scripts/setup_llm_env.sh"
    exit 1
  fi
  if ! works; then
    if [[ "$MODE" != conda && -n "$UV" ]] && "$UV" venv --no-project .venv-llm --python 3.12; then
      "$UV" pip install --python .venv-llm/bin/python "$VLLM_SPEC" --torch-backend=auto
    elif [[ -n "$CONDA" ]]; then
      rm -rf .venv-llm      # only a half-created env from the uv attempt above
      "$CONDA" create -y -p "$PWD/.venv-llm" -c conda-forge --override-channels python=3.12
      .venv-llm/bin/python -m pip install -U pip && .venv-llm/bin/python -m pip install "$VLLM_SPEC"
    else
      echo "[setup-llm] FAILED: need uv or conda"; exit 1
    fi
  fi
  works || { echo "[setup-llm] FAILED: .venv-llm/bin/vllm not usable (see above)"; exit 1; }
  .venv-llm/bin/python -c "import vllm, torch; print('[setup-llm] OK  vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
  # If this vLLM release does not know Qwen3.5 yet, install the nightly build instead (model card):
  #   uv pip install --python .venv-llm/bin/python -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
}

main "$@" 2>&1 | tee results/logs/setup_llm_env.log
exit "${PIPESTATUS[0]}"
