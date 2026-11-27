#!/usr/bin/env bash
# Separate environment for the vLLM server (vLLM pins its own torch/numpy; keep it apart from "ebe").
# Usage (from code/):  bash scripts/setup_llm_env.sh [uv|conda]
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-auto}"
if [[ "$MODE" == "auto" ]]; then command -v uv >/dev/null 2>&1 && MODE=uv || MODE=conda; fi
VLLM_SPEC="${VLLM_SPEC:-vllm>=0.17}"
case "$MODE" in
  uv)
    uv venv .venv-llm --python 3.12
    uv pip install --python .venv-llm/bin/python "$VLLM_SPEC" --torch-backend=auto
    PY=.venv-llm/bin/python ;;
  conda)
    conda create -y -n ebe-llm python=3.12
    PY="$(conda run -n ebe-llm python -c 'import sys; print(sys.executable)')"
    "$PY" -m pip install "$VLLM_SPEC" ;;
esac
"$PY" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
# If this vLLM release does not know Qwen3.5 yet, install the nightly build instead (model card):
#   uv pip install --python .venv-llm/bin/python -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
