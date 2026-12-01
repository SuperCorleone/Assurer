#!/usr/bin/env bash
# Start the OpenAI-compatible vLLM server with Qwen3.5-9B on one RTX 4090 (24 GB).
# Normally started in the background with  bash scripts/start_llm.sh  (stop: bash scripts/stop_llm.sh).
# Extra vLLM flags can be appended, e.g.  bash scripts/start_llm.sh --quantization fp8
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-Qwen/Qwen3.5-9B}"           # HF id or a local directory
SERVED_NAME="${SERVED_NAME:-Qwen/Qwen3.5-9B}"  # must equal llm.model in configs/*.yaml
PORT="${PORT:-8000}"
MAXLEN="${MAXLEN:-8192}"          # prompts are ~1k tokens, answers < 1k (thinking off)
GPU_UTIL="${GPU_UTIL:-0.92}"
TEXT_ONLY="${TEXT_ONLY:-1}"       # 1: --language-model-only (skip the vision encoder, frees memory)
source scripts/_env.sh
VLLM="$(vllm_bin)" || { echo "vllm not found: run  bash scripts/setup_llm_env.sh"; exit 1; }
MM=()
if [[ "$TEXT_ONLY" == "1" ]]; then MM=(--language-model-only)
else MM=(--limit-mm-per-prompt '{"image":0,"video":0}'); fi
exec "$VLLM" serve "$MODEL" --port "$PORT" --served-model-name "$SERVED_NAME" \
  --max-model-len "$MAXLEN" --gpu-memory-utilization "$GPU_UTIL" \
  --reasoning-parser qwen3 --max-num-seqs 32 --seed 0 "${MM[@]}" "$@"
# Troubleshooting
#  - CUDA out of memory:      bash scripts/serve_llm.sh --quantization fp8      (and/or --enforce-eager)
#  - "unrecognized arguments: --language-model-only":  TEXT_ONLY=0 bash scripts/serve_llm.sh
#  - slow / blocked Hugging Face download: export HF_ENDPOINT=https://hf-mirror.com  (or pre-download with
#    `huggingface-cli download Qwen/Qwen3.5-9B --local-dir ~/models/Qwen3.5-9B`, then
#    MODEL=~/models/Qwen3.5-9B bash scripts/serve_llm.sh  -- the served name stays Qwen/Qwen3.5-9B)
