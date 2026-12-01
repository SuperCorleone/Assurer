# Locate the two environments; sourced by the other scripts (run from the repo root).
# Supported layouts: uv/venv at .venv and .venv-llm, conda prefix envs at those paths,
# and the named conda envs "ebe" / "ebe-llm" created by older versions of the setup scripts.

conda_exe() {
  local c="${CONDA_EXE:-}"
  [[ -n "$c" && -x "$c" ]] || c="$(command -v conda 2>/dev/null || true)"
  if [[ -z "$c" ]]; then
    for d in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge" /opt/conda /opt/miniconda3; do
      [[ -x "$d/bin/conda" ]] && { c="$d/bin/conda"; break; }
    done
  fi
  [[ -n "$c" ]] && echo "$c"
}

conda_env_dir() {   # conda_env_dir <name> -> prefix of a named conda env (if it exists)
  local c base
  c="$(conda_exe)" || return 1
  base="$("$c" info --base 2>/dev/null)" || return 1
  [[ -d "$base/envs/$1" ]] && echo "$base/envs/$1"
}

uv_exe() {
  local u
  u="$(command -v uv 2>/dev/null || true)"
  [[ -z "$u" && -x "$HOME/.local/bin/uv" ]] && u="$HOME/.local/bin/uv"
  [[ -n "$u" ]] && echo "$u"
}

ebe_python() {      # interpreter of the "ebe" environment
  local c d
  for c in "${PY:-}" ".venv/bin/python"; do
    [[ -n "$c" && -x "$c" ]] && { echo "$c"; return 0; }
  done
  d="$(conda_env_dir ebe 2>/dev/null)" && [[ -x "$d/bin/python" ]] && { echo "$d/bin/python"; return 0; }
  return 1
}

vllm_bin() {        # vllm executable of the "ebe-llm" environment
  local c d
  for c in "${VLLM:-}" ".venv-llm/bin/vllm"; do
    [[ -n "$c" && -x "$c" ]] && { echo "$c"; return 0; }
  done
  d="$(conda_env_dir ebe-llm 2>/dev/null)" && [[ -x "$d/bin/vllm" ]] && { echo "$d/bin/vllm"; return 0; }
  command -v vllm 2>/dev/null && return 0
  return 1
}
