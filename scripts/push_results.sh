#!/usr/bin/env bash
# Server -> GitHub: commit and push the small outputs of one run.
# results/ is git-ignored (nothing is committed by accident); this script force-adds only the
# files of results/<run_id>/ and results/logs/ that are < 50 MB and are not models or caches.
# Usage (inside the repo):  bash scripts/push_results.sh <run_id> [commit message]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
RUN="${1:?usage: push_results.sh <run_id> [message]}"
MSG="${2:-results($RUN): $(date +%Y-%m-%d_%H:%M)}"
[[ -d "results/$RUN" ]] || { echo "results/$RUN does not exist (has the run finished?)"; exit 1; }
URL="$(git remote get-url origin)"
if [[ "$URL" == https://* && "${ALLOW_HTTPS:-0}" != 1 ]]; then
  SSH_URL="git@github.com:${URL#https://github.com/}"
  echo "origin uses HTTPS ($URL), which asks for a password. Switch to SSH once:"
  echo "  git remote set-url origin ${SSH_URL%.git}.git"
  exit 1
fi
export GIT_TERMINAL_PROMPT=0                       # never hang on a credential prompt
PATHS=("results/$RUN")
[[ -d results/logs ]] && PATHS+=("results/logs")
FILES=()
while IFS= read -r -d '' f; do FILES+=("$f"); done < <(
  find "${PATHS[@]}" -type f ! -name '*.pkl' ! -name '*cache*.jsonl' ! -name '*.tmp' -size -50M -print0)
SKIPPED="$(find "${PATHS[@]}" -type f ! -name '*.pkl' ! -name '*cache*.jsonl' -size +49M)"
[[ -n "$SKIPPED" ]] && { echo "skipped (>= 50 MB):"; echo "$SKIPPED"; }
(( ${#FILES[@]} )) && git add -f -- "${FILES[@]}"
git status --short -- "${PATHS[@]}" | head -40
if git diff --cached --quiet; then
  echo "nothing new to commit (${#FILES[@]} result files already committed)"
else
  git commit -q -m "$MSG"
  echo "committed: $MSG (${#FILES[@]} files)"
fi
git pull --rebase --autostash -q
AHEAD="$(git rev-list --count '@{u}..HEAD' 2>/dev/null || echo '?')"
if [[ "$AHEAD" == 0 ]]; then
  echo "already up to date on GitHub"
else
  git push -q
  echo "pushed $AHEAD commit(s). On the laptop: git pull"
fi
