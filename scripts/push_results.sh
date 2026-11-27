#!/usr/bin/env bash
# Server -> GitHub: commit and push the small outputs of one run.
# results/ is git-ignored (nothing is committed by accident); this script force-adds only the
# files of results/<run_id>/ and results/logs/ that are < 50 MB and are not models or caches.
# Usage (inside the repo):  bash scripts/push_results.sh <run_id> [commit message]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
RUN="${1:?usage: push_results.sh <run_id> [message]}"
MSG="${2:-results($RUN): $(date +%Y-%m-%d_%H:%M)}"
[[ -d "results/$RUN" ]] || { echo "results/$RUN does not exist"; exit 1; }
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
  echo "nothing new to commit"
else
  git commit -q -m "$MSG"
  echo "committed: $MSG"
fi
git pull --rebase --autostash -q
git push -q
echo "pushed. On the laptop: git pull"
