#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEP_ROOT="$ROOT/../_deps"
UP="$DEP_ROOT/DeepDataMiningLearning"
PIN="$ROOT/references/upstream_commit.txt"
mkdir -p "$DEP_ROOT"

if [[ ! -d "$UP/.git" ]]; then
  echo "[bootstrap] cloning upstream -> $UP"
  git clone https://github.com/lkk688/DeepDataMiningLearning.git "$UP"
fi

if [[ -s "$PIN" ]]; then
  COMMIT="$(tr -d '[:space:]' < "$PIN")"
  echo "[bootstrap] using pinned upstream commit: $COMMIT"
  git -C "$UP" fetch origin "$COMMIT" || true
  git -C "$UP" checkout --detach "$COMMIT"
else
  echo "[bootstrap] resolving current origin/main"
  git -C "$UP" fetch origin main
  COMMIT="$(git -C "$UP" rev-parse origin/main)"
  git -C "$UP" checkout --detach "$COMMIT"
  printf '%s\n' "$COMMIT" > "$PIN"
  echo "[bootstrap] pinned: $COMMIT"
fi

echo "[bootstrap] nanolm: $UP/DeepDataMiningLearning/llm/nanolm"
