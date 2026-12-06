#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source scripts/env.sh
python scripts/analyze_architecture.py
echo "[stage 5] architecture accounting complete"
