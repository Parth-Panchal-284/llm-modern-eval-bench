#!/usr/bin/env bash
export USE_HUB_KERNELS=0
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source scripts/env.sh
bash scripts/run_01_eval.sh
bash scripts/run_02_scoring.sh
bash scripts/run_03_sft.sh
bash scripts/run_04_dpo.sh
bash scripts/run_05_architecture.sh
bash scripts/capture_environment.sh
echo "[all] all stages complete"
