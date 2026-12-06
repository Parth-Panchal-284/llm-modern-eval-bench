#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source scripts/env.sh
python scripts/check_env.py
python scripts/validate_project.py
python -m pytest "$ROOT/../_deps/DeepDataMiningLearning/DeepDataMiningLearning/llm/nanolm/tests" -q
python - <<'PYGPU'
import torch
if torch.cuda.is_available():
    x = torch.ones(1024, device="cuda")
    print("cuda tensor test:", x.sum().item())
PYGPU
echo "[smoke] success"
