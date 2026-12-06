#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source scripts/env.sh
python scripts/run_ft_sweep.py --sweep configs/sweeps/dpo_beta.yaml
python scripts/analyze_dpo.py
python scripts/curate_samples.py
bash scripts/run_nanolm_analyze_ft.sh
echo "[stage 4] DPO beta study complete"
