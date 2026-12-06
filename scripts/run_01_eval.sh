#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source scripts/env.sh
python scripts/make_eval_jobs.py
python scripts/run_parallel.py --jobs results/generated_configs/eval_jobs.json
python scripts/run_benchmarks_parallel.py -c configs/benchmarks/small_models.yaml
python -m nanolm.benchmarks summary outputs/nanolm/benchmarks/hw3_small_models
mkdir -p results/final
cp outputs/nanolm/benchmarks/hw3_small_models/summary.csv results/final/benchmark_nanolm_summary.csv
python scripts/analyze_eval.py
echo "[stage 1] pretrained evaluation complete"
