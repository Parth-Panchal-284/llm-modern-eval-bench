#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source scripts/env.sh
python scripts/run_ft_sweep.py --sweep configs/sweeps/sft_lora_rank.yaml
python scripts/analyze_sft.py
python scripts/run_benchmarks_parallel.py -c configs/benchmarks/alignment_tax.yaml
python -m nanolm.benchmarks summary outputs/nanolm/benchmarks/alignment_tax
mkdir -p results/final
cp outputs/nanolm/benchmarks/alignment_tax/summary.csv results/final/alignment_tax_nanolm_summary.csv
python scripts/analyze_alignment_tax.py
python scripts/curate_samples.py
bash scripts/run_nanolm_analyze_ft.sh
echo "[stage 3] SFT + alignment-tax study complete"
