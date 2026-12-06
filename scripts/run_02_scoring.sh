#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
source scripts/lib.sh
mkdir -p results/scoring

# Run all three scoring checks on the same healthy physical GPU. This avoids
# nested CUDA_VISIBLE_DEVICES remapping on shared cluster nodes.
GPUS="$(physical_gpus)"
FIRST_GPU="${GPUS%%,*}"
if [[ -n "$FIRST_GPU" ]]; then
  export CUDA_VISIBLE_DEVICES="$FIRST_GPU"
  echo "[scoring] physical GPU: $FIRST_GPU"
fi

python -m nanolm.benchmarks crosscheck HuggingFaceTB/SmolLM2-360M --limit 300 --dtype fp32 \
  | tee results/scoring/crosscheck.txt
python -m lm_eval --model hf \
  --model_args pretrained=HuggingFaceTB/SmolLM2-360M,dtype=float32 \
  --tasks arc_easy --num_fewshot 0 --batch_size 8 --limit 300 \
  --output_path results/scoring/lm_eval --seed 1234 --device cuda
python scripts/scoring_token_normalization.py
python scripts/analyze_scoring.py

echo "[stage 2] scoring-rule check complete"
