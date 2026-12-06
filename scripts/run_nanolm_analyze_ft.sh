#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source scripts/env.sh
for study in sft_lora_rank dpo_beta; do
  SRC="outputs/nanolm/ft_sweeps/$study"
  DST="results/nanolm_analyze/$study"
  rm -rf "$DST"; mkdir -p "$DST"
  while IFS= read -r -d '' f; do
    r="$(basename "$(dirname "$f")")"
    mkdir -p "$DST/$r"
    cp "$f" "$DST/$r/metrics.json"
  done < <(find "$SRC" -name metrics.json -print0)
done
python -m nanolm.analyze results/nanolm_analyze/sft_lora_rank --metric after_val_response_nll --baseline r16
python -m nanolm.analyze results/nanolm_analyze/dpo_beta --metric after_val_reward_acc --baseline beta010 || true
mkdir -p results/final
cp results/nanolm_analyze/sft_lora_rank/summary.csv results/final/sft_nanolm_summary.csv
cp results/nanolm_analyze/sft_lora_rank/summary.md results/final/sft_nanolm_summary.md
if [[ -f results/nanolm_analyze/dpo_beta/summary.csv ]]; then
  cp results/nanolm_analyze/dpo_beta/summary.csv results/final/dpo_nanolm_summary.csv
fi
if [[ -f results/nanolm_analyze/dpo_beta/summary.md ]]; then
  cp results/nanolm_analyze/dpo_beta/summary.md results/final/dpo_nanolm_summary.md
fi
