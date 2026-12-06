# Modern LLM Evaluation & Adaptation Bench

A reproducible study of compact pretrained language models across evaluation, scoring rules, instruction tuning, preference tuning, and long-context architecture accounting.

The repository keeps experiment definitions, analysis scripts, compact result tables, and figures under version control while leaving model weights, datasets, caches, and adapter checkpoints local.

## Studies

| Study | Controlled comparison | Main evidence |
|---|---|---|
| Pretrained evaluation | SmolLM2-135M, SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B-Base | FineWeb bpb + ARC-Easy/Challenge + HellaSwag + MMLU + GSM8K |
| Scoring rule | SmolLM2-360M, ARC-Easy n=300 | `nanolm` vs `lm_eval`; character vs token normalization |
| SFT | LoRA rank 4 / 16 / 64, two paired seeds | held-out answer NLL + before/after samples + alignment tax |
| DPO | beta 0.05 / 0.10 / 0.50, two paired seeds | held-out reward accuracy + reward margin + samples |
| Architecture | Qwen3.5-0.8B vs Qwen3-0.6B-Base | parameter breakdown + KV cache at 32k / 262k |

## Main results

### 1. Pretrained models

| Model | FineWeb bpb | ARC-E | ARC-C | HellaSwag | MMLU | GSM8K |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 0.9511 | 0.570 | 0.327 | 0.497 | 0.495 | 0.340 |
| Qwen3-0.6B-Base | 0.9532 | 0.543 | 0.370 | 0.530 | **0.526** | **0.520** |
| SmolLM2-135M | 1.0100 | 0.553 | 0.277 | 0.437 | 0.243 | 0.020 |
| SmolLM2-360M | **0.9282** | **0.663** | 0.363 | **0.553** | 0.262 | 0.050 |

Standard errors are stored in [`results/final/pretrained_eval_summary.csv`](results/final/pretrained_eval_summary.csv) and shown in [`figures/pretrained_benchmarks.png`](figures/pretrained_benchmarks.png).

A useful result is the benchmark floor: MMLU is near four-choice chance for both SmolLM2 models, and GSM8K is near zero. At this scale those tasks have limited resolution for ranking the weakest models.

### 2. Scoring-rule crosscheck

For the first 300 ARC-Easy examples with SmolLM2-360M:

| Scoring rule | Accuracy |
|---|---:|
| `nanolm` raw | 0.6833 |
| `lm_eval` raw | 0.68333 |
| `nanolm` character-normalized | 0.6633 |
| `lm_eval` character-normalized | 0.66333 |
| token-normalized | 0.6233 |

The implementations agree to about `3.3e-5`. Changing the normalization denominator from characters to tokens flips **76 / 300 predictions (25.3%)**. The detailed flipped examples are stored in [`results/final/scoring_token_normalization.json`](results/final/scoring_token_normalization.json).

### 3. SFT LoRA rank

| Rank | Trainable params | Held-out answer NLL mean | Std |
|---:|---:|---:|---:|
| 4 | 2.17M | 1.321353 | 0.000881 |
| 16 | 8.68M | 1.321083 | 0.000558 |
| 64 | 34.73M | 1.320934 | 0.000330 |

Increasing trainable adapter parameters by 16x from rank 4 to 64 changes the final held-out answer loss by only about `0.00042`, below the two-seed noise scale. The full learning curve is in [`figures/sft_learning_curves.png`](figures/sft_learning_curves.png).

Qualitatively, SFT strongly changes response form: the base model often continues prompt-like scaffolding, while tuned models answer directly and follow requested formats. It does **not** guarantee factual correctness; representative samples still contain errors after tuning. See [`results/final/sft_lora_rank_samples.md`](results/final/sft_lora_rank_samples.md).

For the rank-16 adapters, none of the five Task-1 benchmark scores decreased on average. This run therefore shows **no observed alignment tax** under the same evaluation protocol, though two seeds are too few for strong significance claims.

### 4. DPO beta

| beta | Reward accuracy | Reward margin | Policy prefers chosen |
|---:|---:|---:|---:|
| 0.05 | 0.665 +/- 0.007 | 0.482 +/- 0.027 | 0.660 |
| 0.10 | 0.685 +/- 0.021 | 0.666 +/- 0.070 | 0.640 |
| 0.50 | 0.690 +/- 0.000 | 1.342 +/- 0.190 | 0.610 |

The main effect of beta is on **preference separation**, not held-out correctness: reward margin nearly triples while reward accuracy changes by only 2.5 points. Before/after generations show stylistic and preference shifts but no reliable factual repair. See [`results/final/dpo_beta_samples.md`](results/final/dpo_beta_samples.md).

### 5. Hybrid attention and KV cache

Config-derived text-model parameter totals:

| Component | Qwen3.5-0.8B hybrid | Qwen3-0.6B full attention |
|---|---:|---:|
| Embeddings | 254.280M | 155.582M |
| MLP | 264.241M | 264.241M |
| Linear attention | 189.779M | - |
| Full attention | 44.040M | 176.161M |
| Norms | 0.053M | 0.066M |
| **Total** | **752.393M** | **596.050M** |

The Qwen3 config-derived total exactly matches the independently loaded model count: `596,049,920` parameters.

For bf16 KV cache:

| Context | Qwen3.5 hybrid | Qwen3 full attention | Reduction |
|---|---:|---:|---:|
| 32k | 0.403 GB | 3.758 GB | 9.33x |
| 262k | 3.221 GB | 30.065 GB | 9.33x |

Qwen3.5 uses 6 full-attention layers and 18 fixed-state linear-attention layers. Those linear layers add only about **18.9 MB** of fixed recurrent state, independent of context length. This is the quantitative reason hybrid attention is attractive for long-context inference.

## Reproduction

### Environment

The experiments were run on SJSU HPC with NVIDIA A100-PCIE-40GB GPUs.

```bash
source ~/.venvs/lm-arch-bench/bin/activate
python -m pip install torch==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Validated environment includes:

- Python 3.11.13
- PyTorch 2.6.0+cu124
- NumPy 2.2.6
- pandas 2.2.3
- matplotlib 3.10.0
- scipy 1.15.2
- `lm-eval` 0.4.11

### Fast path

```bash
bash scripts/bootstrap_upstream.sh
bash scripts/smoke.sh
bash scripts/prepare_data.sh
python scripts/cache_assets.py
bash scripts/run_all.sh
```

`run_all.sh` is resumable: completed jobs are skipped.

On shared GPU nodes, physical GPUs can be selected explicitly:

```bash
unset CUDA_VISIBLE_DEVICES
export NANOLM_GPUS=0,1,2
export USE_HUB_KERNELS=0
bash scripts/run_all.sh
```

`USE_HUB_KERNELS=0` avoids optional Transformers Hub-kernel discovery, which can trigger additional Hugging Face API calls on rate-limited clusters.

## Repository outputs

- `results/final/` - compact CSV/JSON/Markdown evidence
- `figures/` - final plots
- `report/` - submission-ready report
- `references/upstream_commit.txt` - exact upstream source pin

Large/local artifacts are intentionally ignored:

- `data/`
- `outputs/`
- Hugging Face/tokenizer caches
- trained LoRA adapters and model weights

## Reproducibility snapshot

- Experiment/results commit: `1726c5e677c0965e5f3aea088288f74405cd6dcf`
- Upstream `DeepDataMiningLearning` commit: `8418fc1bae85657190f11749483bf2e729b9702c`
- Training seeds: `1337`, `42`

## Report

The full analysis, required questions, uncertainty discussion, qualitative samples, and architecture derivation are in:

[`report/LM_Modern_Eval_Bench_Report.pdf`](report/LM_Modern_Eval_Bench_Report.pdf)
