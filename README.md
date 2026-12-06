# Modern LLM Evaluation & Adaptation Bench

A reproducible benchmark for evaluating, instruction-tuning, preference-tuning, and quantitatively inspecting compact pretrained language models.

This repository is organized around five controlled studies: pretrained evaluation, scorer verification, LoRA SFT, DPO, and hybrid-attention architecture accounting. Raw model weights, datasets, and checkpoints stay local; configs, scripts, compact summaries, and figures are versioned.

## Experimental matrix

| Study | Models / settings | Evidence |
|---|---|---|
| Pretrained evaluation | SmolLM2-135M, SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B-Base | FineWeb bpb + ARC-Easy/Challenge + HellaSwag + MMLU + GSM8K |
| Scoring rule | SmolLM2-360M, ARC-Easy n=300 | nanolm vs lm_eval + character/token normalization flips |
| SFT | LoRA rank 4 / 16 / 64, 2 seeds | held-out answer NLL + samples + alignment tax |
| DPO | beta 0.05 / 0.1 / 0.5, 2 seeds | reward accuracy + margin + samples |
| Architecture | Qwen3.5-0.8B vs Qwen3-0.6B-Base | parameter breakdown + KV-cache at 32k / 262k |


## Environment

Python 3.11 and a working CUDA PyTorch install are recommended. PyTorch is intentionally installed separately so the correct cluster CUDA wheel can be selected. For the SJSU A100 environment used for these experiments:

```bash
source ~/.venvs/lm-arch-bench/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

The analysis stack is pinned to NumPy 1.26.4 / pandas 2.2.3 / matplotlib 3.10.0 / scipy 1.15.2 to match the already-validated course environment.

## Fast path

The repository expects the upstream `DeepDataMiningLearning` checkout as a sibling under `_deps/` and records the resolved upstream commit.

```bash
bash scripts/bootstrap_upstream.sh
bash scripts/smoke.sh
bash scripts/prepare_data.sh
python scripts/cache_assets.py
bash scripts/run_all.sh
```

For clusters where compute nodes have restricted outbound network access, run `prepare_data.sh` and `cache_assets.py` on a network-enabled login node before requesting GPUs. The Hugging Face and tiktoken caches are persistent under `$HOME/.cache/`.

`NANOLM_GPUS` can be used to select physical GPUs explicitly, for example:

```bash
unset CUDA_VISIBLE_DEVICES
export NANOLM_GPUS=0,1
bash scripts/run_all.sh
```



This avoids CUDA remapping surprises on shared GPU nodes.

## Stage-by-stage execution

```bash
bash scripts/run_01_eval.sh
bash scripts/run_02_scoring.sh
bash scripts/run_03_sft.sh
bash scripts/run_04_dpo.sh
bash scripts/run_05_architecture.sh
```

All runners are resumable: completed outputs are skipped.

## Output policy

Curated outputs are written to:
- `results/final/` - compact tables and summaries;
- `figures/` - final plots;
- `report/` - final report artifacts.

Large/local artifacts are ignored:
- `data/`
- `outputs/`
- Hugging Face / tokenizer caches
- trained LoRA adapters and model weights

## Reproducibility

The upstream source commit used for the experiments is recorded in `references/upstream_commit.txt`. Individual nanolm run directories also contain resolved configs, `meta.json`, `metrics.json`, and logs.

## Controlled-comparison notes

- Pretrained evaluation is deterministic; uncertainty comes from benchmark sampling and is reported as standard error over questions.
- SFT and DPO use paired seeds `1337` and `42`.
- SFT changes only LoRA rank. DPO changes only beta.
- Alignment tax is measured on the same Task-1 protocol using the two rank-16 SFT adapters.
- The scoring-rule diagnostic evaluates the exact same first 300 ARC-Easy examples under character and token normalization.
