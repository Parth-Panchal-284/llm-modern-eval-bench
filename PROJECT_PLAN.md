# Modern LLM Evaluation & Adaptation Bench - Experiment Plan

## Goal
Evaluate, adapt, and inspect compact pretrained language models under controlled settings, with reproducible configs and quantitative evidence.

## Stage 1 - Small pretrained models
Models (all <= 0.8B parameters):
- HuggingFaceTB/SmolLM2-135M
- HuggingFaceTB/SmolLM2-360M
- Qwen/Qwen2.5-0.5B
- Qwen/Qwen3-0.6B-Base (added model)

For each model:
- FineWeb validation bits-per-byte using the same golf validation documents.
- ARC-Easy, ARC-Challenge, HellaSwag, MMLU (0-shot), GSM8K (5-shot) using the B2-laptop protocol.
- Report standard errors and chance levels.
- Compare overlapping SmolLM2/Qwen2.5 model-card numbers with our measurements.

## Stage 2 - Scoring rule cross-check
Model: SmolLM2-360M, ARC-Easy, first 300 items.
- nanolm `crosscheck` scorer.
- matching `lm_eval` run.
- character-normalized vs token-normalized choice likelihood on exactly the same items.
- count prediction flips and inspect representative examples.

## Stage 3 - Instruction tuning
Controlled variable: LoRA rank r in {4, 16, 64}.
- SmolLM2-360M.
- 2 seeds: 1337 and 42.
- same Alpaca subset, optimizer, steps, prompt set, and validation split.
- report held-out answer NLL, learning curves, trainable parameters, and before/after samples.
- alignment-tax check: evaluate both r=16 seed adapters on the same Stage-1 benchmark protocol.

## Stage 4 - Preference tuning
Controlled variable: DPO beta in {0.05, 0.1, 0.5}.
- Qwen2.5-0.5B-Instruct.
- 2 seeds: 1337 and 42.
- same UltraFeedback pairs and training budget.
- report held-out reward accuracy and reward margin, plus before/after samples.

## Stage 5 - Architecture accounting
Compare:
- Hybrid: Qwen3.5-0.8B (18 linear-attention + 6 full-attention layers).
- Full attention: Qwen3-0.6B-Base (28 full-attention layers).

Compute from model configs:
- parameters grouped by component;
- bf16 KV-cache at 32,768 and 262,144 tokens;
- Qwen3.5 fixed recurrent-state memory.

## Evidence rules
- Fine-tuning comparisons use the same two seeds.
- Benchmark uncertainty is standard error over questions.
- Claims below roughly twice fine-tuning seed noise are described as unresolved.
- Raw checkpoints, model caches, and datasets are not committed.
- Final report target: at most 5 main pages plus appendix.
