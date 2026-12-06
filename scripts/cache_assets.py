#!/usr/bin/env python3
"""Pre-cache all HW3 models and datasets on a network-enabled node.

This makes GPU-node runs independent of outbound internet access.
"""
from huggingface_hub import snapshot_download, hf_hub_download
from datasets import load_dataset

MODELS = [
    "HuggingFaceTB/SmolLM2-135M",
    "HuggingFaceTB/SmolLM2-360M",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen3-0.6B-Base",
]
for model in MODELS:
    print("[cache model]", model, flush=True)
    snapshot_download(
        model,
        allow_patterns=[
            "*.json", "*.safetensors", "*.model", "tokenizer*",
            "merges.txt", "vocab.json", "*.txt", "*.jinja",
        ],
    )

# Config only: architecture accounting uses meta-device construction, not weights.
for model in ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3-0.6B-Base"]:
    print("[cache config]", model, flush=True)
    hf_hub_download(model, "config.json")

# Fine-tuning datasets.
DATASETS = [
    ("yahma/alpaca-cleaned", None, "train"),
    ("trl-lib/ultrafeedback_binarized", None, "train"),
    ("trl-lib/ultrafeedback_binarized", None, "test"),
    # Benchmark/cross-check datasets used by lm-eval/nanolm.
    ("allenai/ai2_arc", "ARC-Easy", "test"),
    ("allenai/ai2_arc", "ARC-Challenge", "test"),
    ("Rowan/hellaswag", None, "validation"),
    ("cais/mmlu", "all", "test"),
    ("openai/gsm8k", "main", "test"),
]
for name, config, split in DATASETS:
    print("[cache dataset]", name, config or "", split, flush=True)
    try:
        load_dataset(name, config, split=split)
    except Exception as e:
        # lm-eval may use a different cached builder/revision for some tasks.
        # Cache failures are non-fatal; run-time logs will still identify them.
        print("[cache warning]", repr(e), flush=True)

print("[cache] assets ready")
