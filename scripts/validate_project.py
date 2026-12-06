#!/usr/bin/env python3
from __future__ import annotations
import json
from pathlib import Path
import yaml
from nanolm.config import FTRunConfig, load_config
from nanolm.benchmarks import load_bench_config

ROOT = Path(__file__).resolve().parents[1]

# Direct FineWeb bpb configs.
for p in sorted((ROOT / "configs/eval_bpb").glob("*.yaml")):
    cfg = load_config(p, cls=FTRunConfig)
    assert cfg.train.method == "eval_bpb", p
    print("[validate] eval", p.relative_to(ROOT), cfg.model.name)

# Fine-tuning sweeps: resolve bases exactly as the runner does, then validate
# every setting/seed through the typed nanolm config system.
for p in sorted((ROOT / "configs/sweeps").glob("*.yaml")):
    spec = yaml.safe_load(p.read_text())
    base = (p.parent / spec["base"]).resolve()
    if not base.exists():
        raise FileNotFoundError(f"sweep base missing: {base}")
    for run in spec["runs"]:
        ov = {**(spec.get("common") or {}), **(run.get("overrides") or {})}
        args = [f"{k}={json.dumps(v)}" for k, v in ov.items()]
        for seed in spec.get("seeds", [1337]):
            load_config(base, [*args, f"seed={seed}"], cls=FTRunConfig)
    print("[validate] sweep", p.relative_to(ROOT), "base=", base)

for p in sorted((ROOT / "configs/benchmarks").glob("*.yaml")):
    cfg = load_bench_config(str(p))
    print("[validate] benchmark", p.relative_to(ROOT), "models=", len(cfg["models"]))

arch = yaml.safe_load((ROOT / "configs/architecture/models.yaml").read_text())
assert arch["contexts"] == [32768, 262144]
print("[validate] architecture config")
print("[validate] project configs OK")
