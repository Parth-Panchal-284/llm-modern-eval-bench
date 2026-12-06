#!/usr/bin/env python3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final"
OUT.mkdir(parents=True, exist_ok=True)


def emit(study: str, names: list[str], seed: int = 1337):
    root = ROOT / "outputs" / "nanolm" / "ft_sweeps" / study
    lines = [f"# {study} before/after samples", "", f"Representative seed: {seed}.", ""]
    for name in names:
        rd = root / f"{name}_s{seed}"
        before = rd / "samples_before.txt"
        after = rd / "samples_after.txt"
        if not (before.exists() and after.exists()):
            continue
        lines += [f"## {name}", "", "### Before", "", "```text", before.read_text().strip(), "```", "", "### After", "", "```text", after.read_text().strip(), "```", ""]
    (OUT / f"{study}_samples.md").write_text("\n".join(lines))

emit("sft_lora_rank", ["r4", "r16", "r64"])
emit("dpo_beta", ["beta005", "beta010", "beta050"])
print("[samples] curated before/after samples")
