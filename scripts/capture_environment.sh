#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; mkdir -p results/environment
python -m pip freeze > results/environment/pip_freeze.txt
git rev-parse HEAD > results/environment/project_commit.txt
cat references/upstream_commit.txt > results/environment/upstream_commit.txt
{ date; hostname; uname -a; nvidia-smi || true; } > results/environment/system.txt
