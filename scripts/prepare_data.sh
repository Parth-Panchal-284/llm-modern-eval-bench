#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source scripts/env.sh
python -m nanolm.prepare --golf-shards 0 --dest data/golf
printf '[prepare] FineWeb validation shard + tokenizer ready\n'
