#!/usr/bin/env bash
# Extract activations for the whole plan, then sanity-check them.
#   MODEL_DIR  model weights (default /workspace/models/Qwen3.8-27B)
#   OUT        output directory (default /workspace/acts, needs ~140 GB free)
# Safe to rerun: finished traces are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
MODEL_DIR=${MODEL_DIR:-/workspace/models/Qwen3.8-27B}
OUT=${OUT:-/workspace/acts}

uv run python extract.py --plan plan --model "$MODEL_DIR" --out "$OUT" "$@" 2>&1 | tee -a "$OUT.log"
uv run python acts.py check --plan plan --acts "$OUT" 2>&1 | tee -a "$OUT.log"
