#!/usr/bin/env bash
# Train and evaluate the probes on the extracted activations (~10 s per layer).
#   OUT     activations from run.sh (default /workspace/acts)
#   PROBES  output directory (default /workspace/probes, ~100 MB; copy it back)
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
OUT=${OUT:-/workspace/acts}
PROBES=${PROBES:-/workspace/probes}

uv run python train.py --plan plan --acts "$OUT" --out "$PROBES" "$@" 2>&1 | tee -a "$PROBES.log"
