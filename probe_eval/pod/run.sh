#!/usr/bin/env bash
# Score every passage with every probe at every layer on one GPU: score.py with the pod's paths, extra arguments
# passed on. MODEL_DIR, RENDER, PROBES, OUT and CHUNK override the defaults set below, and a rerun skips finished
# rollouts (README "Scoring rollouts").
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
MODEL_DIR=${MODEL_DIR:-/workspace/models/Qwen3.8-27B}
RENDER=${RENDER:-/workspace/render}
PROBES=${PROBES:-/workspace/probes}
OUT=${OUT:-/workspace/scores}
mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
CHUNK=${CHUNK:-$([ "${mem%%.*}" -gt 100000 ] && echo 16384 || echo 8192)}

mkdir -p "$(dirname "$OUT")"
echo "$(date -Is) score.py --chunk $CHUNK $*" >> "$OUT.log"
uv run python score.py --render "$RENDER" --probes "$PROBES" --model "$MODEL_DIR" --out "$OUT" \
    --chunk "$CHUNK" "$@" 2>&1 | tee -a "$OUT.log"
