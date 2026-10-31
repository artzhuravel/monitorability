#!/usr/bin/env bash
# Score every passage with every probe at every layer; extra arguments go to score.py.
#   MODEL_DIR  model weights (default /workspace/models/Qwen3.8-27B)
#   RENDER     render.py output copied from the laptop (default /workspace/render)
#   PROBES     train.py output (default /workspace/probes)
#   OUT        output directory (default /workspace/scores, ~78 GB on render-v1 with argmax and 4 per-token layers)
#   CHUNK      prefill chunk in tokens (default 16384 on a GPU with > 100 GB, else 8192)
# Safe to rerun: finished rollouts are skipped. Typical use (README "Scoring rollouts"):
#   bash pod/run.sh --limit 30                              # smoke: tok/s, ETA, verification
#   bash pod/run.sh --limit 1 --longest-first --verify 0    # peak memory on the longest rollout
#   bash pod/run.sh                                         # the rest, then verification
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
