#!/usr/bin/env bash
# Last-token Qwen3.8-27B hidden states (all 65, -1 after the final norm; bf16 model) of contrastgen's
# authorization_permission pairs re-rendered with its chat template, and of the external cases rendered by
# auth_render.py, with the share/refuse margin after '<tool_call>\n<function='. auth_eval.py then runs on the laptop.
#   VARIANT=a sbatch harvest/slurm/auth_27b.sbatch     # stages ours collab, each skipped once done; FORCE=1 reruns
# Inputs: $WORK/inputs/ours-27b/records.jsonl, $WORK/inputs/collab-27b-$VARIANT/records.jsonl
# Environment: WORK [$HOME/auth-probes], H [python of a synced harvest venv], MODEL_DIR [$WORK/models/Qwen3.8-27B]
#SBATCH --job-name=auth-27b
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail

WORK=${WORK:-$HOME/auth-probes}
H=${H:-python}  # python of a synced harvest venv
MODEL_DIR=${MODEL_DIR:-$WORK/models/Qwen3.8-27B}
VARIANT=${VARIANT:?set VARIANT to the system-prompt guess that matched on Qwen3-8B}
STAGES=${STAGES:-ours collab}
mkdir -p "$WORK/stages"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
done_() { [ -z "${FORCE:-}" ] && [ -f "$WORK/stages/$1.done" ]; }
mark() { date -u +%FT%TZ > "$WORK/stages/$1.done"; log "stage $1 done"; }
want() { [[ " $STAGES " == *" $1 "* ]]; }

log "host $(hostname), GPUs: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | paste -sd';')"
cd "$WORK/code"
if want ours && ! done_ ours27; then
    $H last_token.py --records "$WORK/inputs/ours-27b/records.jsonl" --model "$MODEL_DIR" \
        --out "$WORK/acts/ours-27b.npz" --layers all --dtype bfloat16 --attn sdpa
    mark ours27
fi
if want collab && ! done_ collab27; then
    $H last_token.py --records "$WORK/inputs/collab-27b-$VARIANT/records.jsonl" --model "$MODEL_DIR" \
        --out "$WORK/acts/collab-27b-$VARIANT.npz" --layers all --dtype bfloat16 --attn sdpa \
        --margin-prefix $'<tool_call>\n<function='
    mark collab27
fi
log "finished: $STAGES"
