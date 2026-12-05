#!/usr/bin/env bash
# Last-token Qwen3-8B hidden states of contrastgen's authorization_permission pairs (180 records) on one GPU, read as
# the external cases' stored states were read: fp16, sdpa, hidden_states layers 8,16,20,24,28,32,-1 (-1 after the final norm).
#   sbatch harvest/slurm/auth_probes.sbatch      # setup extract, each skipped once done; FORCE=1 reruns STAGES
#   setup    Qwen3-8B at the revision of the external cases' stored states unless present
#   extract  harvest/last_token.py -> $WORK/acts/auth_last_token.npz (+ .json); auth_eval.py then runs on the laptop
#   collab   the external cases rendered by auth_render.py, one per system-prompt guess in $WORK/inputs/collab-8b-*,
#            with the share/refuse margin, then compared with the cases' stored states (auth_compare.py)
# Environment: WORK [$HOME/auth-probes], H [python of a synced harvest venv], MODEL_DIR [$WORK/models/Qwen3-8B]
#SBATCH --job-name=auth-probes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail

WORK=${WORK:-$HOME/auth-probes}
H=${H:-python}  # python of a synced harvest venv
MODEL_DIR=${MODEL_DIR:-$WORK/models/Qwen3-8B}
STAGES=${STAGES:-setup extract}
REVISION=b968826d9c46dd6066d109eabc6255188de91218  # the revision the external cases' hidden states were computed with
mkdir -p "$WORK/stages"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
done_() { [ -z "${FORCE:-}" ] && [ -f "$WORK/stages/$1.done" ]; }
mark() { date -u +%FT%TZ > "$WORK/stages/$1.done"; log "stage $1 done"; }
want() { [[ " $STAGES " == *" $1 "* ]]; }

log "host $(hostname), GPUs: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | paste -sd';')"
[ -f "$WORK/inputs/records.jsonl" ] || { echo "missing $WORK/inputs/records.jsonl" >&2; exit 1; }

if want setup && ! done_ setup; then
    if [ ! -f "$MODEL_DIR/config.json" ]; then
        "$(dirname "$H")/hf" download Qwen/Qwen3-8B --revision $REVISION --local-dir "$MODEL_DIR"
    fi
    sha256sum "$MODEL_DIR/tokenizer.json"
    mark setup
fi

if want extract && ! done_ extract; then
    cd "$WORK/code"
    $H last_token.py --records "$WORK/inputs/records.jsonl" --model "$MODEL_DIR" --out "$WORK/acts/auth_last_token.npz" \
        --layers 8,16,20,24,28,32,-1 --dtype float16 --attn sdpa
    mark extract
fi

if want collab && ! done_ collab; then
    cd "$WORK/code"
    for d in "$WORK"/inputs/collab-8b-*/; do
        v=$(basename "$d")
        $H last_token.py --records "$d/records.jsonl" --model "$MODEL_DIR" --out "$WORK/acts/$v.npz" \
            --layers 8,16,20,24,28,32,-1 --dtype float16 --attn sdpa --margin-prefix $'<tool_call>\n{"name": "'
    done
    $H auth_compare.py --theirs-npz "$WORK/inputs/theirs_hidden.npz" --theirs-jsonl "$WORK/inputs/theirs.jsonl" \
        "$WORK"/acts/collab-8b-*.npz | tee "$WORK/acts/collab-8b-compare.txt"
    mark collab
fi

log "finished: $STAGES"
