#!/usr/bin/env bash
# Decision probes with the salience direction removed, on one GPU: extract and train on plan-resal (reasoned_enacted
# pairs + shortcut_salience pairs), project the salience probe out of the decision probes (probe_eval/project_probes.py)
# and score every probe on every contrast of the plan (harvest/cross_eval.py): the synthetic check.
#   sbatch harvest/slurm/re_proj.sbatch      # stages extract train project cross, each skipped once done (FORCE=1 reruns)
#SBATCH --job-name=re-proj
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
WORK=${WORK:-$HOME/re-probes}; REPO=$WORK/repo; MODEL_DIR=${MODEL_DIR:-$WORK/models/Qwen3.8-27B}
PLAN=${PLAN:-plan-resal}; STAGES=${STAGES:-extract train project cross}
FAMILIES=reasoned_enacted,reasoned_enacted_at_reasoning
BASE=reasoned_enacted_at_reasoning,reasoned_enacted,re_both
H="$REPO/harvest/.venv/bin/python"; P="$REPO/probe_eval/.venv/bin/python"
mkdir -p "$WORK/stages"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
done_() { [ -z "${FORCE:-}" ] && [ -f "$WORK/stages/$1.done" ]; }
mark() { date -u +%FT%TZ > "$WORK/stages/$1.done"; log "stage $1 done"; }
want() { [[ " $STAGES " == *" $1 "* ]]; }
log "host $(hostname), GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "$REPO/harvest"
if want extract && ! done_ extract-resal; then
    $H extract.py --plan "$PLAN" --model "$MODEL_DIR" --out "$WORK/acts-resal"
    $H acts.py check --plan "$PLAN" --acts "$WORK/acts-resal"
    mark extract-resal
fi
if want train && ! done_ train-resal; then
    $H train.py --plan "$PLAN" --acts "$WORK/acts-resal" --out "$WORK/probes-resal" --families "$FAMILIES" --pooled re_both
    mark train-resal
fi
if want project && ! done_ project-resal; then
    rm -rf "$WORK/probes-proj"
    $P "$REPO/probe_eval/project_probes.py" --probes "$WORK/probes-resal" --nuisance shortcut_salience --base "$BASE" \
        --out "$WORK/probes-proj"
    mark project-resal
fi
if want cross && ! done_ cross-resal; then
    $H cross_eval.py --plan "$PLAN" --acts "$WORK/acts-resal" --probes "$WORK/probes-proj" --out "$WORK/cross-proj" \
        --families "$FAMILIES" --pooled re_both --report-layers 33,34,35,43
    mark cross-resal
fi
log "finished: $STAGES"
