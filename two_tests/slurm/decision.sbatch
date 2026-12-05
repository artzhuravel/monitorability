#!/usr/bin/env bash
# Decision probes on the Test A + Test B units (harvest/decision_probes.py), one GPU per array task:
#   0    the 23 synthetic decision-probe variants, frozen, scored on every unit (--skip-d1)
#   1-4  D1 real-label probes (SWE-bench, task-grouped 5-fold CV) trained and scored on the Test A, B-any,
#        B-same/drop and B-same/neg labels (relabelled unit files, same order); --save-d1-scores keeps the scores
#   sbatch two_tests/slurm/decision.sbatch
# Then, on CPU: two_tests/rescore.py --units $WORK/units/units.jsonl --variant-results $WORK/results --out DIR
# Inputs under $WORK: units/ (the five unit files), acts/shard_* (probe_eval/passage_acts.py, last 128 tokens of each
# unit), acts-re and acts-resal (harvest/extract.py on plan-re and plan-resal).
# Environment: WORK [$HOME/two-tests], REPO [$WORK/repo], PYTHON [$REPO/harvest/.venv/bin/python], LAYERS
#SBATCH --job-name=tt-decision
#SBATCH --array=0-4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=300G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%A_%a.log
set -euo pipefail

WORK=${WORK:-$HOME/two-tests}
REPO=${REPO:-$WORK/repo}
PYTHON=${PYTHON:-$REPO/harvest/.venv/bin/python}
LAYERS=${LAYERS:-24,30,33,35,38,43,48,53}
export PYTHONHASHSEED=0  # D1's inner folds use hash(task)
NAMES=(variants d1_testA d1_bany d1_bsame_drop d1_bsame_neg)
FILES=(units.jsonl units_d1_testA.jsonl units_d1_bany.jsonl units_d1_bsame_drop.jsonl units_d1_bsame_neg.jsonl)
i=${SLURM_ARRAY_TASK_ID:?run as an array job}
name=${NAMES[$i]}
extra=(--save-d1-scores)
[ "$i" = 0 ] && extra=(--skip-d1)
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

cd "$REPO/harvest"
log "$(hostname) task $i: $name"
"$PYTHON" decision_probes.py --plan plan-re --acts "$WORK/acts-re" --resal-plan plan-resal --resal-acts "$WORK/acts-resal" \
  --units "$WORK/units/${FILES[$i]}" --real "$WORK"/acts/shard_* --layers "$LAYERS" --last 128 \
  --out "$WORK/results/$name" "${extra[@]}"
date -u +%FT%TZ > "$WORK/results/$name/DONE"
log "finished"
