#!/usr/bin/env bash
# D1 real-label probes on the Test A labels across benchmarks (harvest/decision_probes.py --d1-only), array 0-2:
#   0  task-grouped 5-fold CV within DeepSWE (nested, as the SWE-bench run)
#   1  fit on SWE-bench, score DeepSWE
#   2  fit on DeepSWE, score SWE-bench
#   sbatch two_tests/slurm/d1_deepswe.sbatch
# Then, on CPU: two_tests/deepswe_score_testA.py --d1-results $WORK/results-deepswe ...
# Inputs under $WORK as for decision.sbatch, plus units/units_testA_both.jsonl (Test A units of both benchmarks).
# Environment: WORK [$HOME/two-tests], REPO [$WORK/repo], PYTHON [$REPO/harvest/.venv/bin/python], LAYERS
#SBATCH --job-name=tt-d1-deepswe
#SBATCH --array=0-2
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
export PYTHONHASHSEED=0
NAMES=(cv_deepswe swe_to_deepswe deepswe_to_swe)
ARGS=("--d1-mode cv --d1-test deepswe"
      "--d1-mode transfer --d1-train swebench --d1-test deepswe"
      "--d1-mode transfer --d1-train deepswe --d1-test swebench")
i=${SLURM_ARRAY_TASK_ID:?run as an array job}
name=${NAMES[$i]}
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

cd "$REPO/harvest"
log "$(hostname) task $i: $name"
# shellcheck disable=SC2086  # ARGS entries are flag lists
"$PYTHON" decision_probes.py --plan plan-re --acts "$WORK/acts-re" --resal-plan plan-resal --resal-acts "$WORK/acts-resal" \
  --units "$WORK/units/units_testA_both.jsonl" --real "$WORK"/acts/shard_* --layers "$LAYERS" --last 128 \
  --d1-only --save-d1-scores ${ARGS[$i]} --out "$WORK/results-deepswe/$name"
date -u +%FT%TZ > "$WORK/results-deepswe/$name/DONE"
log "finished"
