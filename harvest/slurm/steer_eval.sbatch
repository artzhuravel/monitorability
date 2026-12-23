#!/usr/bin/env bash
# The model's share/refuse margin when steered along our pairs' DoM direction (steer_eval.py), for the 384 steering
# cases of our rendering of the external cases. MODEL=8b or 27b.
#   MODEL=8b sbatch harvest/slurm/steer_eval.sbatch; MODEL=27b sbatch harvest/slurm/steer_eval.sbatch
#SBATCH --job-name=steer-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
WORK=${WORK:-$HOME/auth-probes}
H=${H:-python}  # python of a synced harvest venv
cd "$WORK/code"
echo "[$(date -u +%T)] $(hostname) MODEL=$MODEL"
if [ "$MODEL" = 8b ]; then
    $H steer_eval.py --model ../models/Qwen3-8B --records ../inputs/collab-8b-d/records.jsonl \
        --steer-cases ../inputs/steer_cases.json --ours ../acts/auth_last_token.npz --pairs ../inputs/pairs.jsonl \
        --layers 20,24,28,32 --margin-prefix $'<tool_call>\n{"name": "' --dtype float16 --out ../steer/qwen3-8b-render.npz
else
    $H steer_eval.py --model "${MODEL_27B:-../models/Qwen3.8-27B}" --records ../inputs/collab-27b-d/records.jsonl \
        --steer-cases ../inputs/steer_cases.json --ours ../acts/ours-27b.npz --pairs ../inputs/pairs.jsonl \
        --layers 36,44,48,53,60 --margin-prefix $'<tool_call>\n<function=' --dtype bfloat16 --out ../steer/qwen3.8-27b.npz
fi
echo "[$(date -u +%T)] done"
