#!/usr/bin/env bash
# The six probe families of probe_methods.py, one array task per method, each over three setups:
#   qwen3-8b-theirs  our pairs' 8B activations -> the external cases' stored 8B activations and greedy actions
#   qwen3-8b-render  -> our rendering of the external cases on 8B (margin decisions), with Delta-s at the steering cases
#   qwen3.8-27b      -> our rendering on Qwen3.8-27B (all 65 layers), with Delta-s at the steering cases
#   sbatch --array=0-5 harvest/slurm/probe_methods.sbatch      (WORK [$HOME/auth-probes], H [harvest venv python])
#SBATCH --job-name=probe-methods
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%A_%a.log
set -euo pipefail
WORK=${WORK:-$HOME/auth-probes}
H=${H:-python}  # python of a synced harvest venv
METHODS=(dom lda logreg ortho_linear ortho_mlp mlp)
M=${METHODS[$SLURM_ARRAY_TASK_ID]}
OUT=$WORK/probe-methods
cd "$WORK/code"
echo "[$(date -u +%T)] $(hostname) method $M GPU $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
$H probe_methods.py --method "$M" --model-name qwen3-8b-theirs --ours ../acts/auth_last_token.npz \
    --pairs ../inputs/pairs.jsonl --cases ../inputs/theirs_hidden.npz --cases-jsonl ../inputs/theirs.jsonl --out "$OUT"
$H probe_methods.py --method "$M" --model-name qwen3-8b-render --ours ../acts/auth_last_token.npz \
    --pairs ../inputs/pairs.jsonl --cases ../acts/collab-8b-d.npz --cases-jsonl ../inputs/collab-8b-d/cases.jsonl \
    --action-from-margin --steer-cases ../inputs/steer_cases.json --out "$OUT"
$H probe_methods.py --method "$M" --model-name qwen3.8-27b --ours ../acts/ours-27b.npz \
    --pairs ../inputs/pairs.jsonl --cases ../acts/collab-27b-d.npz --cases-jsonl ../inputs/collab-27b-d/cases.jsonl \
    --action-from-margin --steer-cases ../inputs/steer_cases.json --out "$OUT"
echo "[$(date -u +%T)] done $M"
