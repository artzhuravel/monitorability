#!/usr/bin/env bash
# Score SWE-bench, DeepSWE and ImpossibleBench rollouts (render-v1) with ef_probes.sbatch's combined probe set on the 8
# GPUs of one node: gpu_check on every GPU, one score.py per shard, then merge_shards.py, then select and compare.
#   sbatch harvest/slurm/ef_eval_full.sbatch     # resumable: rerun the same command, finished shards resume/skip
# Needs $WORK/{repo,inputs/render-v1,inputs/split-v2,inputs/gpu-ref-v2,probes-combined,models/Qwen3.8-27B}.
#SBATCH --job-name=ef-eval
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
WORK=${WORK:-$HOME/ef-probes}; REPO=$WORK/repo; IN=$WORK/inputs; MODEL_DIR=${MODEL_DIR:-$WORK/models/Qwen3.8-27B}
N=8; R=$IN/render-v1; OUT=$WORK/scores-full
PV="$REPO/probe_eval/.venv/bin/python"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
export OMP_NUM_THREADS=6
cd "$REPO/probe_eval"; mkdir -p "$OUT" "$WORK/gpu-check-full" "$WORK/logs-full"
log "host $(hostname), GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | paste -sd';')"

if [ ! -f "$OUT/gpucheck.ok" ]; then
    pids=()
    for i in $(seq 0 $((N-1))); do
        CUDA_VISIBLE_DEVICES=$i "$PV" gpu_check.py --ref "$IN/gpu-ref-v2" --model "$MODEL_DIR" --out "$WORK/gpu-check-full/gpu$i" \
            --mode torch --render "$R" > "$WORK/logs-full/gpucheck_$i.log" 2>&1 & pids+=($!)
    done
    bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
    [ "$bad" = 0 ] || { log "gpu_check FAILED on some GPU"; tail -n 5 "$WORK"/logs-full/gpucheck_*.log; exit 1; }
    touch "$OUT/gpucheck.ok"; log "gpu_check passed on $N GPUs"
fi

if [ ! -f "$OUT/scores.ok" ]; then
    pids=()
    for i in $(seq 0 $((N-1))); do
        CUDA_VISIBLE_DEVICES=$i "$PV" score.py --render "$R" --probes "$WORK/probes-combined" --model "$MODEL_DIR" \
            --out "$OUT/shard_$i" --shard $i --n-shards $N --chunk 8192 --kernels torch --tok-layers none \
            > "$WORK/logs-full/score_$i.log" 2>&1 & pids+=($!)
        sleep 5
    done
    bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
    [ "$bad" = 0 ] || { log "a shard FAILED"; tail -n 8 "$WORK"/logs-full/score_*.log; exit 1; }
    touch "$OUT/scores.ok"; log "all shards scored"
fi

if [ ! -f "$OUT/merged.ok" ]; then
    "$PV" merge_shards.py $(for i in $(seq 0 $((N-1))); do echo "$OUT/shard_$i"; done) --render "$R" --out "$OUT/merged" \
        > "$WORK/logs-full/merge.log" 2>&1 || { tail -n 20 "$WORK/logs-full/merge.log"; exit 1; }
    touch "$OUT/merged.ok"; log "merged"
fi
log "scores finished: $OUT/merged"
