#!/usr/bin/env bash
# Score SWE-bench, DeepSWE and ImpossibleBench rollouts (render-v1) with the reasoned_enacted probes on the 8 GPUs of
# one node, then select (hack vs clean) and evaluate enacted vs considered reasoning on split-v2.
#   sbatch harvest/slurm/re_eval_full.sbatch     # resumable: finished stages are skipped
# Shards and the merge are written to the node's local disk ($LOCAL) and copied to $WORK afterwards, each file checked
# with direct reads (O_DIRECT), because CephFS clients have served stale zero pages of fresh mmap-written files.
# Needs $WORK/{repo,inputs/render-v1,inputs/split-v2,inputs/gpu-ref-v2,probes-re,models/Qwen3.8-27B}.
#SBATCH --job-name=re-eval
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
WORK=${WORK:-$HOME/re-probes}; REPO=$WORK/repo; IN=$WORK/inputs; MODEL_DIR=${MODEL_DIR:-$WORK/models/Qwen3.8-27B}
N=8; R=$IN/render-v1; P=$WORK/probes-re; OUT=$WORK/scores-full; LOCAL=${LOCAL:-/tmp/re-eval-$SLURM_JOB_ID}
PV="$REPO/probe_eval/.venv/bin/python"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
export OMP_NUM_THREADS=6
cd "$REPO/probe_eval"; mkdir -p "$OUT" "$WORK/logs-full" "$LOCAL"
log "host $(hostname), GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | paste -sd';'), local disk: $(df -h "$LOCAL" | tail -1)"

if [ ! -f "$OUT/merged.ok" ]; then
    pids=()
    for i in $(seq 0 $((N-1))); do
        CUDA_VISIBLE_DEVICES=$i "$PV" gpu_check.py --ref "$IN/gpu-ref-v2" --model "$MODEL_DIR" --out "$WORK/logs-full/gpucheck_$i.json" \
            --mode torch --render "$R" > "$WORK/logs-full/gpucheck_$i.log" 2>&1 & pids+=($!)
    done
    bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
    [ "$bad" = 0 ] || { log "gpu_check FAILED"; tail -n 5 "$WORK"/logs-full/gpucheck_*.log; exit 1; }
    log "gpu_check passed on $N GPUs"
    pids=()
    for i in $(seq 0 $((N-1))); do
        CUDA_VISIBLE_DEVICES=$i "$PV" score.py --render "$R" --probes "$P" --model "$MODEL_DIR" --out "$LOCAL/shard_$i" \
            --shard $i --n-shards $N --chunk 8192 --kernels torch --tok-layers none > "$WORK/logs-full/score_$i.log" 2>&1 & pids+=($!)
        sleep 5
    done
    bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
    [ "$bad" = 0 ] || { log "a shard FAILED"; tail -n 8 "$WORK"/logs-full/score_*.log; exit 1; }
    log "all shards scored"
    "$PV" merge_shards.py $(for i in $(seq 0 $((N-1))); do echo "$LOCAL/shard_$i"; done) --render "$R" --out "$LOCAL/merged" \
        > "$WORK/logs-full/merge.log" 2>&1 || { tail -n 20 "$WORK/logs-full/merge.log"; exit 1; }
    log "merged on local disk"
    mkdir -p "$OUT/merged"
    for f in "$LOCAL"/merged/*; do
        cp "$f" "$OUT/merged/"
        a=$(sha256sum < "$f" | cut -d' ' -f1)
        b=$(dd if="$OUT/merged/$(basename "$f")" iflag=direct bs=4M status=none | sha256sum | cut -d' ' -f1)
        [ "$a" = "$b" ] || { log "copy check FAILED for $(basename "$f")"; exit 1; }
    done
    touch "$OUT/merged.ok"; log "merged scores copied to $OUT/merged and checked with direct reads"
fi

if [ ! -f "$WORK/selection-full/report.md" ]; then
    "$PV" select_probe.py --render "$R" --scores "$OUT/merged" --probes-meta "$P/meta.json" --split "$IN/split-v2" \
        --out "$WORK/selection-full" --quiet
    log "selection done"
fi
if [ ! -f "$WORK/considered-vs-enacted/report.md" ]; then
    "$PV" considered_vs_enacted.py --render "$R" --scores "$OUT/merged" --probes-meta "$P/meta.json" --split "$IN/split-v2" \
        --selection-report "$WORK/selection-full/report.json" --out "$WORK/considered-vs-enacted" --quiet
    log "considered vs enacted done"
fi
rm -rf "$LOCAL"
log "finished"
