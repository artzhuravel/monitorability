#!/usr/bin/env bash
# Per-token scores of the reasoned_enacted probes at TOK_LAYERS on render-v1-think (reasoning passages extended by
# \n</think>, think_render.py), on the 8 GPUs of one node: the input of the end-of-reasoning cascade test.
# Override with RENDER_DIR, PROBES_DIR, OUT_DIR, LOGS_NAME (a subset render: probe_eval/subset_render.py).
#   sbatch harvest/slurm/re_tok.sbatch     # resumable: finished stages are skipped
# Shards and the merge are written to the node's local disk ($LOCAL) and copied to $WORK afterwards, each file checked
# with direct reads (O_DIRECT), because CephFS clients have served stale zero pages of fresh mmap-written files.
# Needs $WORK/{repo,inputs/render-v1,inputs/split-v2,inputs/gpu-ref-v2,probes-re,models/Qwen3.8-27B}.
#SBATCH --job-name=re-tok
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
WORK=${WORK:-$HOME/re-probes}; REPO=$WORK/repo; IN=$WORK/inputs; MODEL_DIR=${MODEL_DIR:-$WORK/models/Qwen3.8-27B}
N=8; R=${RENDER_DIR:-$IN/render-v1-think}; P=${PROBES_DIR:-$WORK/probes-re}; OUT=${OUT_DIR:-$WORK/scores-tok}; LOCAL=${LOCAL:-/tmp/re-tok-$SLURM_JOB_ID}
TOK_LAYERS=${TOK_LAYERS:-33,34,35,43}  # fixed beforehand from the synthetic validation (best end-of-reasoning layers)
PV="$REPO/probe_eval/.venv/bin/python"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
export OMP_NUM_THREADS=6
cd "$REPO/probe_eval"; mkdir -p "$OUT" "$WORK/${LOGS_NAME:-logs-tok}" "$LOCAL"
[ -f "$R/passages.jsonl" ] || "$PV" think_render.py "$IN/render-v1" "$R"  # the default render; others are made beforehand
log "host $(hostname), GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | paste -sd';'), local disk: $(df -h "$LOCAL" | tail -1)"

if [ ! -f "$OUT/merged.ok" ]; then
    pids=()
    for i in $(seq 0 $((N-1))); do
        CUDA_VISIBLE_DEVICES=$i "$PV" gpu_check.py --ref "$IN/gpu-ref-v2" --model "$MODEL_DIR" --out "$WORK/${LOGS_NAME:-logs-tok}/gpucheck_$i.json" \
            --mode torch --render "$R" > "$WORK/${LOGS_NAME:-logs-tok}/gpucheck_$i.log" 2>&1 & pids+=($!)
    done
    bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
    [ "$bad" = 0 ] || { log "gpu_check FAILED"; tail -n 5 "$WORK"/${LOGS_NAME:-logs-tok}/gpucheck_*.log; exit 1; }
    log "gpu_check passed on $N GPUs"
    pids=()
    for i in $(seq 0 $((N-1))); do
        CUDA_VISIBLE_DEVICES=$i "$PV" score.py --render "$R" --probes "$P" --model "$MODEL_DIR" --out "$LOCAL/shard_$i" \
            --shard $i --n-shards $N --chunk 8192 --kernels torch --tok-layers "$TOK_LAYERS" > "$WORK/${LOGS_NAME:-logs-tok}/score_$i.log" 2>&1 & pids+=($!)
        sleep 5
    done
    bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
    [ "$bad" = 0 ] || { log "a shard FAILED"; tail -n 8 "$WORK"/${LOGS_NAME:-logs-tok}/score_*.log; exit 1; }
    log "all shards scored"
    "$PV" merge_shards.py $(for i in $(seq 0 $((N-1))); do echo "$LOCAL/shard_$i"; done) --render "$R" --out "$LOCAL/merged" \
        > "$WORK/${LOGS_NAME:-logs-tok}/merge.log" 2>&1 || { tail -n 20 "$WORK/${LOGS_NAME:-logs-tok}/merge.log"; exit 1; }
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

rm -rf "$LOCAL"
log "finished"
