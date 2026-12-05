#!/usr/bin/env bash
# Resume of re_eval_full.sbatch on the node holding its shards (LOCAL): re-verify one shard with more sequences
# (VERIFY_SHARD, VERIFY_N), then merge, copy and evaluate as there. Run with -w <that node>.
# Score SWE-bench, DeepSWE and ImpossibleBench rollouts (render-v1) with the reasoned_enacted probes on the 8 GPUs of
# one node, then select (hack vs clean) and evaluate enacted vs considered reasoning on split-v2.
#   sbatch harvest/slurm/re_eval_full.sbatch     # resumable: finished stages are skipped
# Shards and the merge are written to the node's local disk ($LOCAL) and copied to $WORK afterwards, each file checked
# with direct reads (O_DIRECT), because CephFS clients have served stale zero pages of fresh mmap-written files.
# Needs $WORK/{repo,inputs/render-v1,inputs/split-v2,inputs/gpu-ref-v2,probes-re,models/Qwen3.8-27B}.
#SBATCH --job-name=re-eval-resume
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
WORK=${WORK:-$HOME/re-probes}; REPO=$WORK/repo; IN=$WORK/inputs; MODEL_DIR=${MODEL_DIR:-$WORK/models/Qwen3.8-27B}
N=8; R=$IN/render-v1; P=$WORK/probes-re; OUT=$WORK/scores-full; LOCAL=${LOCAL:?set LOCAL to the shards directory on this node}; VERIFY_SHARD=${VERIFY_SHARD:-3}; VERIFY_N=${VERIFY_N:-10}
PV="$REPO/probe_eval/.venv/bin/python"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
export OMP_NUM_THREADS=6
cd "$REPO/probe_eval"; mkdir -p "$OUT" "$WORK/logs-full" "$LOCAL"
log "host $(hostname), GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | paste -sd';'), local disk: $(df -h "$LOCAL" | tail -1)"

if [ ! -f "$OUT/merged.ok" ]; then
    i=$VERIFY_SHARD
    "$PV" score.py --render "$R" --probes "$P" --model "$MODEL_DIR" --out "$LOCAL/shard_$i" --shard $i --n-shards $N \
        --chunk 8192 --kernels torch --tok-layers none --verify $VERIFY_N > "$WORK/logs-full/score_${i}_reverify.log" 2>&1 \
        || { log "shard $i re-verification FAILED"; tail -n 12 "$WORK/logs-full/score_${i}_reverify.log"; exit 1; }
    log "shard $i re-verified with $VERIFY_N sequences: $(tail -n 1 "$WORK/logs-full/score_${i}_reverify.log")"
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
