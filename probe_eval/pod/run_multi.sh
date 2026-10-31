#!/usr/bin/env bash
# Score on every GPU of the pod at once: one score.py per GPU, each on its own shard of the prefix trees
# (score.py --shard I --n-shards N, balanced by estimated FLOPs), then one merged scores directory.
#   bash pod/run_multi.sh check          # gpu_check.py on every GPU in parallel; run refuses GPUs that did not pass
#   bash pod/run_multi.sh run [args]     # start or resume one score.py per shard on a passing GPU, in the background;
#                                        # args go to every score.py (e.g. --limit 1 --longest-first for a smoke run)
#   bash pod/run_multi.sh status         # per shard: sequences and FLOPs done, last progress line, ETA, errors
#   bash pod/run_multi.sh wait           # block until no shard runs, then status
#   bash pod/run_multi.sh running        # one line "I PID GPU" per live shard (nothing if none; for pod/pipeline.sh)
#   bash pod/run_multi.sh stop           # stop every shard (all resumable)
#   bash pod/run_multi.sh reuse-check [K]  # score.py --reuse-check K (default 3) for every shard at once, each on a
#                                        # passing GPU (its shard's own if free), in the foreground: K high-risk trees of
#                                        # the shard scored with prefix reuse and from scratch, compared, into a scratch
#                                        # dir (the shard's outputs untouched); logs reuse_check/shard_I.log, result
#                                        # shard_I/reuse_check.json; exit 0 only if every shard says REUSE CHECK OK
#   bash pod/run_multi.sh merge [args]   # merge the shards into $MERGED (args go to merge_shards.py,
#                                        # e.g. --allow-partial)
# Environment:
#   MODEL_DIR, RENDER, PROBES  as in run.sh (/workspace/models/Qwen3.8-27B, /workspace/render, /workspace/probes)
#   GPU_REF    gpu_check.py reference copied from the laptop (default /workspace/gpu-ref)
#   SHARDS     shard directories shard_I, logs shard_I.log, gpu_check/ (default /workspace/scores)
#   MERGED     merged scores (default $SHARDS/merged, ~78 GB on render-v1: stats 16.6 + close 6.0 + argmax 8.3 +
#              tok_cos 46.5 + tok_norm 0.7)
#   TOK_LAYERS score.py --tok-layers for every score.py (default: score.py's own, "24,32,40,48"; "none": no per-token
#              files). Must not change between runs into the same SHARDS (score.py refuses to resume otherwise)
#   VERIFY_FACTOR  score.py --verify-factor for every score.py (run's final verification and reuse-check; default
#              score.py's 1.0). Only the gates change, never the scores: score.py resumes a directory under another one
#   CHUNK      prefill chunk (default by the smallest GPU's memory, as run.sh: 16384 above 100 GB, else 8192)
#   CHECK_MODE gpu_check.py --mode (default both: fla vs the A100 reference, torch kernels vs the reference, and
#              fla vs torch, which is the comparison most sensitive to an fla miscompute)
#   CHECK_ARGS extra gpu_check.py arguments (default none: --render $RENDER with its default long sequences, ~32k,
#              ~128k and the longest, at the production chunk; e.g. CHECK_ARGS="--long-lengths 32768" to shorten it)
#   N_SHARDS   number of shards (default: GPUs that passed the check); fixed by the first run in $SHARDS/plan.env,
#              since a shard directory refuses another plan
#   GPU_CHECK_TIMEOUT  check: a timeout(1) duration per GPU (e.g. 120m; default none): a GPU whose gpu_check runs
#              longer is killed and FAILs (exit 124) while the others go on (pod/pipeline.sh sets it)
#   REUSE_CHECK_TIMEOUT  reuse-check: the same, per shard (e.g. 60m; default none; pod/pipeline.sh sets it)
#   EXCLUDE_GPUS  GPUs (nvidia-smi indices or uuids, space- or comma-separated) that every subcommand ignores, e.g. one
#              that hangs; N_SHARDS then counts the others
#   SKIP_GPU_CHECK=1  run on every GPU without a passing check (not recommended)
#   FORCE=1    let check rerun on a GPU that a running shard holds (it would load a second model next to it)
# Shard I runs with CUDA_VISIBLE_DEVICES=<GPU uuid>; pid in shard_I.pid, GPU in shard_I.gpu. A check result counts
# only for the GPU (uuid) it was made on. Every step is safe to rerun: run skips shards that are running or finished
# and resumes the others (score.py resumes per tree).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # CUDA indices = nvidia-smi indices (CUDA_VISIBLE_DEVICES uses uuids anyway)
MODEL_DIR=${MODEL_DIR:-/workspace/models/Qwen3.8-27B}
RENDER=${RENDER:-/workspace/render}
PROBES=${PROBES:-/workspace/probes}
GPU_REF=${GPU_REF:-/workspace/gpu-ref}
SHARDS=${SHARDS:-/workspace/scores}
MERGED=${MERGED:-$SHARDS/merged}
CHECK_MODE=${CHECK_MODE:-both}
CHECK_ARGS=${CHECK_ARGS:-}
PY=${PY:-$PWD/.venv/bin/python}  # not `uv run`: parallel processes must not sync the environment concurrently
CHECKS="$SHARDS/gpu_check"

[ -x "$PY" ] || { echo "$PY not found: run bash pod/setup.sh first" >&2; exit 1; }
mkdir -p "$SHARDS" "$CHECKS"

gpus() {  # index,uuid,memory per GPU, without the EXCLUDE_GPUS
    nvidia-smi --query-gpu=index,uuid,memory.total --format=csv,noheader,nounits | tr -d ' ' \
        | awk -F, -v ex=" $(echo "${EXCLUDE_GPUS:-}" | tr ',' ' ') " 'index(ex, " " $1 " ") == 0 && index(ex, " " $2 " ") == 0'
}

# per_gpu_limit DURATION CMD...: CMD, killed after DURATION if not empty (exit 124; needs coreutils timeout)
per_gpu_limit() {
    local d=$1
    shift
    if [ -n "$d" ] && command -v timeout >/dev/null; then
        timeout -k "${GPU_CHECK_KILL_AFTER:-60}" "$d" "$@"
    else
        "$@"
    fi
}

# alive <out>.pid [OUT [WORD]]: the pid in the file is a live (not zombie) score.py with --out OUT (default: the pid
# file's name without .pid) and, if given, WORD among its arguments. A bare kill -0 is not enough: after a pod restart
# the pid can belong to another process, and an unreaped zombie still answers kill -0.
alive() {
    local pidf=$1 out=${2:-${1%.pid}} word=${3:-} pid state args
    [ -f "$pidf" ] || return 1
    pid=$(cat "$pidf")
    [[ "$pid" =~ ^[0-9]+$ ]] || return 1
    if [ -r "/proc/$pid/stat" ] && [ -r "/proc/$pid/cmdline" ]; then
        state=$(sed 's/^.*) //' "/proc/$pid/stat" | cut -d' ' -f1)
        args=$(tr '\0' ' ' < "/proc/$pid/cmdline")
    elif [ -d /proc/self ] || ps -o pid= -p $$ >/dev/null 2>&1; then  # /proc without this pid: it is gone
        state=$(ps -o stat= -p "$pid" 2>/dev/null | tr -d ' ') || return 1
        args="$(ps -o args= -p "$pid" 2>/dev/null) " || return 1
    else  # neither /proc nor a usable ps (not a Linux pod): the pid alone
        kill -0 "$pid" 2>/dev/null
        return
    fi
    [ -n "$state" ] && [[ "$state" != Z* ]] && [[ "$args" == *score.py* ]] && [[ "$args" == *" --out $out "* ]] \
        && { [ -z "$word" ] || [[ "$args" == *" $word "* ]]; }
}

# passed <index> <uuid>: gpu_check passed on this very GPU (the uuid it ran on is the one nvidia-smi reports now)
passed() {
    [ "${SKIP_GPU_CHECK:-0}" = 1 ] && return 0
    [ "$(cat "$CHECKS/gpu_$1.exit" 2>/dev/null)" = 0 ] && [ "$(cat "$CHECKS/gpu_$1.uuid" 2>/dev/null)" = "$2" ]
}

# holder <index>: the shard whose live score.py runs on GPU <index> (empty if none)
holder() {
    local f i
    for f in "$SHARDS"/shard_*.pid; do
        [ -f "$f" ] || continue
        i=${f##*/shard_}; i=${i%.pid}
        if alive "$f" && [ "$(cat "$SHARDS/shard_$i.gpu" 2>/dev/null)" = "$1" ]; then echo "$i"; return; fi
    done
}

chunk() {  # by the smallest GPU (that passed the check, if any did), as run.sh does for one GPU
    local min_mem='' idx uuid mem
    while IFS=, read -r idx uuid mem; do
        if { passed "$idx" "$uuid" || [ "${1:-}" = all ]; } && { [ -z "$min_mem" ] || [ "${mem%%.*}" -lt "$min_mem" ]; }; then
            min_mem=${mem%%.*}
        fi
    done < <(gpus)
    echo "${CHUNK:-$([ "${min_mem:-0}" -gt 100000 ] && echo 16384 || echo 8192)}"
}

n_shards() {
    if [ -f "$SHARDS/plan.env" ]; then
        # shellcheck disable=SC1091
        . "$SHARDS/plan.env"
        if [ -n "${N_SHARDS_ENV:-}" ] && [ "$N_SHARDS_ENV" != "$N_SHARDS" ]; then
            echo "N_SHARDS=$N_SHARDS_ENV but $SHARDS/plan.env fixes $N_SHARDS (use another SHARDS dir)" >&2
            exit 1
        fi
        echo "$N_SHARDS"
    elif [ -n "${N_SHARDS_ENV:-}" ]; then
        echo "$N_SHARDS_ENV"
    else
        n=0
        while IFS=, read -r idx uuid mem; do
            if passed "$idx" "$uuid"; then n=$((n + 1)); fi
        done < <(gpus)
        echo "$n"
    fi
}
N_SHARDS_ENV=${N_SHARDS:-}
unset N_SHARDS

shard_dirs() { for i in $(seq 0 $(($1 - 1))); do echo "$SHARDS/shard_$i"; done; }
TOK_ARGS=()
if [ -n "${TOK_LAYERS:-}" ]; then TOK_ARGS=(--tok-layers "$TOK_LAYERS"); fi
TOK_ARGS+=(${VERIFY_FACTOR:+--verify-factor "$VERIFY_FACTOR"})  # before run's own args, which can override it

cmd=${1:-}
shift || true
case "$cmd" in
check)
    "$PY" pod/check_gpu_ref.py "$GPU_REF" || exit 1
    CK=$(chunk all)
    pids=()
    skipped=" "
    while IFS=, read -r idx uuid mem; do
        h=$(holder "$idx")
        if [ -n "$h" ] && [ "${FORCE:-0}" != 1 ]; then
            echo "GPU $idx ($uuid): shard $h is running on it, not rechecked (FORCE=1 to recheck anyway)"
            skipped="$skipped$idx "
            continue
        fi
        rm -f "$CHECKS/gpu_$idx.exit" "$CHECKS/gpu_$idx.uuid"
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) gpu_check --mode $CHECK_MODE on GPU $idx ($uuid), log $CHECKS/gpu_$idx.log"
        (
            set +e
            # shellcheck disable=SC2086
            CUDA_VISIBLE_DEVICES=$uuid per_gpu_limit "${GPU_CHECK_TIMEOUT:-}" "$PY" gpu_check.py --ref "$GPU_REF" --model "$MODEL_DIR" \
                --out "$CHECKS/gpu_$idx.json" --device cuda --mode "$CHECK_MODE" --render "$RENDER" \
                --chunks "64,$CK" --long-chunk "$CK" $CHECK_ARGS > "$CHECKS/gpu_$idx.log" 2>&1
            rc=$?
            echo "$uuid" > "$CHECKS/gpu_$idx.uuid"
            echo $rc > "$CHECKS/gpu_$idx.exit"
        ) &
        pids+=($!)
    done < <(gpus)
    if [ "${#pids[@]}" -gt 0 ]; then wait "${pids[@]}" || true; fi
    n_pass=0
    while IFS=, read -r idx uuid mem; do
        tag=$([[ "$skipped" == *" $idx "* ]] && echo " (earlier check)" || echo "")
        if passed "$idx" "$uuid"; then
            n_pass=$((n_pass + 1)); echo "GPU $idx ($uuid): PASS$tag"
        else
            rc=$(cat "$CHECKS/gpu_$idx.exit" 2>/dev/null || echo none)
            [ "$rc" = 124 ] && rc="124: timed out after ${GPU_CHECK_TIMEOUT:-?}"
            echo "GPU $idx ($uuid): FAIL$tag (exit $rc), last lines of $CHECKS/gpu_$idx.log:"
            tail -5 "$CHECKS/gpu_$idx.log" 2>/dev/null | sed 's/^/    /'
        fi
    done < <(gpus)
    echo "$n_pass GPUs passed"
    [ "$n_pass" -gt 0 ]
    ;;
run)
    N=$(n_shards)
    [ "$N" -gt 0 ] || { echo "no GPU passed gpu_check (bash pod/run_multi.sh check)" >&2; exit 1; }
    if [ ! -f "$SHARDS/plan.env" ]; then
        echo "N_SHARDS=$N" > "$SHARDS/plan.env"
        "$PY" score.py --render "$RENDER" --plan-shards "$N" | tee "$SHARDS/plan.txt"
    fi
    CHUNK=$(chunk)
    busy=" "
    for i in $(seq 0 $((N - 1))); do
        if alive "$SHARDS/shard_$i.pid"; then busy="$busy$(cat "$SHARDS/shard_$i.gpu") "; fi
    done
    for i in $(seq 0 $((N - 1))); do
        out="$SHARDS/shard_$i"
        if alive "$out.pid"; then
            echo "shard $i: running (pid $(cat "$out.pid"), GPU $(cat "$out.gpu"))"; continue
        fi
        if "$PY" merge_shards.py --finished "$out" 2>/dev/null; then
            echo "shard $i: finished"; continue
        fi
        gpu= ; uuid=
        while IFS=, read -r idx u mem; do
            if passed "$idx" "$u" && [[ "$busy" != *" $idx "* ]]; then gpu=$idx; uuid=$u; break; fi
        done < <(gpus)
        if [ -z "$gpu" ]; then
            echo "shard $i: no free GPU that passed gpu_check; rerun 'run' when one is free" >&2; continue
        fi
        busy="$busy$gpu "
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) shard $i/$N on GPU $gpu ($uuid): score.py --chunk $CHUNK $*" | tee -a "$out.log"
        CUDA_VISIBLE_DEVICES=$uuid nohup "$PY" score.py --render "$RENDER" --probes "$PROBES" --model "$MODEL_DIR" \
            --out "$out" --chunk "$CHUNK" --shard "$i" --n-shards "$N" ${TOK_ARGS[@]+"${TOK_ARGS[@]}"} "$@" \
            >> "$out.log" 2>&1 < /dev/null &
        echo $! > "$out.pid"
        echo "$gpu" > "$out.gpu"
    done
    echo "follow: tail -f $SHARDS/shard_*.log; progress: bash pod/run_multi.sh status"
    ;;
status)
    [ -f "$SHARDS/plan.env" ] || { echo "no run started in $SHARDS"; exit 0; }
    N=$(n_shards)
    for i in $(seq 0 $((N - 1))); do
        if alive "$SHARDS/shard_$i.pid"; then
            echo "shard_$i: process $(cat "$SHARDS/shard_$i.pid") alive on GPU $(cat "$SHARDS/shard_$i.gpu")"
        else
            echo "shard_$i: no process running"
        fi
    done
    # shellcheck disable=SC2046
    "$PY" merge_shards.py --status --render "$RENDER" $(shard_dirs "$N")
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
    ;;
running)
    [ -f "$SHARDS/plan.env" ] || exit 0
    N=$(n_shards)
    for i in $(seq 0 $((N - 1))); do
        if alive "$SHARDS/shard_$i.pid"; then echo "$i $(cat "$SHARDS/shard_$i.pid") $(cat "$SHARDS/shard_$i.gpu" 2>/dev/null)"; fi
    done
    ;;
wait)
    N=$(n_shards)
    while :; do
        running=0
        for i in $(seq 0 $((N - 1))); do
            if alive "$SHARDS/shard_$i.pid"; then running=$((running + 1)); fi
        done
        if [ "$running" -eq 0 ]; then break; fi
        sleep "${WAIT_SECONDS:-60}"
    done
    bash "$PWD/pod/run_multi.sh" status
    ;;
stop)
    N=$(n_shards)
    for i in $(seq 0 $((N - 1))); do
        if alive "$SHARDS/shard_$i.pid"; then
            kill "$(cat "$SHARDS/shard_$i.pid")" && echo "shard $i: stopped"
        fi
    done
    ;;
reuse-check)
    K=${1:-3}
    [[ "$K" =~ ^[0-9]+$ ]] && [ "$K" -gt 0 ] || { echo "reuse-check K: a positive number, not '$K'" >&2; exit 1; }
    [ -f "$SHARDS/plan.env" ] || { echo "no $SHARDS/plan.env: run 'run' (e.g. the smoke run) first" >&2; exit 1; }
    N=$(n_shards)
    RC="$SHARDS/reuse_check"
    mkdir -p "$RC"
    for i in $(seq 0 $((N - 1))); do
        if alive "$SHARDS/shard_$i.pid"; then echo "shard $i is running: the reuse check needs its GPU" >&2; exit 1; fi
        # a check left running by an interrupted pipeline holds a GPU (and a model): stopped, then run again
        if alive "$RC/shard_$i.pid" "$SHARDS/shard_$i" --reuse-check; then
            pid=$(cat "$RC/shard_$i.pid")
            echo "shard $i: stopping a reuse check left from an earlier run (pid $pid)"
            kill "$pid" 2>/dev/null || true
            for _ in $(seq 1 60); do alive "$RC/shard_$i.pid" "$SHARDS/shard_$i" --reuse-check || break; sleep 1; done
            if alive "$RC/shard_$i.pid" "$SHARDS/shard_$i" --reuse-check; then kill -9 "$pid" 2>/dev/null || true; sleep 2; fi
        fi
    done
    CHUNK=$(chunk)
    used=" " pids=() gpu_of=()
    for i in $(seq 0 $((N - 1))); do
        gpu= ; uuid=
        own=$(cat "$SHARDS/shard_$i.gpu" 2>/dev/null || true)
        while IFS=, read -r idx u mem; do  # the shard's own GPU first, then any free passing one
            if [ "$idx" = "$own" ] && passed "$idx" "$u" && [[ "$used" != *" $idx "* ]]; then gpu=$idx; uuid=$u; fi
        done < <(gpus)
        if [ -z "$gpu" ]; then
            while IFS=, read -r idx u mem; do
                if passed "$idx" "$u" && [[ "$used" != *" $idx "* ]]; then gpu=$idx; uuid=$u; break; fi
            done < <(gpus)
        fi
        [ -n "$gpu" ] || { echo "shard $i: no free GPU that passed gpu_check for the reuse check" >&2; exit 1; }
        used="$used$gpu "
        gpu_of[i]=$gpu
        rm -f "$RC/shard_$i.exit"
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) shard $i/$N on GPU $gpu ($uuid): score.py --reuse-check $K --chunk $CHUNK," \
             "log $RC/shard_$i.log"
        (
            set +e
            CUDA_VISIBLE_DEVICES=$uuid per_gpu_limit "${REUSE_CHECK_TIMEOUT:-}" "$PY" score.py --render "$RENDER" \
                --probes "$PROBES" --model "$MODEL_DIR" --out "$SHARDS/shard_$i" --chunk "$CHUNK" --shard "$i" \
                --n-shards "$N" ${TOK_ARGS[@]+"${TOK_ARGS[@]}"} --reuse-check "$K" > "$RC/shard_$i.log" 2>&1 < /dev/null &
            echo $! > "$RC/shard_$i.pid"
            wait $!
            echo $? > "$RC/shard_$i.exit"
        ) &
        pids+=($!)
    done
    if [ "${#pids[@]}" -gt 0 ]; then wait "${pids[@]}" || true; fi
    n_ok=0
    for i in $(seq 0 $((N - 1))); do
        rc=$(cat "$RC/shard_$i.exit" 2>/dev/null || echo none)
        line=$({ grep -E '^REUSE CHECK (OK|FAILED)' "$RC/shard_$i.log" 2>/dev/null || true; } | tail -1)
        if [ "$rc" = 0 ] && [[ "$line" == "REUSE CHECK OK"* ]] && [ -f "$SHARDS/shard_$i/reuse_check.json" ]; then
            n_ok=$((n_ok + 1))
            echo "shard $i (GPU ${gpu_of[i]}): $line"
        else
            [ "$rc" = 124 ] && rc="124: timed out after ${REUSE_CHECK_TIMEOUT:-?}"
            [ -n "$line" ] || line="REUSE CHECK FAILED: no verdict line (exit $rc)"
            [ -f "$SHARDS/shard_$i/reuse_check.json" ] || line="$line; no reuse_check.json"
            echo "shard $i (GPU ${gpu_of[i]}): $line (exit $rc), last lines of $RC/shard_$i.log:"
            tail -5 "$RC/shard_$i.log" 2>/dev/null | sed 's/^/    /' || true
        fi
    done
    echo "$n_ok/$N shards: REUSE CHECK $([ "$n_ok" = "$N" ] && echo OK || echo FAILED)"
    [ "$n_ok" = "$N" ]
    ;;
merge)
    N=$(n_shards)
    for i in $(seq 0 $((N - 1))); do
        if alive "$SHARDS/shard_$i.pid"; then echo "shard $i is still running" >&2; exit 1; fi
    done
    # shellcheck disable=SC2046
    "$PY" merge_shards.py --render "$RENDER" --out "$MERGED" $(shard_dirs "$N") "$@" 2>&1 | tee -a "$MERGED.log"
    exit "${PIPESTATUS[0]}"
    ;;
*)
    sed -n '2,42p' "$PWD/pod/run_multi.sh"
    exit 1
    ;;
esac
