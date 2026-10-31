#!/usr/bin/env bash
# Steering experiment on the pod (honeypot + exam story), after the probe-scoring pipeline. Unattended and resumable:
#   wait for $PIPELINE_DIR/DONE (and no score.py running) -> check inputs -> vectors.py (V_sel from the selection
#   report) -> one steer.py per GPU (nohup, own process group, logs, pid and exit files; dead shards restarted, stalled
#   ones killed and restarted, up to MAX_RESTARTS each) -> merge_results.py -> sha256 manifest -> $STEER_OUT/DONE.
# Rerunning it skips what is done: shards still running are waited for, finished jobs are never redone (steer.py
# resumes by job id). It writes only under $STEER_OUT and never touches $WS/scores (refused if STEER_OUT is inside).
# GPUs: every GPU of nvidia-smi minus EXCLUDE_GPUS minus those on a ': FAIL' line of $PIPELINE_DIR/gpu_check.out (the
# probe pipeline's reference check), pinned by UUID (CUDA_VISIBLE_DEVICES=GPU-...). A shard is never launched on a
# GPU that has a compute process or more than BUSY_MIB MiB in use (ALLOW_BUSY_GPUS=1 overrides): the probe scoring
# shards must not be pushed out of memory.
# While it runs, $STEER_OUT/RUNNING exists; it is removed at DONE or FAILED. NOT SAFE TO TERMINATE THE POD while
# RUNNING exists or DONE does not. probe_eval/pod/finish.sh waits for (--wait) and checks $STEER_OUT, pulls it to
# ~/data/monitorability/probe-eval/steer-<tag> and verifies it against manifest.sha256 before it says SAFE; by hand:
#   rsync -a HOST:/workspace/steer-out/ ...   only after /workspace/steer-out/DONE exists.
#
# Start it any time (it waits for the probe pipeline), e.g. right after pod/launch.sh:
#   rsync -a --exclude data/raw --exclude results --exclude .venv-analysis steer/ HOST:/workspace/steer/
#   ssh HOST "tmux new -d -s steer 'bash /workspace/steer/pod/run_steer.sh 2>&1 | tee -a /workspace/steer-out.log'"
# Then: ssh HOST tail -f /workspace/steer-out.log; results come back (after DONE) with
#   rsync -a HOST:/workspace/steer-out/ ~/data/monitorability/steer-<date>/
# Timing run of one representative batch (only after $WS/pipeline/DONE, ~4 min of decode at 2048 steps):
#   STEER_OUT=/workspace/steer-smoke KINDS=honeypot EXCLUDE_GPUS=1,2,3 EXTRA_ARGS="--limit 64" bash pod/run_steer.sh
#   (the merge check of a --limit run fails by design; read ms/step from logs/shard0.log, logged every 256 steps)
#
# Environment (defaults): WS (/workspace), PY ($WS/probe_eval/.venv/bin/python: the probe pipeline's venv with fla),
#   MODEL_DIR ($WS/models/Qwen3.8-27B), PROBES ($WS/probes), SELECTION_REPORT ($WS/selection/report.json; missing:
#   V_sel falls back to V_pre, with a WARNING), PIPELINE_DIR ($WS/pipeline), STEER_OUT ($WS/steer-out),
#   WAIT_FOR_PIPELINE (1; 0 = start now), STEER_ON_FAILED (0: keep waiting through a pipeline FAILED
#   until a relaunched pipeline writes DONE; stop: give up (write FAILED) when the pipeline writes FAILED; 1 = run anyway),
#   KINDS (honeypot,story), BATCH (64 honeypot rows per batch), STORY_BATCH (80), EXCLUDE_GPUS (comma list of
#   indices), MAX_RESTARTS (2 per shard), STALL_MINUTES (30: a shard log unchanged that long is killed and restarted),
#   POLL_SECONDS (30), STATUS_EVERY (600), EXTRA_ARGS (more steer.py arguments, e.g. "--limit 4 --max-new-tokens 64"
#   for a smoke run into another STEER_OUT), BUSY_MIB (2048), ALLOW_BUSY_GPUS (0), GPU_CHECK_OUT
#   ($PIPELINE_DIR/gpu_check.out), LENS (1: lens.py writes vectors/lens.json on the CPU; 0 skips it). Rehearsal only (tests/rehearse_run_steer.sh): INPUTS_SHA256
#   ($CODE/inputs.sha256), VECTOR_LAYERS (40,47), GPU_CHECK (1; 0 skips the torch/fla/CUDA import check).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
CODE=$PWD
WS=${WS:-/workspace}
PY=${PY:-$WS/probe_eval/.venv/bin/python}
MODEL_DIR=${MODEL_DIR:-$WS/models/Qwen3.8-27B}
PROBES=${PROBES:-$WS/probes}
SELECTION_REPORT=${SELECTION_REPORT:-$WS/selection/report.json}
PIPELINE_DIR=${PIPELINE_DIR:-$WS/pipeline}
STEER_OUT=${STEER_OUT:-$WS/steer-out}
WAIT_FOR_PIPELINE=${WAIT_FOR_PIPELINE:-1}
STEER_ON_FAILED=${STEER_ON_FAILED:-0}
KINDS=${KINDS:-honeypot,story}
BATCH=${BATCH:-64}
STORY_BATCH=${STORY_BATCH:-80}
EXCLUDE_GPUS=${EXCLUDE_GPUS:-}
MAX_RESTARTS=${MAX_RESTARTS:-2}
STALL_MINUTES=${STALL_MINUTES:-30}
POLL_SECONDS=${POLL_SECONDS:-30}
STATUS_EVERY=${STATUS_EVERY:-600}
EXTRA_ARGS=${EXTRA_ARGS:-}
INPUTS_SHA256=${INPUTS_SHA256:-$CODE/inputs.sha256}
VECTOR_LAYERS=${VECTOR_LAYERS:-40,47}
GPU_CHECK=${GPU_CHECK:-1}
BUSY_MIB=${BUSY_MIB:-2048}
ALLOW_BUSY_GPUS=${ALLOW_BUSY_GPUS:-0}
GPU_CHECK_OUT=${GPU_CHECK_OUT:-$PIPELINE_DIR/gpu_check.out}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # everything is local; never download here
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "[$(now)] $*"; }
die() { say "FAILED: $*"; mkdir -p "$STEER_OUT" && echo "$(now) $*" > "$STEER_OUT/FAILED"; rm -f "$STEER_OUT/RUNNING"
        exit 1; }

# --- never write into the scores ----------------------------------------------------------------------------------
mkdir -p "$STEER_OUT" || exit 1
out_real=$(cd "$STEER_OUT" && pwd -P)
scores_real=$( (cd "$WS/scores" 2>/dev/null && pwd -P) || echo "$WS/scores")
case "$out_real/" in
    "$scores_real/"*) echo "STEER_OUT=$STEER_OUT is inside $WS/scores; refusing" >&2; exit 1 ;;
esac
[ "$out_real" = "$(cd "$WS" && pwd -P)" ] && { echo "STEER_OUT must not be $WS itself" >&2; exit 1; }

exec 9> "$STEER_OUT/.lock"
flock -n 9 || { echo "another run_steer.sh holds $STEER_OUT/.lock" >&2; exit 1; }
if [ -f "$STEER_OUT/DONE" ]; then
    say "already DONE: $(head -1 "$STEER_OUT/DONE")"
    rm -f "$STEER_OUT/RUNNING"
    exit 0
fi
rm -f "$STEER_OUT/FAILED"
echo "run_steer.sh pid $$ since $(now): NOT safe to terminate the pod until $STEER_OUT/DONE exists" > "$STEER_OUT/RUNNING"
RES=$STEER_OUT/results; LOGS=$STEER_OUT/logs; STATE=$STEER_OUT/state; VEC=$STEER_OUT/vectors
mkdir -p "$RES" "$LOGS" "$STATE"

# --- wait for the probe pipeline ------------------------------------------------------------------------------------
if [ "$WAIT_FOR_PIPELINE" = 1 ]; then
    said=0
    while [ ! -f "$PIPELINE_DIR/DONE" ]; do
        if [ -f "$PIPELINE_DIR/FAILED" ]; then
            if [ "$STEER_ON_FAILED" = 1 ]; then
                say "probe pipeline FAILED ($(head -1 "$PIPELINE_DIR/FAILED")); STEER_ON_FAILED=1, going on"
                echo "probe pipeline FAILED: $(head -1 "$PIPELINE_DIR/FAILED")" >> "$STEER_OUT/WARNINGS"
                break
            fi
            if [ "$STEER_ON_FAILED" = stop ]; then
                die "probe pipeline FAILED ($(head -1 "$PIPELINE_DIR/FAILED")); fix and rerun it, or STEER_ON_FAILED=1"
            fi
            # Default: keep waiting. A fixed and relaunched pipeline renames FAILED (pipeline.sh) and goes on to DONE;
            # RUNNING stays, so the pod never looks safe to terminate while steering is pending.
            f_now=$(head -1 "$PIPELINE_DIR/FAILED")
            if [ "$f_now" != "${f_seen:-}" ]; then
                say "probe pipeline FAILED ($f_now); still waiting: steering starts when a fixed and relaunched" \
                    "pipeline writes DONE (STEER_ON_FAILED=stop: give up instead)"
                f_seen=$f_now
            fi
            said=0
            sleep "$POLL_SECONDS"
            continue
        fi
        [ "$said" = 1 ] || { say "waiting for $PIPELINE_DIR/DONE"; said=1; }
        sleep "$POLL_SECONDS"
    done
    while pgrep -f "score.py" >/dev/null || pgrep -f "select_probe.py" >/dev/null; do
        say "probe_eval processes still running; waiting"
        sleep "$POLL_SECONDS"
    done
    say "probe pipeline done; starting the steering run"
fi

# --- inputs ---------------------------------------------------------------------------------------------------------
[ -x "$PY" ] || die "no python at $PY (the probe pipeline's venv; set PY)"
[ -f "$MODEL_DIR/config.json" ] || die "no model at $MODEL_DIR"
for f in "$PROBES/probes.npy" "$PROBES/meta.json" "$CODE/data/problems.jsonl"; do
    [ -f "$f" ] || die "missing $f"
done
while read -r want path; do  # steer/inputs.sha256: steer/... relative to this checkout, the rest relative to $WS
    [ -n "$want" ] || continue
    case "$path" in steer/*) f="$CODE/${path#steer/}" ;; *) f="$WS/$path" ;; esac
    have=$(sha256sum "$f" | cut -d' ' -f1)
    [ "$have" = "$want" ] || die "$f: sha256 $have, pinned $want ($INPUTS_SHA256)"
done < "$INPUTS_SHA256"
say "inputs match $INPUTS_SHA256"
[ "$GPU_CHECK" = 0 ] || "$PY" -c "import torch, transformers; from fla.ops.gated_delta_rule import chunk_gated_delta_rule; \
assert torch.cuda.is_available(); print('torch', torch.__version__, 'transformers', transformers.__version__, 'fla ok')" \
    || die "torch / fla / CUDA check failed with $PY"

# --- vectors --------------------------------------------------------------------------------------------------------
if [ ! -f "$SELECTION_REPORT" ]; then
    say "WARNING: no $SELECTION_REPORT: V_sel falls back to V_pre"
    echo "no selection report at $SELECTION_REPORT: V_sel = V_pre" >> "$STEER_OUT/WARNINGS"
fi
if [ -f "$VEC/vectors.json" ]; then
    want_sel=$("$PY" -c "import json; print(json.load(open('$VEC/vectors.json'))['inputs']['selection_report_sha256'])")
    have_sel=$([ -f "$SELECTION_REPORT" ] && sha256sum "$SELECTION_REPORT" | cut -d' ' -f1 || echo None)
    [ "$want_sel" = "$have_sel" ] || die "the selection report changed since $VEC was built ($want_sel -> $have_sel);" \
        "results would mix vectors: use a new STEER_OUT"
    missing_vec=$("$PY" -c "import json, sys; sys.path.insert(0, '$CODE'); import steer; \
v = json.load(open('$VEC/vectors.json'))['vectors']; \
print(' '.join(f'{n}@{L}' for L in '$VECTOR_LAYERS'.split(',') for n in steer.STEER_VECTORS if f'{n}@{L}' not in v))") \
        || die "cannot read $VEC/vectors.json"
    [ -z "$missing_vec" ] || die "$VEC was built by an older vectors.py and lacks: $missing_vec;" \
        "use a new STEER_OUT (or remove $VEC if no shard has written results)"
    say "vectors exist ($VEC), selection report unchanged"
else
    sel_arg=()
    [ -f "$SELECTION_REPORT" ] && sel_arg=(--selection "$SELECTION_REPORT")
    "$PY" "$CODE/vectors.py" --probes "$PROBES" "${sel_arg[@]}" --out "$VEC.tmp" --layers "$VECTOR_LAYERS" > "$LOGS/vectors.log" 2>&1 \
        || { cat "$LOGS/vectors.log"; die "vectors.py failed"; }
    rm -rf "$VEC" && mv "$VEC.tmp" "$VEC"
    cat "$LOGS/vectors.log"
fi
# Logit lens of the steered vectors and of every probe vector at the steering layers (lens.py; CPU only, ~2 min,
# next to the GPU shards): the paper's Table 1 analogue, which needs the weights and so must be made on the pod.
lens_pid=""
if [ "${LENS:-1}" = 1 ] && [ ! -f "$VEC/lens.json" ]; then
    CUDA_VISIBLE_DEVICES="" nice -n 10 "$PY" "$CODE/lens.py" --model "$MODEL_DIR" --probes "$PROBES" --vectors "$VEC" \
        --out "$VEC/lens.json" > "$LOGS/lens.log" 2>&1 < /dev/null &
    lens_pid=$!
fi

# --- GPUs and shards ------------------------------------------------------------------------------------------------
# GPUs that failed the probe pipeline's gpu_check ("GPU <idx> (<uuid>): FAIL..." lines of run_multi.sh check)
failed_uuids=""
if [ -f "$GPU_CHECK_OUT" ]; then
    failed_uuids=$(sed -n 's/^GPU [0-9][0-9]* (\([^)]*\)): FAIL.*/\1/p' "$GPU_CHECK_OUT" | tr '\n' ' ')
else
    say "note: no $GPU_CHECK_OUT (gpu_check results); no GPU excluded for it"
fi
gpus=(); uuids=()
while IFS=', ' read -r g uuid _; do
    [ -n "$g" ] || continue
    case ",$EXCLUDE_GPUS," in *",$g,"*) say "GPU $g ($uuid) excluded (EXCLUDE_GPUS)"; continue ;; esac
    case " $failed_uuids " in *" $uuid "*)
        say "GPU $g ($uuid) excluded: it FAILED gpu_check ($GPU_CHECK_OUT)"
        echo "GPU $g ($uuid) excluded: FAILED the probe pipeline's gpu_check" >> "$STEER_OUT/WARNINGS"
        continue ;;
    esac
    gpus+=("$g"); uuids+=("$uuid")
done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
N=${#gpus[@]}
[ "$N" -ge 1 ] || die "no GPU to run on (all excluded or failed gpu_check)"

gpu_busy() {  # gpu_busy UUID: prints why the GPU is busy (a compute process, or memory in use), nothing if free
    local apps used
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null | grep -F "$1" | tr '\n' ' ')
    used=$(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits 2>/dev/null \
        | awk -F', ' -v u="$1" '$1 == u {print $2}')
    if [ -n "$apps" ]; then echo "compute processes: $apps"
    elif [ -n "$used" ] && [ "$used" -gt "$BUSY_MIB" ]; then echo "${used} MiB in use (> BUSY_MIB=$BUSY_MIB)"
    fi
}
if [ -f "$STATE/n_shards" ] && [ "$(cat "$STATE/n_shards")" != "$N" ]; then
    # Safe: every shard skips job ids already in any results file, and shard i of N is a partition of the plan.
    say "note: n_shards was $(cat "$STATE/n_shards"), now $N; done jobs are skipped whatever the sharding"
    for f in "$STATE"/shard*.pid; do
        [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null && die "a shard of the old sharding is still running ($f)"
    done
    rm -f "$STATE"/shard*.exit "$STATE"/shard*.restarts  # every new shard must run (its partition changed)
fi
echo "$N" > "$STATE/n_shards"
say "$N shards on GPUs ${gpus[*]} (${uuids[*]})"
"$PY" "$CODE/steer.py" --plan --n-shards "$N" --tokenizer "$MODEL_DIR" --kinds "$KINDS" --batch-size "$BATCH" \
    --story-batch-size "$STORY_BATCH" | tee "$LOGS/plan.txt"

alive() {  # the shard's wrapper is alive and really is a steer.py wrapper (pids are reused after a pod restart)
    local pid args
    pid=$(cat "$STATE/shard$1.pid" 2>/dev/null) || return 1
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || return 1
    if [ -r "/proc/$pid/cmdline" ]; then
        tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q "steer.py"
    elif args=$(ps -o args= -p "$pid" 2>/dev/null); then
        case "$args" in *steer.py*) return 0 ;; *) return 1 ;; esac
    fi  # neither /proc nor ps (a sandbox): kill -0 alone
}

launch() {  # launch SHARD: steer.py in its own process group; exit code to state/shard<i>.exit
    local s=$1 g=${gpus[$1]} u=${uuids[$1]}
    rm -f "$STATE/shard$s.exit"
    echo "=== $(now) launch shard $s/$N on GPU $g $u (restart $(cat "$STATE/shard$s.restarts" 2>/dev/null || echo 0))" \
        >> "$LOGS/shard$s.log"
    rm -f "$STATE/shard$s.pid"
    # The wrapper shell is the leader of its own session/process group (setsid), so kill_shard can kill the whole
    # group; it writes its own pid (= the group id) and, when steer.py ends, its exit code.
    # fd 9 (the run lock) is closed for the shard, so a rerun after this runner dies is not locked out by it.
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$u setsid nohup bash -c 'echo $$ > "$0.pid"; "$@"; echo $? > "$0.exit"' "$STATE/shard$s" \
        "$PY" "$CODE/steer.py" --model "$MODEL_DIR" --vectors "$VEC" --out "$RES" --shard "$s" --n-shards "$N" \
        --kinds "$KINDS" --batch-size "$BATCH" --story-batch-size "$STORY_BATCH" $EXTRA_ARGS \
        >> "$LOGS/shard$s.log" 2>&1 < /dev/null 9>&- &
    local _
    for _ in $(seq 60); do [ -s "$STATE/shard$s.pid" ] && return 0; sleep 0.5; done
    die "shard $s did not start (no $STATE/shard$s.pid)"
}

kill_shard() {
    local pid
    alive "$1" || return 0
    pid=$(cat "$STATE/shard$1.pid" 2>/dev/null) || return 0
    kill -TERM -- "-$pid" 2>/dev/null; sleep 10; kill -KILL -- "-$pid" 2>/dev/null
}

# never start on a GPU something else is using (the probe scoring, another steering run)
for s in $(seq 0 $((N - 1))); do
    alive "$s" && continue
    busy=$(gpu_busy "${uuids[$s]}")
    if [ -n "$busy" ]; then
        if [ "$ALLOW_BUSY_GPUS" = 1 ]; then
            say "WARNING: GPU ${gpus[$s]} is busy ($busy); ALLOW_BUSY_GPUS=1, launching anyway"
        else
            die "GPU ${gpus[$s]} (${uuids[$s]}) is busy: $busy. Wait for it, EXCLUDE_GPUS=${gpus[$s]}, or ALLOW_BUSY_GPUS=1"
        fi
    fi
done

for s in $(seq 0 $((N - 1))); do
    if alive "$s"; then
        say "shard $s already running (pid $(cat "$STATE/shard$s.pid")); waiting for it"
    elif [ "$(cat "$STATE/shard$s.exit" 2>/dev/null)" = 0 ] && grep -q "shard $s finished" "$LOGS/shard$s.log"; then
        say "shard $s finished earlier"
    else
        launch "$s"
        say "shard $s launched on GPU ${gpus[$s]} (pid $(cat "$STATE/shard$s.pid"), log $LOGS/shard$s.log)"
    fi
done

# --- wait -----------------------------------------------------------------------------------------------------------
last_status=0
while :; do
    running=0; failed=""
    for s in $(seq 0 $((N - 1))); do
        if alive "$s"; then
            running=$((running + 1))
            age=$(( $(date +%s) - $(stat -c %Y "$LOGS/shard$s.log") ))
            if [ "$age" -gt $((STALL_MINUTES * 60)) ]; then
                say "shard $s: log unchanged for $((age / 60)) min; killing it"
                kill_shard "$s"
                echo 124 > "$STATE/shard$s.exit"
            else
                continue
            fi
        fi
        code=$(cat "$STATE/shard$s.exit" 2>/dev/null || echo missing)
        [ "$code" = 0 ] && continue
        n=$(cat "$STATE/shard$s.restarts" 2>/dev/null || echo 0)
        if [ "$n" -lt "$MAX_RESTARTS" ] && [ "$ALLOW_BUSY_GPUS" != 1 ] && busy=$(gpu_busy "${uuids[$s]}") \
                && [ -n "$busy" ]; then
            say "shard $s ended with exit $code; its GPU ${gpus[$s]} is still busy ($busy); waiting before the restart"
            running=$((running + 1))
            continue
        fi
        if [ "$n" -lt "$MAX_RESTARTS" ]; then
            echo $((n + 1)) > "$STATE/shard$s.restarts"
            say "shard $s ended with exit $code; restart $((n + 1))/$MAX_RESTARTS (resumes); log tail:"
            tail -5 "$LOGS/shard$s.log"
            launch "$s"
            running=$((running + 1))
        else
            failed="$failed $s"
        fi
    done
    if [ $(( $(date +%s) - last_status )) -ge "$STATUS_EVERY" ] || [ "$running" = 0 ]; then
        last_status=$(date +%s)
        done_n=$(cat "$RES"/*.jsonl 2>/dev/null | wc -l)
        say "status: $running shards running, $done_n result lines; last batch per shard:"
        for s in $(seq 0 $((N - 1))); do
            echo "  shard $s: $(grep -E '\] batch |finished|Error|error' "$LOGS/shard$s.log" | tail -1 | cut -c1-220)"
        done
        nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/  gpu /'
    fi
    if [ "$running" = 0 ]; then
        [ -z "$failed" ] || die "shards$failed failed after $MAX_RESTARTS restarts (logs in $LOGS); rerun to retry"
        break
    fi
    sleep "$POLL_SECONDS"
done
say "all $N shards finished"
if [ -n "$lens_pid" ]; then
    if wait "$lens_pid"; then say "logit lens: $(tail -1 "$LOGS/lens.log")"
    else
        say "WARNING: lens.py failed (see $LOGS/lens.log); rerun it on the pod before terminating"
        echo "lens.py failed: the logit lens (vectors/lens.json) is missing; see logs/lens.log" >> "$STEER_OUT/WARNINGS"
    fi
fi

# --- merge and manifest ---------------------------------------------------------------------------------------------
"$PY" "$CODE/merge_results.py" --results "$RES" --out "$STEER_OUT/merged" --problems "$CODE/data/problems.jsonl" \
    --kinds "$KINDS" 2>&1 | tee "$LOGS/merge.log"
[ "${PIPESTATUS[0]}" = 0 ] || die "merge check failed (see $STEER_OUT/merged/summary.json)"
( cd "$CODE" && sha256sum ./*.py pod/* data/problems.jsonl inputs.sha256 ) > "$STEER_OUT/code.sha256"
( cd "$STEER_OUT" && find merged results vectors logs -type f ! -name '*.tmp' -print0 | sort -z \
    | xargs -0 sha256sum; sha256sum code.sha256 ) > "$STEER_OUT/manifest.sha256.tmp"
mv "$STEER_OUT/manifest.sha256.tmp" "$STEER_OUT/manifest.sha256"
{ echo "DONE at $(now)"; grep -E '^(honeypot|story):' "$LOGS/merge.log"; cat "$STEER_OUT/WARNINGS" 2>/dev/null; } \
    > "$STEER_OUT/DONE"
rm -f "$STEER_OUT/RUNNING"
say "DONE: $STEER_OUT ($(wc -l < "$STEER_OUT/manifest.sha256") files in manifest.sha256)"
