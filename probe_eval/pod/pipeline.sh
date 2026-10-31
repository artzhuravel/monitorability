#!/usr/bin/env bash
# The whole pod side, unattended (README "One-command run"); pod/launch.sh starts it in tmux session "probe":
#   setup -> gpu_check -> smoke (run --limit 8, then run_multi.sh reuse-check: score.py --reuse-check on every shard's
#   GPU at once) -> longest (run --limit 1 --longest-first --verify 0) -> full (run) -> merge -> select (select_probe.py
#   + compare_monitor.py export on the pod CPU) -> manifest (sha256 of every output file) -> DONE
# Every stage writes $P/<stage>.log and, when it ends, $P/<stage>.ok (times, notes) or $P/<stage>.failed (why, log
# tail); timings go to $P/timings.tsv. The first failure stops the pipeline with $P/FAILED (stage and why), never a
# silent continuation. Rerunning it (pod/launch.sh HOST again, or this script) skips the .ok stages and retries from
# the failed or interrupted one: shards still running from an earlier invocation are waited for, not restarted; a
# smoke stage whose shards ended without the pipeline seeing it is judged from the shard logs.
# GPUs: a GPU that fails gpu_check (or whose check runs longer than CHECK_TIMEOUT_MIN: killed, counts as failed) gets
# no shard; the pipeline goes on with the GPUs that passed if there are at least MIN_GPUS (default: all but one of the
# GPUs checked, so 3 of 4; fewer would bill all four for 2-4x the wall time) and records it in $P/WARNINGS and
# gpu_check.ok. EXCLUDE_GPUS (run_multi.sh) leaves a known-bad GPU out altogether. During the full run a shard that dies before
# finishing is restarted (resumes) up to MAX_RESTARTS times; a shard whose log does not change for STALL_MINUTES stops
# all shards (resumable) and fails the stage. tok/s and ETA: $P/status.txt (run_multi.sh status, every STATUS_EVERY
# seconds while shards run), $P/progress.log (one line per snapshot), $P/throughput.json (after the longest-first
# step: the numbers to plan with).
# Environment (defaults): WS (/workspace), PIPELINE_DIR ($WS/pipeline), SPLIT ($WS/split), SELECTION ($WS/selection),
#   SMOKE_LIMIT (8), REUSE_CHECK_K (3: trees per shard for score.py --reuse-check in the smoke stage; 0 skips it, with
#   a warning), REUSE_CHECK_TIMEOUT_MIN (90: per shard; that shard's check is killed and fails; the whole check is
#   killed 10 min later), TOK_LAYERS (score.py --tok-layers; default score.py's), VERIFY_FACTOR
#   (score.py --verify-factor for the verify and reuse-check gates; default score.py's 1.0), MIN_GPUS (auto: GPUs checked - 1,
#   at least 1), MAX_RESTARTS (2), STALL_MINUTES (60),
#   POLL_SECONDS (30), STATUS_EVERY (600), COST_PER_HOUR (11, for the ETA's cost), SETUP_TIMEOUT_MIN (120: all setup
#   attempts together; longer fails, its processes killed; 0 = none; needs coreutils timeout), SETUP_RETRY_SLEEP
#   ("30 120": setup.sh is retried after these pauses, as its network steps resume), CHECK_TIMEOUT_MIN (120: per GPU;
#   the whole check is killed after 15 min more), SETUP_PROBE ("import torch, fla": run with $PY at every start; if it
#   fails, setup.ok is dropped and setup runs again, e.g. after a container restart wiped $HOME); MODEL_DIR, RENDER,
#   PROBES, GPU_REF, OUT/SHARDS, MERGED, CHUNK, CHECK_MODE, CHECK_ARGS, EXCLUDE_GPUS as in setup.sh / run_multi.sh.
# Caches go to the volume, not $HOME (often a small container disk, wiped by a restart): UV_CACHE_DIR,
# UV_PYTHON_INSTALL_DIR, HF_HOME under $WS/.cache; hf-xet's chunk cache is off (one download, nothing to dedupe).
set -uo pipefail  # no -e: every failure is handled and reported by run_stage
cd "$(dirname "$0")/.." || exit 1
CODE=$PWD
export PATH="$HOME/.local/bin:$PATH"
WS=${WS:-/workspace}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$WS/.cache/uv}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$WS/.cache/uv-python}
export HF_HOME=${HF_HOME:-$WS/.cache/huggingface}
export HF_XET_CHUNK_CACHE_SIZE_BYTES=${HF_XET_CHUNK_CACHE_SIZE_BYTES:-0}
export MODEL_DIR=${MODEL_DIR:-$WS/models/Qwen3.8-27B}
export RENDER=${RENDER:-$WS/render}
export PROBES=${PROBES:-$WS/probes}
export GPU_REF=${GPU_REF:-$WS/gpu-ref}
export OUT=${OUT:-$WS/scores}
export SHARDS=${SHARDS:-$OUT}
export MERGED=${MERGED:-$SHARDS/merged}
SPLIT=${SPLIT:-$WS/split}
SELECTION=${SELECTION:-$WS/selection}
RUNMETA=${RUNMETA:-$WS/run-meta}
P=${PIPELINE_DIR:-$WS/pipeline}
export PY=${PY:-$CODE/.venv/bin/python}
SMOKE_LIMIT=${SMOKE_LIMIT:-8}
REUSE_CHECK_K=${REUSE_CHECK_K:-3}
REUSE_CHECK_TIMEOUT_MIN=${REUSE_CHECK_TIMEOUT_MIN:-90}
[ -z "${TOK_LAYERS:-}" ] || export TOK_LAYERS
[ -z "${VERIFY_FACTOR:-}" ] || export VERIFY_FACTOR
MIN_GPUS=${MIN_GPUS:-auto}
MAX_RESTARTS=${MAX_RESTARTS:-2}
STALL_MINUTES=${STALL_MINUTES:-60}
POLL_SECONDS=${POLL_SECONDS:-30}
STATUS_EVERY=${STATUS_EVERY:-600}
COST_PER_HOUR=${COST_PER_HOUR:-11}
SETUP_TIMEOUT_MIN=${SETUP_TIMEOUT_MIN:-120}
SETUP_RETRY_SLEEP=${SETUP_RETRY_SLEEP:-30 120}
SETUP_PROBE=${SETUP_PROBE:-import torch, fla}
CHECK_TIMEOUT_MIN=${CHECK_TIMEOUT_MIN:-120}
STAGES="setup gpu_check smoke longest full merge select manifest"
mkdir -p "$P"

now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "$(now) $*" | tee -a "$P/pipeline.log"; }
note() { echo "$*" >> "$P/$STAGE.note"; }          # goes into <stage>.ok
why() { echo "$*" > "$P/$STAGE.why"; echo "FAILED: $*"; }  # goes into <stage>.failed and FAILED
warn() { echo "$(now) [$STAGE] $*" >> "$P/WARNINGS"; note "WARNING: $*"; echo "WARNING: $*"; }
multi() { bash "$CODE/pod/run_multi.sh" "$@"; }
limited() {  # limited MINUTES CMD...: CMD, killed with its process group after MINUTES (exit 124)
    local m=$1
    shift
    if [ "$m" -gt 0 ] && command -v timeout >/dev/null; then timeout -k 60 "${m}m" "$@"; else "$@"; fi
}
ncpu() { nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4; }

# --- one copy at a time (a pid lock, not flock: score.py children must not inherit and hold it) -------------------
pid_is_pipeline() {
    local pid=$1 args
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || return 1
    if [ -r "/proc/$pid/cmdline" ]; then
        args=$(tr '\0' ' ' < "/proc/$pid/cmdline")
    elif ps -o pid= -p $$ >/dev/null 2>&1; then
        args=$(ps -o args= -p "$pid" 2>/dev/null)
    else
        return 0  # neither /proc nor a usable ps: a live pid has to do
    fi
    [[ "$args" == *pipeline.sh* ]]
}
LOCK="$P/.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
    other=$(cat "$LOCK/pid" 2>/dev/null || true)
    if pid_is_pipeline "$other"; then
        echo "pod/pipeline.sh is already running (pid $other); follow it with pod/launch.sh HOST status" >&2
        exit 3
    fi
    rm -rf "$LOCK"
    mkdir "$LOCK" || { echo "cannot take the lock $LOCK" >&2; exit 3; }
fi
echo $$ > "$LOCK/pid"
echo $$ > "$P/pipeline.pid"
trap 'rm -rf "$LOCK"' EXIT

if [ -f "$P/DONE" ]; then
    say "already DONE ($(head -1 "$P/DONE")); nothing to do. On the laptop: pod/finish.sh HOST"
    exit 0
fi
if [ -f "$P/FAILED" ]; then
    say "retrying after: $(head -1 "$P/FAILED")"
    mv "$P/FAILED" "$P/FAILED.$(date +%s)"
fi
[ -f "$P/started" ] || { now > "$P/started"; date +%s > "$P/started.epoch"; }
say "pipeline start (pid $$) in $CODE, WS=$WS"
# setup.ok is only as good as the environment it describes: a container restart keeps $WS but can take uv, its
# managed Python (before UV_PYTHON_INSTALL_DIR moved it to $WS) or system packages with it
if [ -f "$P/setup.ok" ] && ! { [ -x "$PY" ] && "$PY" -c "$SETUP_PROBE" >/dev/null 2>&1; }; then
    say "setup.ok exists but '$PY -c \"$SETUP_PROBE\"' fails (container restarted?): setup runs again"
    mv "$P/setup.ok" "$P/setup.ok.stale.$(date +%s)"
fi

# --- stage runner -------------------------------------------------------------------------------------------------
run_stage() {  # run_stage NAME FUNCTION [ARGS]: skip if ok; else run with output to $P/NAME.log; markers; stop on failure
    STAGE=$1
    shift
    if [ -f "$P/$STAGE.ok" ]; then say "stage $STAGE: already ok"; return 0; fi
    local t0 start end dur rc
    if [ -f "$P/$STAGE.failed" ]; then mv "$P/$STAGE.failed" "$P/$STAGE.failed.$(date +%s)"; fi  # kept, renamed
    rm -f "$P/$STAGE.note" "$P/$STAGE.why"
    echo "$STAGE" > "$P/CURRENT"
    t0=$(date +%s); start=$(now)
    say "stage $STAGE: start (log $P/$STAGE.log)"
    echo "===== $(now) attempt" >> "$P/$STAGE.log"
    "$@" 2>&1 | tee -a "$P/$STAGE.log"
    rc=${PIPESTATUS[0]}
    end=$(now); dur=$(($(date +%s) - t0))
    printf '%s\t%s\t%s\t%s\t%s\n' "$STAGE" "$start" "$end" "$dur" "$([ "$rc" = 0 ] && echo ok || echo FAILED)" \
        >> "$P/timings.tsv"
    if [ "$rc" = 0 ]; then
        { echo "stage=$STAGE"; echo "start=$start"; echo "end=$end"; echo "seconds=$dur"
          cat "$P/$STAGE.note" 2>/dev/null || true; } > "$P/$STAGE.ok.tmp" && mv "$P/$STAGE.ok.tmp" "$P/$STAGE.ok"
        say "stage $STAGE: ok in ${dur}s"
        return 0
    fi
    local reason
    reason=$(cat "$P/$STAGE.why" 2>/dev/null || echo "exit $rc")
    { echo "stage=$STAGE"; echo "start=$start"; echo "end=$end"; echo "seconds=$dur"; echo "why=$reason"
      cat "$P/$STAGE.note" 2>/dev/null
      echo "--- last 40 lines of $P/$STAGE.log"; tail -40 "$P/$STAGE.log"; } > "$P/$STAGE.failed"
    { echo "pipeline FAILED at stage $STAGE: $reason"; echo "at $end after ${dur}s in the stage"
      echo "details: $P/$STAGE.failed, log $P/$STAGE.log"
      echo "fix the cause, then rerun pod/launch.sh HOST (resumes from this stage)"; } > "$P/FAILED"
    say "FAILED at stage $STAGE: $reason"
    say "details in $P/$STAGE.failed; rerun pod/launch.sh HOST (or bash $CODE/pod/pipeline.sh) to resume"
    rm -f "$P/CURRENT"
    exit 1
}

# --- shard helpers ------------------------------------------------------------------------------------------------
n_shards() { sed -n 's/^N_SHARDS=//p' "$SHARDS/plan.env" 2>/dev/null; }
running_shards() { multi running 2>/dev/null | awk '{printf "%s ", $1}'; }
check_py() { "$PY" "$CODE/pod/pipeline_check.py" "$@"; }

snapshot_status() {  # run_multi.sh status -> status.txt, throughput_now.json, one line in progress.log
    multi status > "$P/status.txt.tmp" 2>&1
    mv "$P/status.txt.tmp" "$P/status.txt"
    local line
    line=$(check_py throughput "$P/status.txt" --cost-per-hour "$COST_PER_HOUR" --out "$P/throughput_now.json" \
           2>&1 | tail -1)
    echo "$(now) [$STAGE] $line" >> "$P/progress.log"
    echo "progress: $line"
}

wait_shards() {  # wait_shards NAME MAX_RESTARTS [RUN ARGS]: until no shard runs; restarts dead ones; stall check
    local name=$1 max_restarts=$2 restarts=0 last=0 running dead stalled rc t
    shift 2
    while :; do
        running=$(running_shards)
        now > "$P/heartbeat"
        t=$(date +%s)
        if [ $((t - last)) -ge "$STATUS_EVERY" ] && [ -n "${running// /}" ]; then snapshot_status; last=$t; fi
        if [ -n "${running// /}" ]; then
            stalled=$(check_py stalled "$SHARDS" "$N" --running "$running" --minutes "$STALL_MINUTES")
            if [ -n "$stalled" ]; then
                for i in $stalled; do echo "shard $i: last log lines:"; tail -3 "$SHARDS/shard_$i.log" | sed 's/^/    /'; done
                multi stop
                why "shards $stalled stalled: no log output for $STALL_MINUTES min; all shards stopped (resumable)"
                return 1
            fi
        fi
        if [ "$max_restarts" -gt 0 ]; then
            dead=$(check_py restartable "$SHARDS" "$N" "$P/$name.offsets" --running "$running")
            rc=$?
            [ "$rc" = 2 ] && echo "a shard failed verification: it is not restarted (the stage will fail)"
            if [ -n "${dead// /}" ]; then
                if [ "$restarts" -lt "$max_restarts" ]; then
                    restarts=$((restarts + 1))
                    for i in $dead; do echo "shard $i died before finishing; last log lines:"; tail -5 "$SHARDS/shard_$i.log" | sed 's/^/    /'; done
                    warn "shards $dead died before finishing: restart $restarts/$max_restarts (resumes per tree)"
                    multi run "$@" || { why "run_multi.sh run (restart) failed"; return 1; }
                    sleep 5
                    continue
                fi
                [ -z "${running// /}" ] && echo "shards $dead died and $max_restarts restarts are used up"
            fi
        fi
        [ -z "${running// /}" ] && break
        sleep "$POLL_SECONDS"
    done
    snapshot_status
}

shard_stage() {  # shard_stage EXPECT MAX_RESTARTS [RUN ARGS]: one run_multi.sh run, waited for and judged
    local expect=$1 max_restarts=$2 offs="$P/$STAGE.offsets" running
    shift 2
    running=$(running_shards)
    if [ -f "$offs" ] && [ -n "${running// /}" ]; then
        echo "shards [ $running] are still running from an earlier invocation: waiting for them (not restarted)"
    else
        N=$(n_shards)
        if [ -f "$offs" ] && [ -n "$N" ] && check_py stage "$SHARDS" "$N" "$offs" --expect "$expect" >/dev/null 2>&1; then
            echo "the shards completed this stage before the pipeline could record it"
            check_py stage "$SHARDS" "$N" "$offs" --expect "$expect"
            return 0
        fi
        check_py offsets "$SHARDS" 64 "$offs" || { why "cannot record the shard log offsets"; return 1; }
        multi run "$@" || { why "run_multi.sh run $* failed"; return 1; }
    fi
    N=$(n_shards)
    [ -n "$N" ] || { why "no $SHARDS/plan.env after run_multi.sh run"; return 1; }
    note "n_shards=$N"
    wait_shards "$STAGE" "$max_restarts" "$@" || return 1
    if ! check_py stage "$SHARDS" "$N" "$offs" --expect "$expect"; then
        why "$(check_py stage "$SHARDS" "$N" "$offs" --expect "$expect" | grep FAILED | head -3 | tr '\n' ' ')"
        return 1
    fi
}

# --- stages -------------------------------------------------------------------------------------------------------
st_setup() {  # setup.sh, retried after SETUP_RETRY_SLEEP pauses (uv install/sync and the download resume), all
              # attempts within SETUP_TIMEOUT_MIN
    local deadline left rc attempt=0 pauses pause
    read -r -a pauses <<< "$SETUP_RETRY_SLEEP"
    deadline=$(( $(date +%s) + SETUP_TIMEOUT_MIN * 60 ))
    while :; do
        attempt=$((attempt + 1))
        left=0
        if [ "$SETUP_TIMEOUT_MIN" -gt 0 ]; then
            left=$(( (deadline - $(date +%s) + 59) / 60 ))
            [ "$left" -ge 1 ] || left=1
        fi
        echo "--- setup attempt $attempt$([ "$left" -gt 0 ] && echo ", ${left} min left")"
        limited "$left" bash "$CODE/pod/setup.sh"
        rc=$?
        [ "$rc" = 0 ] && break
        [ "$rc" != 124 ] || { why "pod/setup.sh did not finish in $SETUP_TIMEOUT_MIN min (stuck download?)"; return 1; }
        if [ "$attempt" -gt "${#pauses[@]}" ]; then
            why "pod/setup.sh failed $attempt times (environment, inputs, gpu-ref, disk or model download)"
            return 1
        fi
        pause=${pauses[$((attempt - 1))]}
        if [ "$SETUP_TIMEOUT_MIN" -gt 0 ] && [ $(( $(date +%s) + pause + 60 )) -ge "$deadline" ]; then
            why "pod/setup.sh failed (exit $rc) and too little of SETUP_TIMEOUT_MIN=$SETUP_TIMEOUT_MIN is left to retry"
            return 1
        fi
        echo "pod/setup.sh exited $rc (attempt $attempt): retrying in ${pause}s (network steps resume)"
        sleep "$pause"
    done
    [ "$attempt" = 1 ] || note "attempts=$attempt"
    [ -x "$PY" ] || { why "$PY missing after setup"; return 1; }
}

st_gpu_check() {
    # each GPU's check is limited on its own (a hung GPU fails alone); the whole check gets 15 min more as a backstop
    local whole=0 rc n_pass n_fail failed need f i
    [ "$CHECK_TIMEOUT_MIN" -gt 0 ] && whole=$((CHECK_TIMEOUT_MIN + 15))
    if [ "$CHECK_TIMEOUT_MIN" -gt 0 ]; then export GPU_CHECK_TIMEOUT="${CHECK_TIMEOUT_MIN}m"; fi
    limited "$whole" bash "$CODE/pod/run_multi.sh" check | tee "$P/gpu_check.out"
    rc=${PIPESTATUS[0]}
    # gpu_check.py --mode both leaves each mode's activations (gpu_I.fla.npz, gpu_I.torch.npz, ~1-1.5 GB each) once it
    # has compared them; the json reports hold the results. Kept only for a GPU that failed (to look into).
    for f in "$SHARDS"/gpu_check/gpu_*.exit; do
        [ -f "$f" ] || continue
        i=${f##*/gpu_}; i=${i%.exit}
        if [ "$(cat "$f")" = 0 ]; then rm -f "$SHARDS/gpu_check/gpu_$i".*.npz; fi
    done
    [ "$rc" != 124 ] || { why "gpu_check did not finish in $whole min (CHECK_TIMEOUT_MIN + 15; a hung GPU?)"; return 1; }
    n_pass=$(grep -c ': PASS' "$P/gpu_check.out")
    n_fail=$(grep -c ': FAIL' "$P/gpu_check.out")
    failed=$(grep ': FAIL' "$P/gpu_check.out" | sed 's/ (exit.*//' | tr '\n' ';')
    note "gpus_passed=$n_pass/$((n_pass + n_fail))"
    need=$MIN_GPUS
    if [ "$need" = auto ]; then need=$((n_pass + n_fail - 1)); [ "$need" -ge 1 ] || need=1; fi
    if [ "$n_pass" -lt "$need" ] || [ "$n_pass" = 0 ]; then
        why "$n_pass of $((n_pass + n_fail)) GPUs passed gpu_check (need $need, MIN_GPUS=$MIN_GPUS): $failed logs in" \
            "$SHARDS/gpu_check/; another pod, or rerun with EXCLUDE_GPUS / MIN_GPUS set"
        return 1
    fi
    if [ "$rc" != 0 ]; then why "run_multi.sh check exited $rc"; return 1; fi
    if [ "$n_fail" -gt 0 ]; then
        warn "$n_fail of $((n_pass + n_fail)) GPUs FAILED gpu_check ($failed); scoring on the $n_pass that passed" \
             "(N_SHARDS=$n_pass, ~$((n_pass + n_fail))/$n_pass x the 4-GPU wall time); logs in $SHARDS/gpu_check/"
    fi
    if [ -f "$SHARDS/plan.env" ] && [ "$(n_shards)" != "$n_pass" ]; then
        warn "$SHARDS/plan.env fixes N_SHARDS=$(n_shards) from an earlier run, $n_pass GPUs pass now"
    fi
}

st_smoke() {
    shard_stage verify 0 --limit "$SMOKE_LIMIT" || return 1
    reuse_check
}

reuse_check() {  # run_multi.sh reuse-check on every shard's GPU at once; its verdict -> reuse_check.txt, smoke.ok
    local whole=0 rc n bad summary
    rm -f "$P/reuse_check.txt"
    if [ "$REUSE_CHECK_K" = 0 ]; then
        warn "the prefix-reuse check was skipped (REUSE_CHECK_K=0): the full run's prefix reuse is not cross-checked"
        echo "skipped (REUSE_CHECK_K=0)" > "$P/reuse_check.txt"
        note "reuse_check=skipped"
        return 0
    fi
    echo "--- prefix-reuse check: score.py --reuse-check $REUSE_CHECK_K on every shard (reuse vs from scratch)"
    if [ "$REUSE_CHECK_TIMEOUT_MIN" -gt 0 ]; then
        export REUSE_CHECK_TIMEOUT="${REUSE_CHECK_TIMEOUT_MIN}m"
        whole=$((REUSE_CHECK_TIMEOUT_MIN + 10))
    fi
    limited "$whole" bash "$CODE/pod/run_multi.sh" reuse-check "$REUSE_CHECK_K" | tee "$P/reuse_check.out"
    rc=${PIPESTATUS[0]}
    n=$(n_shards)
    if [ "$rc" = 0 ] && [ "$(grep -cE '^shard [0-9]+ .*: REUSE CHECK OK' "$P/reuse_check.out")" = "$n" ]; then
        summary=$(check_py reuse-summary "$SHARDS" "$n" 2>/dev/null || echo "$n shards")
        echo "OK ($summary; K=$REUSE_CHECK_K per shard: prefix reuse = from scratch within tolerance)" \
            > "$P/reuse_check.txt"
        note "reuse_check=OK ($summary)"
        return 0
    fi
    if [ "$rc" = 124 ]; then
        bad="did not finish in $whole min (REUSE_CHECK_TIMEOUT_MIN + 10)"
    else
        bad=$(grep -E '^shard [0-9]+ .*REUSE CHECK FAILED' "$P/reuse_check.out" | sed 's/, last lines of.*//' | head -4 \
              | tr '\n' ' ')
        [ -n "$bad" ] || bad="run_multi.sh reuse-check exited $rc: $(tail -1 "$P/reuse_check.out")"
    fi
    echo "FAILED: $bad" > "$P/reuse_check.txt"
    note "reuse_check=FAILED"
    why "REUSE CHECK FAILED (prefix reuse disagrees with scoring from scratch, or the check broke): $bad;" \
        "logs in $SHARDS/reuse_check/, results in $SHARDS/shard_I/reuse_check.json"
    return 1
}

st_longest() {
    shard_stage "done" 0 --limit 1 --longest-first --verify 0 || return 1
    cp "$P/throughput_now.json" "$P/throughput.json" 2>/dev/null
    check_py throughput "$P/status.txt" --cost-per-hour "$COST_PER_HOUR" | tee "$P/throughput.txt"
    note "measured: $(tail -1 "$P/throughput.txt")"
}

st_full() {
    shard_stage finished "$MAX_RESTARTS"
}

free_gb() { df -Pk "$1" 2>/dev/null | awk 'NR == 2 {print int($4 / 1e6)}'; }

st_merge() {
    local need free0
    if check_py merged-ok "$MERGED" --shards "$SHARDS" --n "$(n_shards)"; then echo "already merged"; return 0; fi
    # the merged arrays are as large as one shard's full-size (sparse) files; merge_shards.py's own plan decides how
    # much of that is new disk (README "Disk"), this only says what to expect
    need=$(check_py merged-size "$SHARDS/shard_0")
    free0=$(free_gb "$SHARDS")
    echo "merge: the merged files take ~$need GB (apparent size of shard_0's arrays); ${free0:-?} GB free in $SHARDS"
    if [ -n "$free0" ] && [ -n "$need" ] && [ "$free0" -lt "$need" ]; then
        warn "only $free0 GB free in $SHARDS before the merge, the merged files take ~$need GB (fine only if" \
             "merge_shards.py merges in place)"
    fi
    multi merge || { why "merge_shards.py refused or failed (see $P/merge.log and $MERGED.log; disk: $(free_gb "$SHARDS") GB free)"; return 1; }
    check_py merged-ok "$MERGED" --shards "$SHARDS" --n "$(n_shards)" \
        || { why "$MERGED is not complete and verified after the merge"; return 1; }
    note "merged=$(du -sh "$MERGED" | cut -f1)"
    note "disk_free_gb_before=${free0:-?} disk_free_gb_after=$(free_gb "$SHARDS")"
}

st_select() {
    rm -rf "$SELECTION.tmp"
    "$PY" "$CODE/select_probe.py" --render "$RENDER" --scores "$MERGED" --probes-meta "$PROBES/meta.json" \
        --split "$SPLIT" --out "$SELECTION.tmp" || { why "select_probe.py failed"; return 1; }
    "$PY" "$CODE/compare_monitor.py" export --render "$RENDER" --scores "$MERGED" --probes-meta "$PROBES/meta.json" \
        --split "$SPLIT" --report "$SELECTION.tmp/report.json" --out "$SELECTION.tmp/candidate_scores.npz" \
        || { why "compare_monitor.py export failed"; return 1; }
    rm -rf "$SELECTION"
    mv "$SELECTION.tmp" "$SELECTION"
    check_py headline "$SELECTION/report.json" | tee "$P/headline.txt"
}

st_manifest() {
    local f i n_files n_lines
    rm -rf "$RUNMETA.tmp"
    mkdir -p "$RUNMETA.tmp/scores" "$RUNMETA.tmp/pipeline"
    for f in plan.env plan.txt merged.log; do [ -f "$SHARDS/$f" ] && cp -p "$SHARDS/$f" "$RUNMETA.tmp/scores/"; done
    for f in "$SHARDS"/shard_*.log; do [ -f "$f" ] && cp -p "$f" "$RUNMETA.tmp/scores/"; done
    for f in "$SHARDS"/shard_*/meta.json "$SHARDS"/shard_*/verify.json "$SHARDS"/shard_*/reuse_check.json; do
        [ -f "$f" ] || continue
        i=$(basename "$(dirname "$f")")
        mkdir -p "$RUNMETA.tmp/scores/$i"
        cp -p "$f" "$RUNMETA.tmp/scores/$i/"
    done
    if [ -d "$SHARDS/reuse_check" ]; then  # the reuse checks' logs (their scratch outputs are not results)
        mkdir -p "$RUNMETA.tmp/scores/reuse_check"
        find "$SHARDS/reuse_check" -maxdepth 1 -type f -name '*.log' -exec cp -p {} "$RUNMETA.tmp/scores/reuse_check/" \;
    fi
    if [ -d "$SHARDS/gpu_check" ]; then  # reports and logs, not the activation dumps of a failed GPU
        mkdir -p "$RUNMETA.tmp/scores/gpu_check"
        find "$SHARDS/gpu_check" -maxdepth 1 -type f ! -name '*.npz' -exec cp -p {} "$RUNMETA.tmp/scores/gpu_check/" \;
    fi
    for f in "$P"/*.ok "$P"/*.log "$P"/timings.tsv "$P"/throughput*.json "$P"/throughput.txt "$P"/status.txt \
             "$P"/progress.log "$P"/gpu_check.out "$P"/reuse_check.out "$P"/reuse_check.txt "$P"/WARNINGS \
             "$P"/headline.txt "$P"/started; do
        [ -f "$f" ] && cp -p "$f" "$RUNMETA.tmp/pipeline/"
    done
    nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$RUNMETA.tmp/gpus.csv" 2>&1
    rm -rf "$RUNMETA"
    mv "$RUNMETA.tmp" "$RUNMETA"
    # shellcheck disable=SC2016  # $0 is expanded by the inner bash
    ( cd "$WS" && find scores/merged selection run-meta -type f -print0 | xargs -0 -n 1 -P "$(ncpu)" bash -c \
        'if command -v sha256sum >/dev/null; then sha256sum "$0"; else shasum -a 256 "$0"; fi' ) \
        | sort -k 2 > "$P/MANIFEST.sha256.tmp" || { why "sha256 of the outputs failed"; return 1; }
    n_files=$(cd "$WS" && find scores/merged selection run-meta -type f | wc -l | tr -d ' ')
    n_lines=$(wc -l < "$P/MANIFEST.sha256.tmp" | tr -d ' ')
    [ "$n_files" = "$n_lines" ] || { why "manifest has $n_lines lines for $n_files files"; return 1; }
    mv "$P/MANIFEST.sha256.tmp" "$P/MANIFEST.sha256"
    note "manifest=$n_lines files"
    echo "$P/MANIFEST.sha256: $n_lines files ($(du -shc "$WS/scores/merged" "$SELECTION" "$RUNMETA" | tail -1 | cut -f1))"
}

for s in $STAGES; do
    run_stage "$s" "st_$s"
done

total=$(( $(date +%s) - $(cat "$P/started.epoch" 2>/dev/null || date +%s) ))
{ echo "DONE at $(now) (started $(cat "$P/started")); reuse check $(head -1 "$P/reuse_check.txt" 2>/dev/null \
         | cut -d' ' -f1 || echo '?')$([ -f "$P/WARNINGS" ] && echo ", WITH WARNINGS")"
  echo "reuse check: $(cat "$P/reuse_check.txt" 2>/dev/null || echo 'no result recorded')"
  [ -f "$P/WARNINGS" ] && { echo "warnings:"; sed 's/^/  /' "$P/WARNINGS"; }
  cut -f1,4,5 "$P/timings.tsv" | sed 's/^/  /'
  cat "$P/headline.txt" 2>/dev/null; } > "$P/DONE.tmp"
mv "$P/DONE.tmp" "$P/DONE"
rm -f "$P/CURRENT"
say "DONE in ~$((total / 60)) min of pipeline wall time. On the laptop: pod/finish.sh HOST"
