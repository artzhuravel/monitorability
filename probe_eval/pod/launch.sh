#!/usr/bin/env bash
# Laptop side, step 1 (README "One-command run"): check, upload, and start pod/pipeline.sh on the pod.
#   pod/launch.sh POD                 # preflight -> parallel upload -> integrity check on the pod -> start in tmux
#   pod/launch.sh POD start --finish [FINISH-OPTIONS]
#                                     # the same, then pod/finish.sh POD --wait [FINISH-OPTIONS]: waits for DONE (a macOS
#                                     # notification on FAILED) and brings the results back at once
#   pod/launch.sh POD status [--live] # stage markers, failure, warnings, tok/s / ETA; --live: run_multi.sh status now
#   pod/launch.sh POD logs [STAGE]    # follow pipeline.log and the current (or given) stage log (LOGS_FOLLOW=0: print)
#   pod/launch.sh POD attach          # the tmux session (detach with ctrl-b d; never ctrl-c there)
# POD: root@1.2.3.4, root@1.2.3.4:22022, or the provider's whole "ssh -p 22022 root@1.2.3.4" command, quoted; see
# pod/remote.sh for PORT, SSH_OPTS, SSH_MUX, SSH_BIN, WS.
#
# start: 1. local inputs exist and match pod/inputs.sha256 (render, probes, gpu-ref-v2, split; PINS=other file),
#        2. ssh works; the pod has nvidia-smi with >= MIN_GPUS (1 here) GPUs, driver >= 580, >= MIN_DISK_GB (260) free in
#           $WS (less what an existing model takes), >= MIN_RAM_GB (64) RAM, rsync and tmux (installed with apt-get
#           if missing); refuses if the pipeline is already running there (tmux session "probe" or its lock), and if
#           it is DONE (FORCE=1 to start anyway: it just says DONE),
#        3. uploads in parallel: probe_eval code -> $WS/probe_eval, render -> $WS/render, probes -> $WS/probes,
#           gpu-ref-v2 -> $WS/gpu-ref, split -> $WS/split (rsync, resumable, 3 attempts each; the data compressed,
#           UPLOAD_COMPRESS=0 to not),
#        4. on the pod: sha256sum -c of every input against the pins and of every code file against its local hash,
#        5. starts pod/pipeline.sh in tmux session "probe" (nohup without tmux). A pod where an earlier run failed or
#           was interrupted resumes from the failed stage (fix the cause first; uploads are quick no-ops).
# Variables forwarded to the pipeline when set here: CHUNK CHECK_MODE CHECK_ARGS MIN_GPUS EXCLUDE_GPUS SMOKE_LIMIT
# MAX_RESTARTS STALL_MINUTES POLL_SECONDS STATUS_EVERY COST_PER_HOUR SETUP_TIMEOUT_MIN SETUP_RETRY_SLEEP
# CHECK_TIMEOUT_MIN REUSE_CHECK_K REUSE_CHECK_TIMEOUT_MIN TOK_LAYERS VERIFY_FACTOR.
# Local inputs: DATA (~/data/monitorability), RENDER_DIR, PROBES_DIR, GPUREF_DIR, SPLIT_DIR.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=pod/remote.sh
. "$CODE/pod/remote.sh"
DATA=${DATA:-$HOME/data/monitorability}
RENDER_DIR=${RENDER_DIR:-$DATA/probe-eval/render-v1}
PROBES_DIR=${PROBES_DIR:-$DATA/pod-a100-2026-10-24/probes}
GPUREF_DIR=${GPUREF_DIR:-$DATA/probe-eval/gpu-ref-v2}
SPLIT_DIR=${SPLIT_DIR:-$DATA/probe-eval/split-v1}
PINS=${PINS:-$CODE/pod/inputs.sha256}
LOCAL_PY=${LOCAL_PY:-$CODE/.venv/bin/python}
# preflight: at least this many GPUs visible (the pipeline's own MIN_GPUS, default all but one, applies after gpu_check)
PRE_MIN_GPUS=1
if [[ "${MIN_GPUS:-}" =~ ^[0-9]+$ ]]; then PRE_MIN_GPUS=$MIN_GPUS; fi
# Peak disk on render-v1 with 4 sparse-file shards (README "Disk"): model 56-60 + venv/uv cache ~10 + inputs ~2 +
# shards ~82 (stats 16.6 + close 6.0 + argmax 8.3 + tok_cos 46.5 + tok_norm 0.7 = 78 GB of full-size sparse files,
# each shard writing its own quarter, plus block slack) + merged 78 (merge_shards.py writing the merged copy while the
# shards are still there: the worst case) + reuse-check scratch and failed GPUs' activation dumps ~5 + ~10% slack.
# A filesystem without sparse files needs ~470 GB (setup.sh measures it and refuses before the download).
MIN_DISK_GB=${MIN_DISK_GB:-260}
MIN_RAM_GB=${MIN_RAM_GB:-64}
FORWARD="CHUNK CHECK_MODE CHECK_ARGS MIN_GPUS EXCLUDE_GPUS SMOKE_LIMIT MAX_RESTARTS STALL_MINUTES POLL_SECONDS STATUS_EVERY
         COST_PER_HOUR SETUP_TIMEOUT_MIN SETUP_RETRY_SLEEP CHECK_TIMEOUT_MIN REUSE_CHECK_K REUSE_CHECK_TIMEOUT_MIN TOK_LAYERS
         VERIFY_FACTOR"
STAGES="setup gpu_check smoke longest full merge select manifest"

[ $# -ge 1 ] || { sed -n '2,11p' "$0"; exit 1; }
parse_target "$1"
POD_ARG=$1
ACTION=${2:-start}
if [ $# -ge 2 ]; then shift 2; else shift; fi
THEN_FINISH=0
if [ "$ACTION" = start ] && [ "${1:-}" = --finish ]; then THEN_FINISH=1; shift; fi

remote_status() {  # remote_status LIVE
    rscript "$WS" "$SESSION" "$1" "$STAGES" <<'EOF'
set -u
WS=$1 SESSION=$2 LIVE=$3 STAGES=$4
P=$WS/pipeline
age() { local t; t=$(cat "$1" 2>/dev/null) || { echo "never"; return; }; echo "$t"; }
is_pipeline() {  # is_pipeline PIDFILE: a live pod/pipeline.sh (after a pod restart the pid can be another process)
    local pid args
    pid=$(cat "$1" 2>/dev/null) && [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || return 1
    if [ -r "/proc/$pid/cmdline" ]; then args=$(tr '\0' ' ' < "/proc/$pid/cmdline")
    elif ps -o pid= -p $$ >/dev/null 2>&1; then args=$(ps -o args= -p "$pid" 2>/dev/null)
    else return 0; fi  # neither /proc nor a usable ps (a sandbox): a live pid has to do, as in pipeline.sh
    [[ "$args" == *pipeline.sh* ]]
}
echo "pod $(hostname), now $(date -u +%Y-%m-%dT%H:%M:%SZ)"
if command -v tmux >/dev/null && tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "pipeline: RUNNING (tmux session $SESSION), heartbeat $(age "$P/heartbeat")"
elif is_pipeline "$P/.lock/pid"; then
    echo "pipeline: RUNNING (pid $(cat "$P/.lock/pid"), no tmux), heartbeat $(age "$P/heartbeat")"
else
    echo "pipeline: not running"
fi
[ -f "$P/started" ] && echo "started $(cat "$P/started")"
cur=$(cat "$P/CURRENT" 2>/dev/null || true)
for s in $STAGES; do
    if [ -f "$P/$s.ok" ]; then
        printf '  %-10s ok      %6ss  %s\n' "$s" "$(sed -n 's/^seconds=//p' "$P/$s.ok")" "$(grep -v -E '^(stage|start|end|seconds)=' "$P/$s.ok" | tr '\n' ' ' | cut -c1-150)"
    elif [ -f "$P/$s.failed" ]; then
        printf '  %-10s FAILED  %s\n' "$s" "$(sed -n 's/^why=//p' "$P/$s.failed" | cut -c1-200)"
    elif [ "$s" = "$cur" ]; then
        printf '  %-10s running (since %s)\n' "$s" "$(grep '^=====' "$P/$s.log" 2>/dev/null | tail -1 | cut -d' ' -f2)"
    else
        printf '  %-10s pending\n' "$s"
    fi
done
[ -f "$P/reuse_check.txt" ] && echo "prefix-reuse check (smoke stage): $(head -1 "$P/reuse_check.txt")"
[ -f "$P/DONE" ] && { echo; echo "DONE: $(head -1 "$P/DONE")"; echo "  -> on the laptop: pod/finish.sh POD"; }
[ -f "$P/FAILED" ] && { echo; sed 's/^/FAILED: /' "$P/FAILED"; }
[ -f "$P/WARNINGS" ] && { echo; echo "warnings:"; sed 's/^/  /' "$P/WARNINGS"; }
[ -f "$P/throughput.txt" ] && { echo; echo "measured after the longest-first step:"; sed 's/^/  /' "$P/throughput.txt"; }
[ -f "$P/progress.log" ] && { echo; echo "latest progress: $(tail -1 "$P/progress.log")"; }
if [ -f "$P/status.txt" ]; then
    echo; echo "run_multi.sh status (snapshot of $(date -u -r "$P/status.txt" +%H:%M:%SZ 2>/dev/null || echo '?')):"
    sed 's/^/  /' "$P/status.txt"
fi
if [ -n "$cur" ] && [ -f "$P/$cur.log" ]; then echo; echo "last lines of $cur.log:"; tail -5 "$P/$cur.log" | sed 's/^/  /'; fi
if [ "$LIVE" = 1 ] && [ -f "$WS/probe_eval/pod/run_multi.sh" ]; then
    echo; echo "run_multi.sh status (live):"
    cd "$WS/probe_eval" && RENDER=$WS/render SHARDS=$WS/scores GPU_REF=$WS/gpu-ref PROBES=$WS/probes \
        MODEL_DIR=$WS/models/Qwen3.8-27B bash pod/run_multi.sh status
fi
EOF
}

case "$ACTION" in
status)
    remote_status "$([ "${1:-}" = --live ] && echo 1 || echo 0)"
    exit $?
    ;;
logs)
    follow=${LOGS_FOLLOW:-1}
    cmd="P=$WS/pipeline; s=$(printf '%q' "${1:-}"); [ -n \"\$s\" ] || s=\$(cat \$P/CURRENT 2>/dev/null);"
    F=""
    if [ "$follow" = 1 ]; then F=-F; fi
    cmd="$cmd tail -n 60 $F \$P/pipeline.log \${s:+\$P/\$s.log}"
    if [ "$follow" = 1 ]; then "$SSH_BIN" -t "${SSH_ARGS[@]}" "$TARGET" "$cmd"; else rsh "$cmd"; fi
    exit $?
    ;;
attach)
    exec "$SSH_BIN" -t "${SSH_ARGS[@]}" "$TARGET" "tmux attach -t $SESSION"
    ;;
start) [ $# = 0 ] || [ "$THEN_FINISH" = 1 ] || die "unexpected arguments after start: $* (start --finish [FINISH-OPTIONS])" ;;
*) die "unknown action '$ACTION' (start, status, logs, attach)" ;;
esac

T0=$(date +%s)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/probe-launch.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

# --- 1. local inputs ----------------------------------------------------------------------------------------------
info "local inputs"
for d in "$RENDER_DIR" "$PROBES_DIR" "$GPUREF_DIR" "$SPLIT_DIR"; do [ -d "$d" ] || die "missing $d"; done
[ -f "$PINS" ] || die "missing $PINS"
[ -x "$LOCAL_PY" ] || die "missing $LOCAL_PY (the laptop venv: uv sync in $CODE)"
"$LOCAL_PY" "$CODE/pod/pipeline_check.py" verify-manifest "$PINS" --map "render/=$RENDER_DIR/" \
    --map "probes/=$PROBES_DIR/" --map "gpu-ref/=$GPUREF_DIR/" --map "split/=$SPLIT_DIR/" \
    || die "local inputs do not match $PINS (a regenerated render/probes/gpu-ref/split? update the pins on purpose)"

# --- 2. ssh and the pod -------------------------------------------------------------------------------------------
info "ssh $TARGET"
rsh true || die "ssh to $TARGET failed (key in the agent? port? try: $SSH_BIN ${SSH_ARGS[*]} $TARGET)"
info "pod preflight"
set +e
rscript "$WS" "$PRE_MIN_GPUS" "$MIN_DISK_GB" "$MIN_RAM_GB" "$SESSION" "${FORCE:-0}" > "$TMP/preflight.out" 2>&1 <<'EOF'
set -u
WS=$1 MIN_GPUS=$2 MIN_DISK_GB=$3 MIN_RAM_GB=$4 SESSION=$5 FORCE=$6
fail=0
err() { echo "ERROR: $*"; fail=1; }
is_pipeline() {  # is_pipeline PIDFILE: a live pod/pipeline.sh (after a pod restart the pid can be another process)
    local pid args
    pid=$(cat "$1" 2>/dev/null) && [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || return 1
    if [ -r "/proc/$pid/cmdline" ]; then args=$(tr '\0' ' ' < "/proc/$pid/cmdline")
    elif ps -o pid= -p $$ >/dev/null 2>&1; then args=$(ps -o args= -p "$pid" 2>/dev/null)
    else return 0; fi  # neither /proc nor a usable ps (a sandbox): a live pid has to do, as in pipeline.sh
    [[ "$args" == *pipeline.sh* ]]
}
if command -v nvidia-smi >/dev/null; then
    n=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
    names=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | sort | uniq -c | sed 's/^ *//' | tr '\n' ';')
    echo "gpus: $n ($names) driver $driver"
    [ "${n:-0}" -ge "$MIN_GPUS" ] || err "$n GPUs visible, need >= $MIN_GPUS"
    [ "${driver%%.*}" -ge 580 ] 2>/dev/null || err "NVIDIA driver '$driver' < 580 (the locked torch wheels need CUDA 13.0): pick another image/host"
else
    err "no nvidia-smi on the pod (not a GPU pod, or drivers missing)"
fi
if mkdir -p "$WS" 2>/dev/null && touch "$WS/.write_test" 2>/dev/null; then rm -f "$WS/.write_test"; else err "$WS is not writable"; fi
free_gb=$(df -Pk "$WS" 2>/dev/null | awk 'NR == 2 {print int($4 / 1e6)}')
need=$MIN_DISK_GB
[ -f "$WS/models/Qwen3.8-27B/config.json" ] && need=$((MIN_DISK_GB - 56))
echo "disk: ${free_gb:-?} GB free in $WS (need >= $need)"
[ "${free_gb:-0}" -ge "$need" ] || err "only ${free_gb:-?} GB free in $WS, need >= $need GB (model 56 + env/caches ~10 + shards ~82 + merged 78 (argmax 8 and per-token tok_cos 47 included) + slack; README 'Disk': a 300 GB volume)"
if [ -r /proc/meminfo ]; then ram=$(awk '/MemTotal/ {print int($2 / 1e6)}' /proc/meminfo); else ram=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1000000000 )); fi
echo "ram: $ram GB, cpus: $(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)"
[ "$ram" -ge "$MIN_RAM_GB" ] || err "only $ram GB RAM, need >= $MIN_RAM_GB"
missing=""
for t in rsync tmux curl; do command -v "$t" >/dev/null || missing="$missing $t"; done
if [ -n "$missing" ]; then
    echo "installing:$missing"
    if command -v apt-get >/dev/null; then
        SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo -n"
        # shellcheck disable=SC2086
        { $SUDO apt-get update -qq && DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq $missing; } > /tmp/probe-apt.log 2>&1 \
            || echo "apt-get failed (see /tmp/probe-apt.log)"
    fi
    for t in rsync curl; do command -v "$t" >/dev/null || err "$t is missing on the pod and could not be installed"; done
    command -v tmux >/dev/null || echo "note: no tmux; the pipeline will run under nohup (status/logs still work)"
fi
P=$WS/pipeline
if command -v tmux >/dev/null && tmux has-session -t "$SESSION" 2>/dev/null; then
    err "the pipeline is already running (tmux session '$SESSION'): use 'status', 'logs' or 'attach'"
elif is_pipeline "$P/.lock/pid"; then
    err "the pipeline is already running (pid $(cat "$P/.lock/pid")): use 'status' or 'logs'"
fi
if [ -f "$P/DONE" ]; then
    [ "$FORCE" = 1 ] || err "the pipeline is already DONE on this pod: run pod/finish.sh POD (FORCE=1 to launch anyway)"
elif [ -f "$P/FAILED" ]; then
    echo "state: an earlier run FAILED ($(head -1 "$P/FAILED")); starting again resumes from that stage"
elif ls "$P"/*.ok >/dev/null 2>&1; then
    echo "state: earlier stages ok: $(for f in "$P"/*.ok; do basename "$f" .ok; done | tr '\n' ' '); resuming"
else
    echo "state: fresh"
fi
exit $fail
EOF
rc=$?
set -e
sed 's/^/  /' "$TMP/preflight.out"
[ "$rc" = 0 ] || die "pod preflight failed"

# --- 3. upload ----------------------------------------------------------------------------------------------------
info "upload (parallel; logs in $TMP while running)"
EXCL=(--exclude .venv --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache --exclude .claude
      --exclude '*.pyc')
( cd "$CODE" && find . \( -name .venv -o -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache -o -name .claude \) \
      -prune -o -type f ! -name '*.pyc' -print | sed 's|^\./||' | LC_ALL=C sort | tr '\n' '\0' \
      | xargs -0 "$(command -v sha256sum >/dev/null && echo sha256sum || echo shasum)" ) > "$TMP/code.sha256"
rsh "mkdir -p $WS/probe_eval $WS/render $WS/probes $WS/gpu-ref $WS/split $WS/pipeline"
PIDS=() NAMES=()
up() {  # up NAME RSYNC-ARGS...: compressed (rsync_retry_z), in the background
    local name=$1
    shift
    rsync_retry_z "$TMP/up-$name.log" "$@" &
    PIDS+=($!)
    NAMES+=("$name")
}
up code "${EXCL[@]}" "$CODE/" "$TARGET:$WS/probe_eval/"
up render "$RENDER_DIR/" "$TARGET:$WS/render/"
up probes "$PROBES_DIR/" "$TARGET:$WS/probes/"
up gpu-ref "$GPUREF_DIR/" "$TARGET:$WS/gpu-ref/"
up split "$SPLIT_DIR/" "$TARGET:$WS/split/"
failed=""
for k in "${!PIDS[@]}"; do
    if wait "${PIDS[$k]}"; then echo "  ${NAMES[$k]}: ok"; else failed="$failed ${NAMES[$k]}"; tail -5 "$TMP/up-${NAMES[$k]}.log" | sed 's/^/    /'; fi
done
[ -z "$failed" ] || die "upload failed:$failed"
cp "$PINS" "$TMP/inputs.sha256"
rsync_retry "$TMP/up-manifests.log" "$TMP/inputs.sha256" "$TARGET:$WS/inputs.sha256" || die "upload of the pins failed"
rsync_retry "$TMP/up-manifests.log" "$TMP/code.sha256" "$TARGET:$WS/probe_eval/.code.sha256" || die "upload of the code hashes failed"

# --- 4. integrity on the pod --------------------------------------------------------------------------------------
info "integrity check on the pod"
rscript "$WS" <<'EOF' || die "integrity check on the pod failed (rerun to resend; rsync repairs what differs)"
set -u
WS=$1
fail=0
check() {  # check DIR FILE
    local out n
    n=$(wc -l < "$1/$2" | tr -d ' ')
    if out=$(cd "$1" && sha256sum -c "$2" 2>&1); then
        echo "  $1/$2: all $n files match"
    else
        echo "$out" | grep -v ': OK$' | head -20 | sed 's/^/  MISMATCH /'
        fail=1
    fi
}
check "$WS" inputs.sha256
check "$WS/probe_eval" .code.sha256
exit $fail
EOF

# --- 5. start -----------------------------------------------------------------------------------------------------
FWD=""
for v in $FORWARD; do
    if val=$(printenv "$v"); then FWD="$FWD $v=$(printf '%q' "$val")"; fi
done
info "start pod/pipeline.sh${FWD:+ with$FWD}"
rscript "$WS" "$SESSION" "$FWD" <<'EOF' || die "could not start the pipeline"
set -u
WS=$1 SESSION=$2 FWD=$3
P=$WS/pipeline
mkdir -p "$P"
is_pipeline() {  # is_pipeline PIDFILE: a live pod/pipeline.sh (after a pod restart the pid can be another process)
    local pid args
    pid=$(cat "$1" 2>/dev/null) && [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || return 1
    if [ -r "/proc/$pid/cmdline" ]; then args=$(tr '\0' ' ' < "/proc/$pid/cmdline")
    elif ps -o pid= -p $$ >/dev/null 2>&1; then args=$(ps -o args= -p "$pid" 2>/dev/null)
    else return 0; fi  # neither /proc nor a usable ps (a sandbox): a live pid has to do, as in pipeline.sh
    [[ "$args" == *pipeline.sh* ]]
}
cmd="cd $(printf '%q' "$WS/probe_eval") && env WS=$(printf '%q' "$WS")$FWD bash pod/pipeline.sh"
if command -v tmux >/dev/null; then
    tmux new-session -d -s "$SESSION" "$cmd" || exit 1
    how="tmux session '$SESSION'"
else
    nohup setsid bash -c "$cmd" >> "$P/nohup.out" 2>&1 < /dev/null &
    how="nohup (no tmux; output in $P/nohup.out)"
fi
for _ in 1 2 3 4 5 6 7 8 9 10; do
    sleep 1
    if is_pipeline "$P/.lock/pid"; then
        echo "  started in $how, pid $(cat "$P/.lock/pid")"; exit 0
    fi
    if [ -f "$P/DONE" ]; then echo "  started in $how; it is already DONE"; exit 0; fi
done
echo "  the pipeline did not stay up; last lines of $P/pipeline.log:"
tail -20 "$P/pipeline.log" 2>/dev/null | sed 's/^/    /'
[ -f "$P/FAILED" ] && { echo "  $P/FAILED:"; sed 's/^/    /' "$P/FAILED"; }
exit 1
EOF

ME="$0 $(printf '%q' "$POD_ARG")"
if [ "$THEN_FINISH" = 1 ]; then
    info "started in $(( $(date +%s) - T0 ))s; now waiting for DONE (pod/finish.sh --wait)"
    exec "$CODE/pod/finish.sh" "$POD_ARG" --wait "$@"
fi
cat <<EOM

Started in $(( $(date +%s) - T0 ))s. The pod now runs everything unattended (rough times on 4x RTX PRO 6000:
setup + model download 15-30 min, gpu_check 10-25 min, smoke + prefix-reuse check 15-40 min, longest 10-20 min,
full scoring ~3.25-3.5 h, merge 15-30 min, select + manifest 15-20 min; ~5-5.5 h and ~\$55-65 in all at ~\$11/h,
plus the pull of the 78 GB merged scores: 30-90 min).
Follow it:
  $ME status            # stages, failure, warnings, tok/s and ETA (--live: run_multi.sh status now)
  $ME logs              # follow the logs (ctrl-c stops following, not the pipeline)
  $ME attach            # the tmux session (detach: ctrl-b d)
Bring the results back the moment it is DONE (leave this running; a macOS notification if it FAILS):
  pod/finish.sh $(printf '%q' "$POD_ARG") --wait
If it FAILED: fix the cause, then run this launch command again (it resumes from the failed stage).
EOM
