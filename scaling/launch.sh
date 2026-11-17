#!/usr/bin/env bash
# Laptop side, steps 2 and 3 (scaling/README.md): upload prepare.sh's stage and run scaling/pod/run.sh on the pod in
# tmux, follow it, and bring the results back checked against the pod's manifest (never the raw scores).
#   scaling/launch.sh POD start [--from STAGE]  # check the stage, preflight, upload, verify on the pod, start (resumes)
#   scaling/launch.sh POD status                # stage markers, failure, warnings, scoring tok/s and ETA
#   scaling/launch.sh POD logs [STAGE]          # follow the logs (LOGS_FOLLOW=0: print)
#   scaling/launch.sh POD attach                # the tmux session (detach with ctrl-b d)
#   scaling/launch.sh POD pull                  # once DONE: probes-scaling, compact, report, logs -> $O/scaling-$TAG
# POD: root@1.2.3.4, root@1.2.3.4:22022 or the provider's whole "ssh -p 22022 root@1.2.3.4" command, quoted; see
# probe_eval/pod/remote.sh for PORT, SSH_OPTS, SSH_MUX, SSH_BIN and WS. Other settings are set below.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SESSION=${SESSION:-scaling}
# shellcheck source-path=SCRIPTDIR source=../probe_eval/pod/remote.sh
. "$ROOT/probe_eval/pod/remote.sh"
DATA=${DATA:-$HOME/data/monitorability}
O=${O:-$DATA/probe-eval}
TAG=${TAG:-v1}
PREP=${PREP:-$O/scaling-prep-$TAG}
STAGE=$PREP/stage
RENDER_DIR=${RENDER_DIR:-$O/render-scaling-$TAG}
DEST=${DEST:-$O/scaling-$TAG}
IN=$WS/scaling-in             # the stage on the pod (venvs are made inside it)
OUTD=$WS/scaling-out          # probes-scaling, scores-scaling, compact, report, logs, MANIFEST.sha256
P=$WS/scaling-pipeline        # markers and logs
MIN_FREE_GB=${MIN_FREE_GB:-350}
MIN_GPU_MIB=${MIN_GPU_MIB:-79000}
FORWARD="CHUNK MIN_FREE_GB MIN_GPU_MIB DELETE_ACTS SETUP_TIMEOUT_MIN SEED N_BOOT SUBSETS_ARGS"
STAGES="setup extract subsets score compact analyze manifest"
EXCL=(--exclude .venv --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache --exclude .claude
      --exclude '*.pyc' --exclude .DS_Store)
if command -v sha256sum >/dev/null; then SHA=(sha256sum); else SHA=(shasum -a 256); fi

[ $# -ge 2 ] || { sed -n '2,11p' "$0"; exit 1; }
parse_target "$1"
POD_ARG=$1
ACTION=$2
shift 2
TMP=$(mktemp -d "${TMPDIR:-/tmp}/scaling-launch.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

# shellcheck disable=SC2016  # expanded on the pod
IS_RUNNER='is_runner() {  # is_runner PIDFILE: a live scaling/pod/run.sh (after a restart the pid can be reused)
    local pid args
    pid=$(cat "$1" 2>/dev/null) && [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || return 1
    if [ -r "/proc/$pid/cmdline" ]; then args=$(tr "\0" " " < "/proc/$pid/cmdline")
    elif ps -o pid= -p $$ >/dev/null 2>&1; then args=$(ps -o args= -p "$pid" 2>/dev/null)
    else return 0; fi
    [[ "$args" == *scaling/pod/run.sh* ]]
}'

status() {
    rscript "$P" "$OUTD" "$SESSION" "$STAGES" "$IS_RUNNER" <<'EOF'
set -u
P=$1 OUTD=$2 SESSION=$3 STAGES=$4
eval "$5"
echo "pod $(hostname), now $(date -u +%Y-%m-%dT%H:%M:%SZ)"
if command -v tmux >/dev/null && tmux has-session -t "$SESSION" 2>/dev/null; then echo "run.sh: RUNNING (tmux $SESSION)"
elif is_runner "$P/.lock/pid"; then echo "run.sh: RUNNING (pid $(cat "$P/.lock/pid"))"
else echo "run.sh: not running"; fi
[ -f "$P/started" ] && echo "started $(cat "$P/started")"
cur=$(cat "$P/CURRENT" 2>/dev/null || true)
for s in $STAGES; do
    if [ -f "$P/$s.ok" ]; then
        printf '  %-8s ok      %6ss  %s\n' "$s" "$(sed -n 's/^seconds=//p' "$P/$s.ok")" \
            "$(grep -v -E '^(stage|start|end|seconds|inputs)=' "$P/$s.ok" | tr '\n' ' ' | cut -c1-150)"
    elif [ -f "$P/$s.failed" ]; then printf '  %-8s FAILED  %s\n' "$s" "$(sed -n 's/^why=//p' "$P/$s.failed" | cut -c1-200)"
    elif [ "$s" = "$cur" ]; then printf '  %-8s running (since %s)\n' "$s" "$(grep '^=====' "$P/$s.log" | tail -1 | cut -d' ' -f2)"
    else printf '  %-8s pending\n' "$s"; fi
done
echo "disk: $(df -Pk "$(dirname "$OUTD")" 2>/dev/null | awk 'NR == 2 {print int($4 / 1e6)}') GB free"
[ -f "$P/score.log" ] && grep -q 'tok/s' "$P/score.log" && echo "scoring: $(grep 'tok/s' "$P/score.log" | tail -1)"
[ -f "$P/DONE" ] && { echo; echo "DONE: $(head -1 "$P/DONE")"; echo "  -> on the laptop: scaling/launch.sh POD pull"; }
[ -f "$P/FAILED" ] && { echo; sed 's/^/FAILED: /' "$P/FAILED"; }
[ -f "$P/WARNINGS" ] && { echo; echo "warnings:"; sed 's/^/  /' "$P/WARNINGS"; }
if [ -n "$cur" ] && [ -f "$P/$cur.log" ]; then echo; echo "last lines of $cur.log:"; tail -5 "$P/$cur.log" | sed 's/^/  /'; fi
EOF
}

case "$ACTION" in
status) status; exit $? ;;
logs)
    cmd="P=$P; s=$(printf '%q' "${1:-}"); [ -n \"\$s\" ] || s=\$(cat \$P/CURRENT 2>/dev/null);"
    if [ "${LOGS_FOLLOW:-1}" = 1 ]; then
        exec "$SSH_BIN" -t "${SSH_ARGS[@]}" "$TARGET" "$cmd tail -n 60 -F \$P/pipeline.log \${s:+\$P/\$s.log}"
    fi
    rsh "$cmd tail -n 60 \$P/pipeline.log \${s:+\$P/\$s.log}"; exit $?
    ;;
attach) exec "$SSH_BIN" -t "${SSH_ARGS[@]}" "$TARGET" "tmux attach -t $SESSION" ;;
start)
    FROM=""
    if [ "${1:-}" = --from ]; then
        FROM=${2:-}
        [[ " $STAGES " == *" $FROM "* ]] || die "--from needs one of: $STAGES"
        shift 2
    fi
    [ $# = 0 ] || die "unexpected arguments after start: $*"
    ;;
pull) [ $# = 0 ] || die "unexpected arguments after pull: $*" ;;
*) die "unknown action '$ACTION' (start, status, logs, attach, pull)" ;;
esac

# ================================================================================================================ pull
if [ "$ACTION" = pull ]; then
    info "pod $TARGET"
    rsh true || die "ssh to $TARGET failed"
    if ! rsh "cat $P/DONE" > "$TMP/DONE" 2>/dev/null; then
        echo "the pipeline is not DONE on the pod:"; status || true; exit 1
    fi
    head -1 "$TMP/DONE"
    rsh "cat $OUTD/MANIFEST.sha256" > "$TMP/MANIFEST.sha256" || die "no $OUTD/MANIFEST.sha256 on the pod"
    [ -s "$TMP/MANIFEST.sha256" ] || die "empty manifest on the pod"
    if [ -f "$DEST/MANIFEST.sha256" ]; then
        cmp -s "$DEST/MANIFEST.sha256" "$TMP/MANIFEST.sha256" || [ "${FORCE:-0}" = 1 ] \
            || die "$DEST holds another run (its manifest differs from the pod's): TAG=v2 (or FORCE=1 to overwrite)"
    elif [ -d "$DEST" ] && [ -n "$(ls -A "$DEST")" ] && [ "${FORCE:-0}" != 1 ]; then
        die "$DEST exists without a manifest: TAG=v2 (or FORCE=1 to overwrite)"
    fi
    mkdir -p "$DEST"
    cp "$TMP/MANIFEST.sha256" "$DEST/MANIFEST.sha256"  # claims $DEST for this run, so a rerun resumes
    awk '{print $2}' "$TMP/MANIFEST.sha256" > "$TMP/files"
    info "pull $(wc -l < "$TMP/files" | tr -d ' ') manifest files -> $DEST (the raw scores stay on the pod)"
    rsync_retry_z "$TMP/pull.log" --files-from="$TMP/files" "$TARGET:$OUTD/" "$DEST/" \
        || { tail -5 "$TMP/pull.log"; die "pull failed (rerun to resume)"; }
    rsync_retry "$TMP/pull.log" --exclude .lock "$TARGET:$P/" "$DEST/pipeline/" \
        || echo "warning: could not pull the pipeline directory (markers, logs; the manifest's logs/ has copies)"
    info "verify against the manifest"
    OK=1
    if ! (cd "$DEST" && "${SHA[@]}" -c --quiet MANIFEST.sha256); then
        echo "mismatch: pulling the manifest files again, compared by checksum"
        rsync_retry_z "$TMP/pull.log" -c --files-from="$TMP/files" "$TARGET:$OUTD/" "$DEST/" || true
        (cd "$DEST" && "${SHA[@]}" -c --quiet MANIFEST.sha256) || OK=0
    fi
    (cd "$DEST" && find . -type f ! -path './pipeline/*' ! -name MANIFEST.sha256 | sed 's|^\./||' | LC_ALL=C sort) \
        > "$TMP/local"
    LC_ALL=C sort "$TMP/files" | LC_ALL=C comm -23 "$TMP/local" - > "$TMP/extra"
    if [ -s "$TMP/extra" ]; then
        echo "warning: $(wc -l < "$TMP/extra" | tr -d ' ') files in $DEST are not in the manifest (an earlier pull?):"
        head -5 "$TMP/extra" | sed 's/^/  /'
    fi
    echo
    [ -f "$DEST/report/report.md" ] && head -40 "$DEST/report/report.md"
    echo
    if [ "$OK" = 1 ]; then
        echo "all $(wc -l < "$TMP/files" | tr -d ' ') files match the pod's manifest ($(du -sh "$DEST" | cut -f1) in $DEST)."
        echo "SAFE TO TERMINATE THE POD (its raw scores-scaling (~50 GB) and the activations go with it)"
    else
        die "files in $DEST do not match the pod's manifest even after a checksum pull (see above; rerun pull)"
    fi
    exit 0
fi

# =============================================================================================================== start
T0=$(date +%s)
info "local stage $STAGE"
[ -f "$STAGE/inputs.sha256" ] || die "no $STAGE/inputs.sha256: run scaling/prepare.sh first"
(cd "$STAGE" && "${SHA[@]}" -c --quiet inputs.sha256) || die "$STAGE does not match its manifest: rerun scaling/prepare.sh"
stale=""
for d in harvest probe_eval scaling; do
    [ -z "$(rsync -a -c -n -i --delete "${EXCL[@]}" "$ROOT/$d/" "$STAGE/$d/")" ] || stale="$stale $d/"
done
[ -z "$(rsync -a -n -i --delete "${EXCL[@]}" "$RENDER_DIR/" "$STAGE/render-scaling/")" ] || stale="$stale render"
cmp -s "$PREP/configs.json" "$STAGE/configs.json" || stale="$stale configs.json"
[ -z "$stale" ] || die "the stage is older than$stale: rerun scaling/prepare.sh"
echo "  $(wc -l < "$STAGE/inputs.sha256" | tr -d ' ') files ok, current with the repo"

info "ssh $TARGET"
rsh true || die "ssh to $TARGET failed (key in the agent? port? try: $SSH_BIN ${SSH_ARGS[*]} $TARGET)"
info "pod preflight"
set +e
rscript "$WS" "$P" "$OUTD" "$MIN_FREE_GB" "$MIN_GPU_MIB" "$SESSION" "${FORCE:-0}" "$FROM" "$IS_RUNNER" \
    > "$TMP/preflight.out" 2>&1 <<'EOF'
set -u
WS=$1 P=$2 OUTD=$3 MIN_FREE_GB=$4 MIN_GPU_MIB=$5 SESSION=$6 FORCE=$7 FROM=$8
eval "$9"
fail=0
err() { echo "ERROR: $*"; fail=1; }
gb() { if [ -e "$1" ]; then du -sk "$1" 2>/dev/null | awk '{print int($1 / 1e6)}'; else echo 0; fi; }
if command -v nvidia-smi >/dev/null; then
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
    mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
    echo "gpus: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c | sed 's/^ *//' | tr '\n' ';') driver $driver"
    [ "${driver%%.*}" -ge 580 ] 2>/dev/null || err "NVIDIA driver '$driver' < 580 (the locked torch wheels need CUDA 13.0)"
    [ "${mib%%.*}" -ge "$MIN_GPU_MIB" ] 2>/dev/null || err "GPU memory ${mib} MiB < $MIN_GPU_MIB (an 80 GB A100 is needed)"
else
    err "no nvidia-smi on the pod"
fi
if mkdir -p "$WS" 2>/dev/null && touch "$WS/.write_test" 2>/dev/null; then rm -f "$WS/.write_test"; else err "$WS is not writable"; fi
free=$(df -Pk "$WS" | awk 'NR == 2 {print int($4 / 1e6)}')
have=$(( $(gb "$WS/models/Qwen3.8-27B") + $(gb "$WS/acts") + $(gb "$OUTD/scores-scaling") ))
need=$(( MIN_FREE_GB > have ? MIN_FREE_GB - have : 0 ))
echo "disk: $free GB free in $WS (need >= $need: $MIN_FREE_GB minus $have GB of model/acts/scores already there)"
[ "$free" -ge "$need" ] || err "only $free GB free in $WS, need >= $need GB"
if [ -r /proc/meminfo ]; then echo "ram: $(awk '/MemTotal/ {print int($2 / 1e6)}' /proc/meminfo) GB, cpus: $(nproc)"; fi
missing=""
for t in rsync tmux curl; do command -v "$t" >/dev/null || missing="$missing $t"; done
if [ -n "$missing" ]; then
    echo "installing:$missing"
    SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo -n"
    # shellcheck disable=SC2086
    { $SUDO apt-get update -qq && DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq $missing; } \
        > /tmp/scaling-apt.log 2>&1 || echo "apt-get failed (see /tmp/scaling-apt.log)"
    for t in rsync curl; do command -v "$t" >/dev/null || err "$t is missing on the pod and could not be installed"; done
    command -v tmux >/dev/null || echo "note: no tmux; run.sh will run under nohup"
fi
if command -v tmux >/dev/null && tmux has-session -t "$SESSION" 2>/dev/null; then
    err "already running (tmux session '$SESSION'): use status, logs or attach"
elif is_runner "$P/.lock/pid"; then
    err "already running (pid $(cat "$P/.lock/pid")): use status or logs"
fi
if [ -f "$P/DONE" ] && [ -z "$FROM" ]; then
    [ "$FORCE" = 1 ] || err "already DONE on this pod: scaling/launch.sh POD pull (--from STAGE to redo a stage)"
elif [ -f "$P/FAILED" ]; then echo "state: an earlier run FAILED ($(head -1 "$P/FAILED")); resuming there"
elif ls "$P"/*.ok >/dev/null 2>&1; then echo "state: ok so far: $(for f in "$P"/*.ok; do basename "$f" .ok; done | tr '\n' ' ')"
else echo "state: fresh"; fi
exit $fail
EOF
rc=$?
set -e
sed 's/^/  /' "$TMP/preflight.out"
[ "$rc" = 0 ] || die "pod preflight failed"

info "upload $(du -sh "$STAGE" | cut -f1) -> $TARGET:$IN"
rsh "mkdir -p $IN $P"
rsync_retry_z "$TMP/upload.log" --delete "${EXCL[@]}" "$STAGE/" "$TARGET:$IN/" \
    || { tail -5 "$TMP/upload.log"; die "upload failed (rerun to resume)"; }
info "integrity check on the pod"
rsh "cd $IN && sha256sum -c --quiet inputs.sha256 && echo \"  all \$(wc -l < inputs.sha256) files match\"" \
    || die "the pod's copy does not match inputs.sha256 (rerun to resend; rsync repairs what differs)"

FWD=""
for v in $FORWARD; do
    if val=$(printenv "$v"); then FWD="$FWD $v=$(printf '%q' "$val")"; fi
done
[ -z "$FROM" ] || FWD="$FWD FROM_STAGE=$FROM"
info "start scaling/pod/run.sh${FWD:+ with$FWD}"
rscript "$WS" "$IN" "$P" "$SESSION" "$FWD" "$IS_RUNNER" <<'EOF' || die "could not start run.sh"
set -u
WS=$1 IN=$2 P=$3 SESSION=$4 FWD=$5
eval "$6"
mkdir -p "$P"
cmd="cd $(printf '%q' "$IN") && env WS=$(printf '%q' "$WS")$FWD bash scaling/pod/run.sh 2>&1 | tee -a $(printf '%q' "$P/console.log")"
if command -v tmux >/dev/null; then
    tmux new-session -d -s "$SESSION" "$cmd" || exit 1
    how="tmux session '$SESSION'"
else
    nohup setsid bash -c "$cmd" > /dev/null 2>&1 < /dev/null &
    how="nohup (no tmux)"
fi
for _ in 1 2 3 4 5 6 7 8 9 10; do
    sleep 1
    if is_runner "$P/.lock/pid"; then echo "  started in $how, pid $(cat "$P/.lock/pid")"; exit 0; fi
    if [ -f "$P/DONE" ]; then echo "  started in $how; it is already DONE"; exit 0; fi
done
echo "  run.sh did not stay up; last lines of $P/console.log:"
tail -20 "$P/console.log" 2>/dev/null | sed 's/^/    /'
exit 1
EOF

ME="scaling/launch.sh $(printf '%q' "$POD_ARG")"
cat <<EOM

Started in $(( $(date +%s) - T0 ))s; the pod runs unattended. Rough single-A100 times: setup + model download
0.3-0.5 h, extract ~0.5 h, subsets minutes, score ~$(awk 'NR == 2 {print $NF}' "$STAGE/plan.txt") h at \
$(grep -o 'h@[0-9.]*' "$STAGE/plan.txt" | head -1 | cut -c3-) effective TFLOP/s ($STAGE/plan.txt), compact + analyze ~0.5 h.
  $ME status    # stages, failure, warnings, scoring tok/s and ETA
  $ME logs      # follow (ctrl-c stops following, not the run)
  $ME pull      # once DONE: results into $DEST, checked against the pod's manifest
If it FAILED: fix the cause, then run start again (it resumes from the failed stage).
EOM
