#!/usr/bin/env bash
# Laptop side, step 2 (README "One-command run"): bring the results back, verify them, port them, and say when the
# pod can go.
#   pod/finish.sh POD [--wait] [--no-scores] [--no-steer] [--drive-scores] [--no-drive]
# POD as for pod/launch.sh (pod/remote.sh). Steps:
#   0. --wait: polls the pod every WAIT_POLL (60) s over the shared connection until DONE, then goes on at once; on
#      FAILED, or when the pipeline is no longer running without either, it raises a macOS notification (NOTIFY=0:
#      none), prints the status and exits 2 (FAILED) or 3 (stopped); an unreachable pod is retried (notified once
#      after WAIT_SSH_ALERT (3) failed polls);
#   1. the pod's $WS/pipeline/DONE must exist (else: status and exit 1);
#   2. small results first, in parallel: $WS/selection -> $LOCAL/selection-$TAG, $WS/run-meta (gpu checks, shard logs
#      and meta, plan, merge log, pipeline markers) and $WS/pipeline -> $LOCAL/pod-run-$TAG; verified against the
#      pod's sha256 manifest; the headline table (selected probes, evaluation AUROC, timings) is printed at once;
#   3. compare_monitor.py compare: the selected probes vs the DeepSeek monitor's operating points (passage TPR at the
#      monitor's FPR per evaluation set) -> $LOCAL/selection-$TAG/monitor_comparison.{md,json}, printed;
#   4. the merged scores $WS/scores/merged -> $LOCAL/scores-$TAG (~78 GB on render-v1: stats, close, argmax ~31 GB
#      first, then the per-token tok_cos.npy / tok_norm.npy ~47 GB): refused up front if the laptop disk lacks the
#      room; files >= 512 MB over PULL_STREAMS (4) parallel ssh streams (pod/pull.py, resumable), the rest with
#      rsync -S; verified against the manifest, a mismatch repaired with rsync --inplace and verified again
#      (--no-scores: skipped). Files already here at the pod's size are hashed first and only the missing or differing
#      ones travel, so a rerun does not pull them again;
#   4b. the steering run (steer/pod/run_steer.sh, which starts at the same pipeline DONE and takes ~60 min,
#      up to ~110 min if decode runs at the slow 113 ms/step):
#      --wait waits while $WS/steer-out/RUNNING names a live run_steer.sh; once $WS/steer-out/DONE exists,
#      $WS/steer-out (and $WS/steer-out.log) -> $LOCAL/steer-$TAG, verified against its manifest.sha256. A steering
#      run that is still running (without --wait), FAILED, stopped or was never started is a PROBLEM, so the pod is
#      never called safe without it (--no-steer: give the steering run up; the banner then says so);
#   5. copies selection-$TAG, pod-run-$TAG and steer-$TAG (and only with --drive-scores scores-$TAG, all 78 GB including the
#      per-token files) into $DRIVE/probe-eval/ and verifies them against the manifest; the Drive copy of the scores
#      only by size unless DRIVE_VERIFY_SCORES=1 (hashes them again); Drive's upload to the cloud happens afterwards
#      and is not checked (--no-drive: skipped);
#   6. prints "SAFE TO TERMINATE THE POD" only when every step that ran verified.
# Rerunning resumes (rsync and pull.py continue partial files). It refuses to write into $LOCAL/*-$TAG from a
# different run (another manifest; TAG=v2 or FORCE=1).
# Environment: DATA (~/data/monitorability), LOCAL ($DATA/probe-eval), TAG (v1), SPLIT_DIR ($LOCAL/split-v1),
#   MONITOR_DIR ($DATA/monitor-deepseek-v4.1-flash-1017), DRIVE (~/Library/CloudStorage/GoogleDrive-.../My Drive/
#   monitorability), PULL_STREAMS (16; 1 = rsync only; the pod's sshd allows ~10 handshakes at once, pull.py staggers
#   its stream starts), LOCAL_PY (probe_eval/.venv/bin/python), STEER_OUT_POD ($WS/steer-out).
set -euo pipefail
CODE=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=pod/remote.sh
. "$CODE/pod/remote.sh"
DATA=${DATA:-$HOME/data/monitorability}
LOCAL=${LOCAL:-$DATA/probe-eval}
TAG=${TAG:-v1}
SPLIT_DIR=${SPLIT_DIR:-$LOCAL/split-v1}
MONITOR_DIR=${MONITOR_DIR:-$DATA/monitor-deepseek-v4.1-flash-1017}
DRIVE=${DRIVE:-$HOME/Library/CloudStorage/GoogleDrive-artem@primeintellect.ai/My Drive/monitorability}
PULL_STREAMS=${PULL_STREAMS:-16}  # per-connection bound at ~160 ms RTT: 4 streams ~6 MiB/s, 16 ~12, 24 ~13
WAIT_POLL=${WAIT_POLL:-60}  # a DONE pod bills ~\$11/h while it waits for the next poll
BIG=$(( ${PULL_BIG_MB:-512} << 20 ))  # files at least this big go over PULL_STREAMS streams
LOCAL_PY=${LOCAL_PY:-$CODE/.venv/bin/python}

[ $# -ge 1 ] || { sed -n '2,10p' "$0"; exit 1; }
parse_target "$1"
POD_ARG=$1
shift
SCORES=1 DRIVE_SCORES=0 TO_DRIVE=1 WAIT=0 STEER=1 FOPTS=""
for a in "$@"; do
    [ "$a" = --wait ] || FOPTS="$FOPTS $a"  # for the resume hint
    case "$a" in
        --wait) WAIT=1 ;;
        --no-scores) SCORES=0 ;;
        --drive-scores) DRIVE_SCORES=1 ;;
        --no-drive) TO_DRIVE=0 ;;
        --no-steer) STEER=0 ;;
        *) die "unknown option $a (--wait, --no-scores, --no-steer, --drive-scores, --no-drive)" ;;
    esac
done
SEL=$LOCAL/selection-$TAG
RUN=$LOCAL/pod-run-$TAG
SCO=$LOCAL/scores-$TAG
STR=$LOCAL/steer-$TAG
STEER_OUT_POD=${STEER_OUT_POD:-$WS/steer-out}
DRV=$DRIVE/probe-eval
T0=$(date +%s)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/probe-finish.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
check() { "$LOCAL_PY" "$CODE/pod/pipeline_check.py" "$@"; }
[ -x "$LOCAL_PY" ] || die "missing $LOCAL_PY"
PROBLEMS=()
problem() { PROBLEMS+=("$*"); echo "PROBLEM: $*" >&2; }

# --- 0. wait ------------------------------------------------------------------------------------------------------
notify() {  # notify MESSAGE: terminal bell + macOS notification
    local msg=${1//\"/}
    msg=${msg//\\/}
    printf '\a'
    if [ "${NOTIFY:-1}" = 1 ] && command -v osascript >/dev/null; then
        osascript -e "display notification \"$msg\" with title \"probe pipeline\" sound name \"Basso\"" >/dev/null 2>&1 || true
    fi
}
pod_state() {  # one line: DONE | FAILED <why> | RUNNING <stage> <latest progress> | STOPPED
    rscript "$WS" "$SESSION" <<'EOF'
set -u
WS=$1 SESSION=$2
P=$WS/pipeline
is_pipeline() {
    local pid args
    pid=$(cat "$1" 2>/dev/null) && [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || return 1
    if [ -r "/proc/$pid/cmdline" ]; then args=$(tr '\0' ' ' < "/proc/$pid/cmdline")
    elif ps -o pid= -p $$ >/dev/null 2>&1; then args=$(ps -o args= -p "$pid" 2>/dev/null)
    else return 0; fi  # neither /proc nor a usable ps (a sandbox): a live pid has to do, as in pipeline.sh
    [[ "$args" == *pipeline.sh* ]]
}
if [ -f "$P/DONE" ]; then
    echo "DONE $(head -1 "$P/DONE")"
elif { command -v tmux >/dev/null && tmux has-session -t "$SESSION" 2>/dev/null; } || is_pipeline "$P/.lock/pid"; then
    echo "RUNNING $(cat "$P/CURRENT" 2>/dev/null || echo '?'); $(tail -1 "$P/progress.log" 2>/dev/null | cut -c1-160)"
elif [ -f "$P/FAILED" ]; then
    echo "FAILED $(head -1 "$P/FAILED")"
else
    echo "STOPPED"
fi
EOF
}
if [ "$WAIT" = 1 ]; then
    info "waiting for the pipeline on $TARGET (every ${WAIT_POLL}s; ctrl-c stops waiting, not the pipeline)"
    ssh_fail=0 stopped=0 last=""
    while :; do
        if state=$(pod_state 2>"$TMP/state.err") && [ -n "$state" ]; then
            ssh_fail=0
            case "$state" in
                DONE*) echo "$(date +%H:%M) $state"; notify "DONE: bringing the results back"; break ;;
                FAILED*)
                    echo "$(date +%H:%M) $state"
                    notify "FAILED: ${state#FAILED }"
                    "$CODE/pod/launch.sh" "$POD_ARG" status || true
                    echo "fix the cause, then: pod/launch.sh $(printf '%q' "$POD_ARG") start --finish$FOPTS (resumes)"
                    exit 2 ;;
                STOPPED*)
                    stopped=$((stopped + 1))
                    if [ "$stopped" -ge 2 ]; then
                        echo "$(date +%H:%M) the pipeline is not running, neither DONE nor FAILED (pod restarted? killed?)"
                        notify "the pipeline stopped without DONE or FAILED"
                        "$CODE/pod/launch.sh" "$POD_ARG" status || true
                        echo "rerun pod/launch.sh $(printf '%q' "$POD_ARG") start --finish$FOPTS (resumes)"
                        exit 3
                    fi ;;
                *) stopped=0; [ "$state" = "$last" ] || echo "$(date +%H:%M) $state"; last=$state ;;
            esac
        else
            ssh_fail=$((ssh_fail + 1))
            echo "$(date +%H:%M) cannot reach the pod ($ssh_fail): $(tail -1 "$TMP/state.err" 2>/dev/null)"
            [ "$ssh_fail" = "${WAIT_SSH_ALERT:-3}" ] && notify "cannot reach the pod ($ssh_fail polls); still trying"
        fi
        sleep "$WAIT_POLL"
    done
fi

# --- 1. DONE ------------------------------------------------------------------------------------------------------
info "pod $TARGET"
rsh true || die "ssh to $TARGET failed"
if ! rsh "cat $WS/pipeline/DONE" > "$TMP/DONE" 2>/dev/null; then
    echo "the pipeline is not DONE on the pod:"
    "$CODE/pod/launch.sh" "$POD_ARG" status || true
    exit 1
fi
head -1 "$TMP/DONE"
rsh "cat $WS/pipeline/MANIFEST.sha256" > "$TMP/MANIFEST.sha256" || die "no $WS/pipeline/MANIFEST.sha256 on the pod"
[ -s "$TMP/MANIFEST.sha256" ] || die "empty manifest on the pod"
if [ -f "$RUN/pipeline/MANIFEST.sha256" ]; then
    if ! cmp -s "$RUN/pipeline/MANIFEST.sha256" "$TMP/MANIFEST.sha256" && [ "${FORCE:-0}" != 1 ]; then
        die "$RUN holds another run (its manifest differs from the pod's): use TAG=v2 (or FORCE=1 to overwrite)"
    fi
else
    for d in "$SEL" "$SCO" "$RUN" "$STR"; do
        if [ -d "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ] && [ "${FORCE:-0}" != 1 ]; then
            die "$d exists from another run (no matching manifest): use TAG=v2 (or FORCE=1 to overwrite)"
        fi
    done
fi
# claim the local directories for this run before anything is pulled, so a rerun after an interrupted pull resumes
mkdir -p "$RUN/pipeline"
cp "$TMP/MANIFEST.sha256" "$RUN/pipeline/MANIFEST.sha256"

# --- 2. small results ---------------------------------------------------------------------------------------------
info "small results -> $SEL, $RUN"
mkdir -p "$SEL" "$RUN/run-meta" "$RUN/pipeline"
PIDS=() NAMES=()
pull() {  # pull NAME RSYNC-ARGS...
    local name=$1
    shift
    rsync_retry "$TMP/pull-$name.log" "$@" &
    PIDS+=($!)
    NAMES+=("$name")
}
wait_pulls() {
    local k bad=""
    [ "${#PIDS[@]}" -gt 0 ] || return 0
    for k in "${!PIDS[@]}"; do
        if ! wait "${PIDS[$k]}"; then bad="$bad ${NAMES[$k]}"; tail -5 "$TMP/pull-${NAMES[$k]}.log" | sed 's/^/    /'; fi
    done
    PIDS=() NAMES=()
    [ -z "$bad" ] || { echo "failed:$bad"; return 1; }
}
pull selection "$TARGET:$WS/selection/" "$SEL/"
pull run-meta "$TARGET:$WS/run-meta/" "$RUN/run-meta/"
pull pipeline --exclude .lock "$TARGET:$WS/pipeline/" "$RUN/pipeline/"
wait_pulls || die "pulling the small results failed (rerun to resume)"
cmp -s "$RUN/pipeline/MANIFEST.sha256" "$TMP/MANIFEST.sha256" || die "the manifest changed on the pod while pulling"
MAN=$RUN/pipeline/MANIFEST.sha256
if check verify-manifest "$MAN" --map "selection/=$SEL/" --map "run-meta/=$RUN/run-meta/" --only selection/ \
        --only run-meta/; then
    SMALL_OK=1
else
    SMALL_OK=0; problem "selection / run-meta files do not match the pod's manifest (rerun to repair)"
fi

echo
check headline "$SEL/report.json" --timings "$RUN/pipeline/timings.tsv" --throughput "$RUN/pipeline/throughput.json" \
    || problem "no headline (report.json unreadable?)"
[ -f "$RUN/pipeline/WARNINGS" ] && { echo; echo "pipeline warnings:"; sed 's/^/  /' "$RUN/pipeline/WARNINGS"; }

# --- 3. probe vs monitor ------------------------------------------------------------------------------------------
echo
info "probes vs the DeepSeek monitor ($MONITOR_DIR)"
CMP_OK=0
if "$LOCAL_PY" "$CODE/compare_monitor.py" compare --candidate-scores "$SEL/candidate_scores.npz" --split "$SPLIT_DIR" \
        --monitor "$MONITOR_DIR" --report "$SEL/report.json" --out "$SEL"; then
    CMP_OK=1
else
    echo "WARNING: the comparison failed; the inputs are on the laptop, rerun it with:" >&2
    echo "  $LOCAL_PY $CODE/compare_monitor.py compare --candidate-scores $SEL/candidate_scores.npz --split $SPLIT_DIR --monitor $MONITOR_DIR --report $SEL/report.json --out $SEL" >&2
fi

# --- 4. merged scores ---------------------------------------------------------------------------------------------
SCORES_OK=0
if [ "$SCORES" = 1 ]; then
    echo
    info "merged scores -> $SCO"
    mkdir -p "$SCO"
    rsh "cd $WS/scores/merged && for f in *; do [ -f \"\$f\" ] && echo \"\$(wc -c < \"\$f\" | tr -d ' ') \$f\"; done" \
        > "$TMP/sizes" || die "cannot list $WS/scores/merged"
    total=$(awk '{s += $1} END {printf "%.1f", s / 2^30}' "$TMP/sizes")
    echo "  $(wc -l < "$TMP/sizes" | tr -d ' ') files, $total GiB"
    # what is already here (an earlier finish): files at the pod's size with no unfinished pull.py state are hashed
    # against the manifest; only the missing or differing files are pulled
    : > "$TMP/need"
    have=()
    while read -r size name; do
        lf=$SCO/$name
        if [ -f "$lf" ] && [ ! -e "$lf.pull.json" ] && [ "$(wc -c < "$lf" | tr -d ' ')" = "$size" ]; then
            have+=("$name")
        else
            echo "$name" >> "$TMP/need"
        fi
    done < "$TMP/sizes"
    if [ "${#have[@]}" -gt 0 ]; then
        echo "  ${#have[@]} files already here at the pod's size: checking them against the manifest"
        if [ ! -s "$TMP/need" ]; then
            only=(--only scores/merged/)  # all of them: a pass is the complete verification
        else
            only=()
            for f in "${have[@]}"; do only+=(--only "scores/merged/$f"); done
        fi
        if check verify-manifest "$MAN" --map "scores/merged/=$SCO/" "${only[@]}" --bad-out "$TMP/bad"; then
            [ -s "$TMP/need" ] || SCORES_OK=1
        elif [ -f "$TMP/bad" ]; then
            sed 's|^scores/merged/||' "$TMP/bad" >> "$TMP/need"
        else
            printf '%s\n' "${have[@]}" >> "$TMP/need"
        fi
    fi
    small=()
    big=()
    big_tok=()  # the per-token files last: everything else (stats, close, argmax) is complete before them
    need_bytes=0
    while read -r size name; do
        grep -Fxq -- "$name" "$TMP/need" || continue
        need_bytes=$((need_bytes + size))
        if [ "$PULL_STREAMS" -gt 1 ] && [ "$size" -ge "$BIG" ]; then
            case "$name" in tok_*) big_tok+=("$size:$name") ;; *) big+=("$size:$name") ;; esac
        else
            small+=("$name")
        fi
    done < "$TMP/sizes"
    big+=(${big_tok[@]+"${big_tok[@]}"})
    t1=$(date +%s)
    [ "$SCORES_OK" = 1 ] && echo "  all already here and verified: nothing to pull"
    if [ "$SCORES_OK" = 0 ]; then  # room on the laptop for what still has to come (a partial file counts as nothing)
        free_k=$(df -Pk "$SCO" | awk 'NR == 2 {print $4}')
        need_k=$(( need_bytes / 1024 + (${FINISH_DISK_SLACK_GB:-5} << 20) ))
        echo "  to pull: $(awk -v b="$need_bytes" 'BEGIN {printf "%.1f", b / 2^30}') GiB; $((free_k >> 20)) GiB free in $SCO"
        if [ "${free_k:-0}" -lt "$need_k" ]; then
            problem "only $((free_k >> 20)) GiB free in $SCO, the scores need $((need_k >> 20)) GiB (with ${FINISH_DISK_SLACK_GB:-5} GiB slack): free space (or LOCAL=another disk), then rerun"
            SCORES_OK=skip
        fi
    fi
    if [ "$SCORES_OK" = 0 ] && [ "${#small[@]}" -gt 0 ]; then
        inc=()
        for f in "${small[@]}"; do inc+=(--include "$f"); done
        pull merged-small -S "${inc[@]}" --exclude '*' "$TARGET:$WS/scores/merged/" "$SCO/"
    fi
    pull_ok=1
    if [ "$SCORES_OK" = 0 ] && [ "${#big[@]}" -gt 0 ]; then
        for e in "${big[@]}"; do
            size=${e%%:*} name=${e#*:}
            echo "  $name: $((size >> 20)) MiB over $PULL_STREAMS streams"
            "$LOCAL_PY" "$CODE/pod/pull.py" --remote "$WS/scores/merged/$name" --local "$SCO/$name" --size "$size" \
                --streams "$PULL_STREAMS" -- "$SSH_BIN" "${SSH_ARGS_NOMUX[@]}" "$TARGET" || pull_ok=0
        done
    fi
    wait_pulls || pull_ok=0
    [ "$SCORES_OK" = 0 ] && echo "  pulled in $(( $(date +%s) - t1 ))s"
    if [ "$SCORES_OK" = 1 ]; then
        :
    elif [ "$SCORES_OK" = skip ]; then
        SCORES_OK=0
    elif [ "$pull_ok" = 1 ] && check verify-manifest "$MAN" --map "scores/merged/=$SCO/" --only scores/merged/; then
        SCORES_OK=1
        rm -f "$SCO"/*.pull.json
    else
        echo "  repairing with rsync --inplace (only differing blocks travel)"
        if rsync_retry "$TMP/pull-repair.log" --inplace "$TARGET:$WS/scores/merged/" "$SCO/" \
                && check verify-manifest "$MAN" --map "scores/merged/=$SCO/" --only scores/merged/; then
            SCORES_OK=1
            rm -f "$SCO"/*.pull.json
        else
            problem "the merged scores in $SCO do not match the pod's manifest (rerun to resume/repair)"
        fi
    fi
fi

# --- 4b. steering run (steer/pod/run_steer.sh -> $STEER_OUT_POD) ----------------------------------------------------
steer_state() {  # one line: DONE | RUNNING | FAILED <why> | STOPPED <why> | NONE
    rscript "$STEER_OUT_POD" <<'EOF'
set -u
d=$1
if [ -f "$d/DONE" ] && [ ! -e "$d/RUNNING" ]; then echo DONE
elif [ -f "$d/FAILED" ] && [ ! -e "$d/RUNNING" ]; then echo "FAILED $(head -1 "$d/FAILED" | cut -c1-300)"
elif [ -f "$d/RUNNING" ]; then
    pid=$(sed -n 's/^run_steer.sh pid \([0-9]*\).*/\1/p' "$d/RUNNING" | head -1)
    args=""
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && args=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || echo run_steer)
    if [[ "$args" == *run_steer* ]]; then echo RUNNING
    else echo "STOPPED (RUNNING names pid ${pid:-?}, which is not a live run_steer.sh: killed? pod restarted?)"; fi
elif [ -e "$d" ]; then echo "STOPPED (neither RUNNING, DONE nor FAILED in $d)"
else echo NONE; fi
EOF
}
STEER_OK=0
if [ "$STEER" = 1 ]; then
    echo
    info "steering run $STEER_OUT_POD -> $STR"
    ss=$(steer_state 2>/dev/null) || ss=UNREACHABLE
    [ -n "$ss" ] || ss=UNREACHABLE
    if [ "$WAIT" = 1 ]; then
        last="" fails=0
        while [ "$ss" = RUNNING ] || { [ "$ss" = UNREACHABLE ] && [ "$fails" -lt 30 ]; }; do
            if [ "$ss" = UNREACHABLE ]; then fails=$((fails + 1)); else fails=0; fi
            line="$ss: $(rsh "tail -1 $WS/steer-out.log" 2>/dev/null | cut -c1-160)"
            [ "$line" = "$last" ] || echo "$(date +%H:%M) steering $line"
            last=$line
            sleep "$WAIT_POLL"
            ss=$(steer_state 2>/dev/null) || ss=UNREACHABLE
            [ -n "$ss" ] || ss=UNREACHABLE
        done
        [ "$ss" = DONE ] && notify "steering DONE: pulling it"
    fi
    case "$ss" in
        DONE)
            mkdir -p "$STR"
            if rsync_retry "$TMP/pull-steer.log" --exclude .lock "$TARGET:$STEER_OUT_POD/" "$STR/" \
                    && rsync_retry "$TMP/pull-steer.log" "$TARGET:$WS/steer-out.log" "$STR/steer-out.log" \
                    && [ -s "$STR/manifest.sha256" ] && [ -f "$STR/DONE" ] && [ ! -e "$STR/RUNNING" ] \
                    && (cd "$STR" && sha256 -c --quiet manifest.sha256); then
                STEER_OK=1
                echo "  verified against $STEER_OUT_POD/manifest.sha256 ($(wc -l < "$STR/manifest.sha256" | tr -d ' ') files)"
                sed 's/^/  /' "$STR/DONE"
            else
                problem "the steering results in $STR are missing or do not match $STEER_OUT_POD/manifest.sha256 (rerun to repair)"
            fi ;;
        RUNNING) problem "the steering run is still running on the pod ($STEER_OUT_POD/RUNNING; log $WS/steer-out.log): rerun finish.sh (with --wait) after $STEER_OUT_POD/DONE" ;;
        NONE) problem "no $STEER_OUT_POD on the pod: the steering run never started (start steer/pod/run_steer.sh in tmux 'steer'; it resumes), or --no-steer to give it up" ;;
        *) notify "steering: $ss"
           problem "the steering run is not DONE ($ss): fix it and rerun steer/pod/run_steer.sh in tmux 'steer' (it resumes), wait for $STEER_OUT_POD/DONE, then rerun finish.sh" ;;
    esac
fi

# --- 5. Google Drive ----------------------------------------------------------------------------------------------
DRIVE_OK=0
if [ "$TO_DRIVE" = 1 ]; then
    echo
    info "copy to $DRV"
    if [ ! -d "$DRIVE" ]; then
        problem "no Google Drive folder $DRIVE (Drive for desktop running? DRIVE=..., or --no-drive)"
    else
        mkdir -p "$DRV"
        ok=1
        rsync -a "$SEL/" "$DRV/selection-$TAG/" || ok=0
        rsync -a "$RUN/" "$DRV/pod-run-$TAG/" || ok=0
        if [ "$STEER" = 1 ] && [ "$STEER_OK" = 1 ]; then
            { rsync -a "$STR/" "$DRV/steer-$TAG/" && (cd "$DRV/steer-$TAG" && sha256 -c --quiet manifest.sha256); } || ok=0
        fi
        if [ "$DRIVE_SCORES" = 1 ] && [ "$SCORES_OK" = 1 ]; then
            echo "  scores ($total GiB): Drive for desktop uploads them in the background"
            rsync -a "$SCO/" "$DRV/scores-$TAG/" || ok=0
        fi
        dmap=(--map "selection/=$DRV/selection-$TAG/" --map "run-meta/=$DRV/pod-run-$TAG/run-meta/" --only selection/
              --only run-meta/)
        scores_how=""
        if [ "$DRIVE_SCORES" = 1 ] && [ "$SCORES_OK" = 1 ]; then
            if [ "${DRIVE_VERIFY_SCORES:-0}" = 1 ]; then
                dmap+=(--map "scores/merged/=$DRV/scores-$TAG/" --only scores/merged/)
                scores_how="; scores-$TAG hashed too"
            else
                scores_how="; scores-$TAG checked by size only (DRIVE_VERIFY_SCORES=1 hashes them)"
            fi
        fi
        if [ "$ok" = 1 ] && check verify-manifest "$MAN" "${dmap[@]}"; then
            for f in monitor_comparison.md monitor_comparison.json; do
                if [ -f "$SEL/$f" ] && ! cmp -s "$SEL/$f" "$DRV/selection-$TAG/$f"; then ok=0; fi
            done
            if [ "$DRIVE_SCORES" = 1 ] && [ "$SCORES_OK" = 1 ]; then
                while read -r size name; do
                    [ "$(wc -c < "$DRV/scores-$TAG/$name" | tr -d ' ')" = "$size" ] || ok=0
                done < "$TMP/sizes"
            fi
        else
            ok=0
        fi
        if [ "$ok" = 1 ]; then
            DRIVE_OK=1
            echo "  copied; selection and run-meta verified against the manifest$scores_how"
            echo "  (the Drive app uploads them to the cloud afterwards; that upload is not checked here)"
        else problem "the copy to $DRV failed or does not verify"; fi
    fi
fi

# --- 6. verdict ---------------------------------------------------------------------------------------------------
echo
echo "local:  $SEL (report.md, monitor_comparison.md), $RUN (logs, gpu checks)$([ "$SCORES_OK" = 1 ] && echo ", $SCO")$([ "$STEER_OK" = 1 ] && echo ", $STR")"
[ "$DRIVE_OK" = 1 ] && echo "drive:  $DRV"
echo "finish took $(( $(date +%s) - T0 ))s"
if [ "${#PROBLEMS[@]}" -eq 0 ] && [ "$SMALL_OK" = 1 ] && { [ "$SCORES" = 0 ] || [ "$SCORES_OK" = 1 ]; } \
        && { [ "$TO_DRIVE" = 0 ] || [ "$DRIVE_OK" = 1 ]; } && { [ "$STEER" = 0 ] || [ "$STEER_OK" = 1 ]; }; then
    [ "$CMP_OK" = 1 ] || echo "(the monitor comparison failed; it needs only the laptop files, see above)"
    echo
    echo "================================================================"
    if [ "$SCORES" = 1 ]; then
        echo "  SAFE TO TERMINATE THE POD: results, logs and the merged scores"
        echo "  (stats, close, argmax, per-token files) are on the laptop and"
        echo "  verified against the pod's sha256 manifest."
    else
        echo "  SAFE TO TERMINATE THE POD, WITHOUT THE MERGED SCORES (--no-scores):"
        echo "  selection and logs are verified; terminating discards the ~78 GB scores"
        echo "  (stats, argmax and the per-token files: the GPU forward pass would have to run again)."
    fi
    if [ "$STEER" = 1 ]; then
        echo "  The steering results ($STR) are on the laptop and verified"
        echo "  against steer-out/manifest.sha256."
    else
        echo "  WITHOUT THE STEERING RESULTS (--no-steer): terminating discards"
        echo "  $STEER_OUT_POD (the steering generations would have to run again on GPUs)."
    fi
    echo "================================================================"
    exit 0
fi
echo
echo "NOT safe to terminate the pod yet:"
[ "${#PROBLEMS[@]}" -eq 0 ] || for p in "${PROBLEMS[@]}"; do echo "  - $p"; done
echo "rerun: pod/finish.sh $(printf '%q' "$POD_ARG") $*"
exit 1
