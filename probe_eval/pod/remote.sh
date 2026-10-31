# shellcheck shell=bash
# Shared by pod/launch.sh and pod/finish.sh (sourced; bash 3.2 compatible, as on macOS).
#
# The pod target, as the first argument, in any of these forms:
#   root@1.2.3.4          root@1.2.3.4:22022          "ssh -p 22022 -i ~/.ssh/key root@1.2.3.4"  (pasted as is)
# Environment:
#   PORT       ssh port (same as -p)
#   SSH_OPTS   extra ssh options (split on spaces), e.g. "-i ~/.ssh/pod_key -J jumphost"
#   SSH_BIN    ssh program (default ssh; the tests use a fake one)
#   SSH_MUX    1 (default): one shared connection (ControlMaster) for every command and rsync, so the 1Password agent
#              is asked once; 0: a new connection each time
#   WS         the pod's work directory (default /workspace)
# Options given on the command line or in SSH_OPTS come first, so they win over the defaults below (ssh keeps the
# first value it sees for each option).

die() { echo "error: $*" >&2; exit 1; }
info() { echo "== $*"; }

WS=${WS:-/workspace}
SSH_BIN=${SSH_BIN:-ssh}
SESSION=${SESSION:-probe}

# parse_target "TARGET": sets TARGET (user@host) and SSH_ARGS (options, mux included), SSH_ARGS_NOMUX (no mux).
# shellcheck disable=SC2034  # SSH_ARGS_NOMUX is used by finish.sh
parse_target() {
    local words=() w i=0 user_opts=()
    [ -n "${1:-}" ] || die "no pod given (user@host, user@host:port or the provider's 'ssh ...' command)"
    read -r -a words <<< "$1 ${SSH_OPTS:-}"  # SSH_OPTS: more options, parsed the same way
    TARGET=""
    if [ "${words[0]}" = ssh ]; then i=1; fi
    while [ "$i" -lt "${#words[@]}" ]; do
        w=${words[$i]}
        case "$w" in
            -[bcDEeFIiJLlmOoPpQRSWwB])
                [ $((i + 1)) -lt "${#words[@]}" ] || die "ssh option $w needs a value"
                user_opts+=("$w" "${words[$((i + 1))]/#\~/$HOME}")
                i=$((i + 2)); continue ;;
            -*) user_opts+=("$w") ;;
            *) [ -z "$TARGET" ] || die "two hosts in '$1': $TARGET and $w"; TARGET=$w ;;
        esac
        i=$((i + 1))
    done
    [ -n "$TARGET" ] || die "no user@host in '$1'"
    if [[ "$TARGET" =~ ^(.+):([0-9]+)$ ]]; then
        TARGET=${BASH_REMATCH[1]}
        user_opts+=(-p "${BASH_REMATCH[2]}")
    fi
    if [ -n "${PORT:-}" ]; then user_opts+=(-p "$PORT"); fi
    local defaults=(-o ServerAliveInterval=30 -o ServerAliveCountMax=10 -o ConnectTimeout=20
                    -o StrictHostKeyChecking=accept-new)
    if [ "${#user_opts[@]}" -gt 0 ]; then
        SSH_ARGS_NOMUX=("${user_opts[@]}" -o ControlMaster=no -o ControlPath=none "${defaults[@]}")
        SSH_ARGS=("${user_opts[@]}")
    else
        SSH_ARGS_NOMUX=(-o ControlMaster=no -o ControlPath=none "${defaults[@]}")
        SSH_ARGS=()
    fi
    if [ "${SSH_MUX:-1}" = 1 ]; then
        SSH_ARGS+=(-o ControlMaster=auto -o "ControlPath=/tmp/probe-ssh-%C" -o ControlPersist=20m)
    fi
    SSH_ARGS+=("${defaults[@]}")
}

# rsh CMD...: run a command on the pod (arguments are joined by the remote shell, as with ssh)
rsh() { "$SSH_BIN" "${SSH_ARGS[@]}" "$TARGET" "$@"; }

# rscript ARGS... < script: run a bash script from stdin on the pod with ARGS quoted
rscript() {
    local q="" a
    for a in "$@"; do q="$q $(printf '%q' "$a")"; done
    "$SSH_BIN" "${SSH_ARGS[@]}" "$TARGET" "bash -s --$q"
}

# rsync_e: the ssh command line for rsync -e
rsync_e() {
    local s a
    s=$(printf '%q' "$SSH_BIN")
    for a in "${SSH_ARGS[@]}"; do s="$s $(printf '%q' "$a")"; done
    echo "$s"
}

# rsync_retry LOG RSYNC-ARGS...: rsync with resumable retries (3 attempts, RSYNC_RETRY_SLEEP (5) x n s apart)
rsync_retry() {
    local log=$1 n
    shift
    for n in 1 2 3; do
        if rsync -a --partial --timeout=300 -e "$(rsync_e)" "$@" >> "$log" 2>&1; then return 0; fi
        echo "rsync attempt $n failed: $*" >> "$log"
        sleep $((n * ${RSYNC_RETRY_SLEEP:-5}))
    done
    return 1
}

# rsync_retry_z LOG RSYNC-ARGS...: the same, compressed (zlib level 1: tokens.npy shrinks ~3.5x, jsonl ~9x, for a
# slow uplink); the last attempt goes uncompressed in case the two rsyncs disagree about compression
# (UPLOAD_COMPRESS=0: never compress)
rsync_retry_z() {
    local log=$1 n z
    shift
    for n in 1 2 3; do
        z=()
        if [ "${UPLOAD_COMPRESS:-1}" = 1 ] && [ "$n" -lt 3 ]; then z=(-z --compress-level=1); fi
        if rsync -a --partial --timeout=300 ${z[@]+"${z[@]}"} -e "$(rsync_e)" "$@" >> "$log" 2>&1; then return 0; fi
        echo "rsync attempt $n failed (${z[*]:-uncompressed}): $*" >> "$log"
        sleep $((n * ${RSYNC_RETRY_SLEEP:-5}))
    done
    return 1
}

# sha256 of files, coreutils or macOS
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
