#!/usr/bin/env bash
# The pod side of the scaling experiment, unattended (scaling/README.md); scaling/launch.sh starts it in tmux from the
# uploaded inputs. Stages setup, extract, subsets, score, compact, analyze and manifest each leave <stage>.ok or
# <stage>.failed in $P, it stops at the first failure and resumes there when rerun; settings are at the top.
set -uo pipefail  # no -e: every failure is handled and reported by run_stage
cd "$(dirname "$0")/../.." || exit 1
IN=$PWD  # the uploaded stage: harvest/ probe_eval/ scaling/ configs.json render-scaling/ split-v2/ probes-orig/
export PATH="$HOME/.local/bin:$PATH"
WS=${WS:-/workspace}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$WS/.cache/uv}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$WS/.cache/uv-python}
export HF_HOME=${HF_HOME:-$WS/.cache/huggingface}
export HF_XET_CHUNK_CACHE_SIZE_BYTES=${HF_XET_CHUNK_CACHE_SIZE_BYTES:-0}
MODEL_DIR=${MODEL_DIR:-$WS/models/Qwen3.8-27B}
MODEL_REVISION=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0  # as harvest/pod/setup.sh (the probes' activations)
ACTS=${ACTS:-$WS/acts}
OUT=${OUT:-$WS/scaling-out}
P=${PIPELINE_DIR:-$WS/scaling-pipeline}
PROBES=$OUT/probes-scaling
SCORES=$OUT/scores-scaling
COMPACT=$OUT/compact
REPORT=$OUT/report
LOGS=$OUT/logs
PULLED="probes-scaling compact report logs"  # what the manifest covers and launch.sh pull brings back
HPY=$IN/harvest/.venv/bin/python
PPY=$IN/probe_eval/.venv/bin/python
CHUNK=${CHUNK:-8192}
MIN_FREE_GB=${MIN_FREE_GB:-350}   # model 60 + envs/caches 15 + acts 136 + scores ~50-75 + slack; what exists counts
MIN_GPU_MIB=${MIN_GPU_MIB:-79000}  # score.py at --chunk 8192 peaks at ~70 GiB on the 262k-token sequences
DELETE_ACTS=${DELETE_ACTS:-0}     # 1: remove $ACTS once subsets is ok (frees 136 GB; a later redo re-extracts)
SETUP_TIMEOUT_MIN=${SETUP_TIMEOUT_MIN:-120}
SEED=${SEED:-0}
N_BOOT=${N_BOOT:-1000}
SUBSETS_ARGS=${SUBSETS_ARGS:-}    # more subsets.py options, e.g. "--draws 5"
FROM_STAGE=${FROM_STAGE:-}        # redo this stage and the later ones (launch.sh start --from STAGE)
STAGES="setup extract subsets score compact analyze manifest"
mkdir -p "$P"

now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "$(now) $*" | tee -a "$P/pipeline.log"; }
note() { echo "$*" >> "$P/$STAGE.note"; }                 # goes into <stage>.ok
why() { echo "$*" > "$P/$STAGE.why"; echo "FAILED: $*"; }  # goes into <stage>.failed and FAILED
warn() { echo "$(now) [$STAGE] $*" >> "$P/WARNINGS"; note "WARNING: $*"; echo "WARNING: $*"; }
free_gb() { df -Pk "$1" 2>/dev/null | awk 'NR == 2 {print int($4 / 1e6)}'; }
used_gb() { if [ -e "$1" ]; then du -sk "$1" 2>/dev/null | awk '{print int($1 / 1e6)}'; else echo 0; fi; }
limited() {  # limited MINUTES CMD...: CMD, killed after MINUTES (exit 124)
    local m=$1
    shift
    if [ "$m" -gt 0 ] && command -v timeout >/dev/null; then timeout -k 60 "${m}m" "$@"; else "$@"; fi
}
retry() {  # retry CMD...: 3 attempts, 30 s and 120 s apart (network steps resume)
    local n
    for n in 1 2 3; do
        "$@" && return 0
        [ "$n" = 3 ] && return 1
        echo "attempt $n of '$*' failed; retrying in $((n * n * 30))s"
        sleep $((n * n * 30))
    done
}
ncpu() { nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4; }

# --- one copy at a time (a pid lock, not flock: children must not inherit and hold it) ----------------------------
pid_is_runner() {
    local pid=$1 args
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || return 1
    if [ -r "/proc/$pid/cmdline" ]; then args=$(tr '\0' ' ' < "/proc/$pid/cmdline")
    elif ps -o pid= -p $$ >/dev/null 2>&1; then args=$(ps -o args= -p "$pid" 2>/dev/null)
    else return 0; fi  # neither /proc nor a usable ps: a live pid has to do
    [[ "$args" == *scaling/pod/run.sh* ]]
}
LOCK="$P/.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
    other=$(cat "$LOCK/pid" 2>/dev/null || true)
    if pid_is_runner "$other"; then
        echo "scaling/pod/run.sh is already running (pid $other); follow it with scaling/launch.sh POD status" >&2
        exit 3
    fi
    rm -rf "$LOCK"
    mkdir "$LOCK" || { echo "cannot take the lock $LOCK" >&2; exit 3; }
fi
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT

if [ -n "$FROM_STAGE" ]; then
    [[ " $STAGES " == *" $FROM_STAGE "* ]] || { echo "FROM_STAGE=$FROM_STAGE is not one of: $STAGES" >&2; exit 2; }
    redo=0
    for s in $STAGES; do
        [ "$s" = "$FROM_STAGE" ] && redo=1
        if [ "$redo" = 1 ] && [ -f "$P/$s.ok" ]; then mv "$P/$s.ok" "$P/$s.ok.redone.$(date +%s)"; fi
    done
    rm -f "$P/DONE" "$OUT/MANIFEST.sha256"
    say "FROM_STAGE=$FROM_STAGE: that stage and the later ones run again"
fi
if [ -f "$P/DONE" ]; then
    say "already DONE ($(head -1 "$P/DONE")); on the laptop: scaling/launch.sh POD pull"
    exit 0
fi
if [ -f "$P/FAILED" ]; then
    say "retrying after: $(head -1 "$P/FAILED")"
    mv "$P/FAILED" "$P/FAILED.$(date +%s)"
fi
[ -f "$P/started" ] || { now > "$P/started"; date +%s > "$P/started.epoch"; }
INPUTS_ID=$(sha256sum "$IN/inputs.sha256" 2>/dev/null | cut -c1-16)
say "start (pid $$) in $IN, inputs $INPUTS_ID, WS=$WS"
# setup.ok describes an environment a container restart can take away (uv, the venvs' CUDA libraries)
if [ -f "$P/setup.ok" ] && ! { "$HPY" -c "import torch, fla" && "$PPY" -c "import torch, fla"; } >/dev/null 2>&1; then
    say "setup.ok exists but the venvs do not import torch and fla (container restarted?): setup runs again"
    mv "$P/setup.ok" "$P/setup.ok.stale.$(date +%s)"
fi
for s in $STAGES; do  # resuming on other inputs is allowed (a fixed script), but said
    if [ -f "$P/$s.ok" ] && ! grep -qx "inputs=$INPUTS_ID" "$P/$s.ok"; then
        say "note: stage $s was ok on other inputs ($(sed -n 's/^inputs=//p' "$P/$s.ok")); it is kept" \
            "(launch.sh start --from $s redoes it)"
    fi
done

# --- stage runner -------------------------------------------------------------------------------------------------
run_stage() {  # run_stage NAME FUNCTION: skip if ok; else run with output to $P/NAME.log; markers; stop on failure
    STAGE=$1
    shift
    if [ -f "$P/$STAGE.ok" ]; then say "stage $STAGE: already ok"; return 0; fi
    local t0 start end dur rc reason
    if [ -f "$P/$STAGE.failed" ]; then mv "$P/$STAGE.failed" "$P/$STAGE.failed.$(date +%s)"; fi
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
        { echo "stage=$STAGE"; echo "start=$start"; echo "end=$end"; echo "seconds=$dur"; echo "inputs=$INPUTS_ID"
          cat "$P/$STAGE.note" 2>/dev/null || true; } > "$P/$STAGE.ok.tmp" && mv "$P/$STAGE.ok.tmp" "$P/$STAGE.ok"
        say "stage $STAGE: ok in ${dur}s"
        return 0
    fi
    reason=$(cat "$P/$STAGE.why" 2>/dev/null || echo "exit $rc")
    { echo "stage=$STAGE"; echo "start=$start"; echo "end=$end"; echo "seconds=$dur"; echo "why=$reason"
      cat "$P/$STAGE.note" 2>/dev/null
      echo "--- last 40 lines of $P/$STAGE.log"; tail -40 "$P/$STAGE.log"; } > "$P/$STAGE.failed"
    { echo "FAILED at stage $STAGE: $reason"; echo "at $end after ${dur}s in the stage"
      echo "details: $P/$STAGE.failed, log $P/$STAGE.log"
      echo "fix the cause, then rerun scaling/launch.sh POD start (resumes from this stage)"; } > "$P/FAILED"
    say "FAILED at stage $STAGE: $reason"
    rm -f "$P/CURRENT"
    exit 1
}

# --- stages -------------------------------------------------------------------------------------------------------
setup_env() {  # uv, both venvs (flash-linear-attention included: extract.py requires it), CUDA visible
    if ! command -v uv >/dev/null; then
        # PATH is set above; do not edit shell profiles (they can be root-owned on pods)
        retry bash -c 'curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh' || return 1
    fi
    local d
    for d in harvest probe_eval; do
        echo "--- uv sync in $d"
        (cd "$IN/$d" && retry uv sync --locked --extra kernels) || return 1
        "$IN/$d/.venv/bin/python" -c "import importlib.metadata as im, torch, fla; assert torch.cuda.is_available(), 'no CUDA'; print('$d:', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), 'fla', im.version('flash-linear-attention'))" \
            || return 1
    done
}

st_setup() {
    local driver mib name need have want
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
    mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
    name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    echo "GPU $name, ${mib} MiB, driver $driver; $(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l) GPU(s)"
    note "gpu=$name driver=$driver"
    # the locked torch 2.14.1 wheels are built for CUDA 13.0
    [ "${driver%%.*}" -ge 580 ] 2>/dev/null || { why "NVIDIA driver '$driver' < 580 (CUDA 13.0 wheels): another image/host"; return 1; }
    [ "${mib%%.*}" -ge "$MIN_GPU_MIB" ] 2>/dev/null \
        || { why "GPU has ${mib} MiB, need >= $MIN_GPU_MIB (score.py at --chunk $CHUNK peaks ~70 GiB)"; return 1; }
    [[ "$name" == *A100* ]] || warn "GPU is '$name', not an A100: the reference check against the original probes" \
        "(extracted on an A100 with fla) may not reach its tolerance"

    echo "--- inputs against inputs.sha256"
    (cd "$IN" && sha256sum -c --quiet inputs.sha256) || { why "uploaded inputs do not match inputs.sha256 (re-run launch.sh start)"; return 1; }
    echo "inputs ok: $(wc -l < "$IN/inputs.sha256" | tr -d ' ') files"

    # disk: what already exists (model, acts, scores) counts toward MIN_FREE_GB
    mkdir -p "$MODEL_DIR" "$OUT"
    have=$(( $(used_gb "$MODEL_DIR") + $(used_gb "$ACTS") + $(used_gb "$SCORES") ))
    need=$(( MIN_FREE_GB > have ? MIN_FREE_GB - have : 0 ))
    df -h "$WS"
    echo "disk: $(free_gb "$WS") GB free in $WS, need >= $need (MIN_FREE_GB=$MIN_FREE_GB minus $have GB already there)"
    [ "$(free_gb "$WS")" -ge "$need" ] || { why "only $(free_gb "$WS") GB free in $WS, need >= $need GB (MIN_FREE_GB=$MIN_FREE_GB: model 60, envs 15, acts 136, scores ~50-75, slack)"; return 1; }

    limited "$SETUP_TIMEOUT_MIN" bash -c "$(declare -f retry setup_env); IN=$(printf '%q' "$IN"); setup_env"
    case $? in
        0) ;;
        124) why "environment setup did not finish in $SETUP_TIMEOUT_MIN min"; return 1 ;;
        *) why "environment setup failed (uv install, uv sync --locked --extra kernels, or no CUDA)"; return 1 ;;
    esac

    # Only the text model is used, but the checkpoint stores it next to the vision tower in the same shards, so
    # everything is downloaded (the revision harvest extracted the original probes' activations with).
    echo "--- model $MODEL_REVISION -> $MODEL_DIR"
    limited "$SETUP_TIMEOUT_MIN" bash -c "$(declare -f retry); retry $(printf '%q' "$IN/harvest/.venv/bin/hf") download Qwen/Qwen3.8-27B --revision $MODEL_REVISION --local-dir $(printf '%q' "$MODEL_DIR")" \
        || { why "model download failed or took over $SETUP_TIMEOUT_MIN min"; return 1; }
    [ -f "$MODEL_DIR/config.json" ] || { why "no $MODEL_DIR/config.json after the download"; return 1; }
    have=$(sha256sum "$MODEL_DIR/tokenizer.json" | cut -d' ' -f1)
    want=$("$PPY" -c "import json; print(json.load(open('$IN/render-scaling/meta.json'))['tokenizer_sha256'])")
    [ "$want" = "$have" ] || { why "render tokenizer $want != model tokenizer $have"; return 1; }
    echo "tokenizer ok: $have"
    note "model=$(used_gb "$MODEL_DIR")GB free_after=$(free_gb "$WS")GB"
}

st_extract() {  # harvest/pod/run.sh's two steps; extract.py resumes and refuses acts of another plan
    (cd "$IN/harvest" && "$HPY" extract.py --plan plan --model "$MODEL_DIR" --out "$ACTS") \
        || { why "extract.py failed (see the log)"; return 1; }
    (cd "$IN/harvest" && "$HPY" acts.py check --plan plan --acts "$ACTS") \
        || { why "acts.py check failed: incomplete or inconsistent activations in $ACTS"; return 1; }
    note "acts=$(used_gb "$ACTS")GB"
}

st_subsets() {
    [ -d "$ACTS" ] || { why "no $ACTS (deleted after an earlier subsets?): launch.sh start --from extract"; return 1; }
    rm -rf "$PROBES.tmp"
    # shellcheck disable=SC2086  # SUBSETS_ARGS is a list of options
    (cd "$IN/harvest" && "$HPY" subsets.py --plan plan --acts "$ACTS" --configs "$IN/configs.json" \
        --out "$PROBES.tmp" --reference-probes "$IN/probes-orig" --seed "$SEED" --device cuda $SUBSETS_ARGS) \
        || { why "subsets.py failed (a reference-check failure means the f=1 directions do not reproduce the original probes)"; return 1; }
    for f in probes.npy meta.json synthetic.json; do
        [ -f "$PROBES.tmp/$f" ] || { why "subsets.py wrote no $f"; return 1; }
    done
    # score.py's resume check hashes probes.npy and meta.json: keep the old directory when the directions are the
    # same up to float noise (CUDA's index_add_ is not deterministic) and so are the rules, or the scores go with it
    if [ -d "$PROBES" ] && "$PPY" - "$PROBES" "$PROBES.tmp" <<'EOF'
import json, os, sys
import numpy as np
a, b = sys.argv[1:]
def meta(d):  # configs_sha256 and the reference check's cos / rel_l2 may differ; its verdict may not
    m = json.load(open(f"{d}/meta.json"))
    rc = m.pop("reference_check", None)
    m.pop("configs_sha256", None)
    return m, rc.get("ok") if isinstance(rc, dict) else rc
x, y = np.load(f"{a}/probes.npy"), np.load(f"{b}/probes.npy")
same = sorted(os.listdir(a)) == sorted(os.listdir(b)) and meta(a) == meta(b) and x.shape == y.shape \
    and np.array_equal(np.isnan(x), np.isnan(y))
if same:  # per direction, relative L2 difference <= 1e-5
    x, y = (np.nan_to_num(v.reshape(len(v), -1).astype(np.float64)) for v in (x, y))
    same = bool((np.linalg.norm(x - y, axis=1) <= 1e-5 * np.linalg.norm(y, axis=1)).all())
sys.exit(0 if same else 1)
EOF
    then
        for f in probes.npy meta.json synthetic.json; do
            if ! cmp -s "$PROBES/$f" "$PROBES.tmp/$f"; then
                warn "subsets.py gave the same directions (up to float noise) and rules: the earlier $PROBES" \
                    "(its meta.json, synthetic metrics and configs_sha256) and its scores are kept"
                break
            fi
        done
        rm -rf "$PROBES.tmp"
    else
        if [ -d "$SCORES" ] && [ -d "$PROBES" ]; then
            warn "the directions changed: the scores of the old ones ($SCORES) are removed"
            rm -rf "$SCORES" "$COMPACT" "$REPORT" "$P/score.longest"
        fi
        rm -rf "$PROBES"
        mv "$PROBES.tmp" "$PROBES"
    fi
    note "$("$PPY" - "$PROBES/meta.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
rc = m.get("reference_check")
rc = rc.get("ok", rc) if isinstance(rc, dict) else rc
print(f"directions={len(m['probes'])} layers={len(m['layers'])} reference_check={json.dumps(rc)[:80]}")
EOF
)"
}

scores_gb() {  # GB score.py's arrays take (setup.sh's formula, no per-token outputs)
    "$PPY" - "$IN/render-scaling" "$PROBES" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1] + "/meta.json")); p = json.load(open(sys.argv[2] + "/meta.json"))
n = r["n_passages"]
close = sum(v for k, v in r["passages_by_channel"].items() if k.endswith("/tool_calls"))
L, V = len(p["layers"]), len(p["probes"]) * len(p["parts"])
print(int(((n + close) * L * V * 16 + n * L * V * 2 * 4 + (n + 1) * 8) / 1e9) + 1)
EOF
}

st_score() {
    local need have score_cmd
    need=$(scores_gb) || { why "cannot size the scores from the render and probes meta"; return 1; }
    have=$(used_gb "$SCORES")
    echo "scores: ~$need GB (memory-mapped, filled in place), $have GB already written; $(free_gb "$OUT") GB free"
    [ "$(free_gb "$OUT")" -ge $((need - have + 5)) ] \
        || { why "only $(free_gb "$OUT") GB free, the scores need ~$((need - have + 5)) GB more (DELETE_ACTS=1 frees 136 GB)"; return 1; }
    score_cmd=("$PPY" score.py --render "$IN/render-scaling" --probes "$PROBES" --model "$MODEL_DIR" --out "$SCORES"
               --tok-layers none --chunk "$CHUNK")
    # the longest prefix tree first and unverified: a GPU out of memory shows within minutes, not hours in
    if [ ! -f "$P/score.longest" ] || [ ! -f "$SCORES/done.npy" ]; then
        echo "--- longest tree first (memory check)"
        (cd "$IN/probe_eval" && "${score_cmd[@]}" --limit 1 --longest-first --verify 0) \
            || { why "score.py failed on the longest tree (out of memory? try CHUNK=4096)"; return 1; }
        now > "$P/score.longest"
    fi
    echo "--- all sequences (resumes; verification on)"
    (cd "$IN/probe_eval" && "${score_cmd[@]}") || { why "score.py failed or VERIFY FAILED (see $SCORES/verify.json)"; return 1; }
    "$PPY" - "$SCORES" <<'EOF' || { why "scores incomplete or unverified after score.py"; return 1; }
import json, sys
import numpy as np
d = sys.argv[1]
v = json.load(open(d + "/verify.json"))
done = np.load(d + "/done.npy")
print(f"verify ok={v.get('ok')}, {int(done.sum())}/{done.size} sequences done")
sys.exit(0 if v.get("ok") is True and done.all() else 1)
EOF
    note "scores=$(used_gb "$SCORES")GB $(grep -h 'tok/s' "$P/score.log" | tail -1 | cut -c1-120)"
}

st_compact() {
    rm -rf "$COMPACT.tmp"
    (cd "$IN/probe_eval" && "$PPY" scaling.py compact --scores "$SCORES" --probes "$PROBES" --out "$COMPACT.tmp") \
        || { why "scaling.py compact failed or refused (unverified or partial scores?)"; return 1; }
    rm -rf "$COMPACT"
    mv "$COMPACT.tmp" "$COMPACT"
    note "compact=$(du -sh "$COMPACT" | cut -f1)"
}

st_analyze() {
    rm -rf "$REPORT.tmp"
    (cd "$IN/probe_eval" && "$PPY" scaling.py analyze --render "$IN/render-scaling" --compact "$COMPACT" \
        --probes-meta "$PROBES/meta.json" --synthetic "$PROBES/synthetic.json" --split "$IN/split-v2" \
        --out "$REPORT.tmp" --n-boot "$N_BOOT" --seed "$SEED") || { why "scaling.py analyze failed"; return 1; }
    [ -f "$REPORT.tmp/report.json" ] || { why "scaling.py analyze wrote no report.json"; return 1; }
    rm -rf "$REPORT"
    mv "$REPORT.tmp" "$REPORT"
}

st_manifest() {  # logs into $OUT/logs, then sha256 of everything launch.sh pull brings back
    local f n_files n_lines
    rm -rf "$LOGS.tmp"
    mkdir -p "$LOGS.tmp"
    for f in "$P"/*.ok "$P"/*.log "$P"/timings.tsv "$P"/WARNINGS "$P"/started "$P"/score.longest \
             "$IN/inputs.sha256" "$IN/plan.txt"; do
        [ -f "$f" ] && cp -p "$f" "$LOGS.tmp/"
    done
    cp -p "$SCORES/meta.json" "$LOGS.tmp/scores-meta.json"
    cp -p "$SCORES/verify.json" "$LOGS.tmp/scores-verify.json"
    nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$LOGS.tmp/gpus.csv" 2>&1
    rm -rf "$LOGS"
    mv "$LOGS.tmp" "$LOGS"
    # shellcheck disable=SC2016,SC2086  # $0 is expanded by the inner bash; PULLED is a list of directories
    (cd "$OUT" && find $PULLED -type f -print0 | xargs -0 -n 1 -P "$(ncpu)" bash -c 'sha256sum "$0"') \
        | sort -k 2 > "$OUT/MANIFEST.sha256.tmp" || { why "sha256 of the outputs failed"; return 1; }
    # shellcheck disable=SC2086
    n_files=$(cd "$OUT" && find $PULLED -type f | wc -l | tr -d ' ')
    n_lines=$(wc -l < "$OUT/MANIFEST.sha256.tmp" | tr -d ' ')
    [ "$n_files" = "$n_lines" ] || { why "manifest has $n_lines lines for $n_files files"; return 1; }
    mv "$OUT/MANIFEST.sha256.tmp" "$OUT/MANIFEST.sha256"
    cp "$OUT/MANIFEST.sha256" "$P/MANIFEST.sha256"
    note "manifest=$n_lines files"
    # shellcheck disable=SC2086
    echo "$OUT/MANIFEST.sha256: $n_lines files, $(cd "$OUT" && du -shc $PULLED | tail -1 | cut -f1)"
}

for s in $STAGES; do
    run_stage "$s" "st_$s"
    if [ "$s" = subsets ] && [ "$DELETE_ACTS" = 1 ] && [ -d "$ACTS" ]; then
        say "DELETE_ACTS=1: removing $ACTS ($(used_gb "$ACTS") GB)"
        rm -rf "$ACTS"
    fi
done

total=$(( $(date +%s) - $(cat "$P/started.epoch" 2>/dev/null || date +%s) ))
{ echo "DONE at $(now) (started $(cat "$P/started"))$([ -f "$P/WARNINGS" ] && echo ", WITH WARNINGS")"
  [ -f "$P/WARNINGS" ] && { echo "warnings:"; sed 's/^/  /' "$P/WARNINGS"; }
  cut -f1,4,5 "$P/timings.tsv" | sed 's/^/  /'; } > "$P/DONE.tmp"
mv "$P/DONE.tmp" "$P/DONE"
rm -f "$P/CURRENT"
say "DONE in ~$((total / 60)) min of wall time; on the laptop: scaling/launch.sh POD pull"
