"""The fake world of the local rehearsal: a laptop-side `ssh` and pods that are directories on this Mac.

    .venv/bin/python tests/rehearsal/fakes.py ROOT POD [POD ...]   # ROOT/bin/ssh, ROOT/pods/<POD>/..., ROOT/env.sh

A pod is ROOT/pods/<POD>: workspace/ (its /workspace; WS on the laptop must point here), home/ (its $HOME, empty:
no uv, no caches), tmp/, tmux/ (its own tmux server), bin/ (what differs from a GPU pod), fake/ (the hardware
faults: n_gpus, broken_gpus, hung_gpus, hf_fail_once, by uuid). The laptop's `ssh` (ROOT/bin/ssh) recognises a host
*@fakepod-<POD> anywhere in its arguments (so "ssh -p 22022 root@fakepod-a" pasted whole works) and runs the remote
command with `env -i` (HOME, PATH, TMPDIR, TMUX_TMPDIR of the pod, nothing of the laptop's environment), as sshd
would; rsync and pull.py go through it too. ROOT/pods/<POD>/down makes the pod unreachable.

Pod bin/:
  nvidia-smi  N_GPUS x "NVIDIA RTX PRO 6000 Blackwell Server Edition", 97887 MiB, driver 580.82.07, fixed uuids
  uv          `uv sync` makes .venv/bin/python (below); `uv run python ...` runs it (the torch.cuda line of setup.sh
              is answered with a canned line: no CUDA here); `uv run hf download ... --local-dir D` copies the tiny
              checkpoint (fake/hf_fail_once: the first download dies half way, as a network blip)
  timeout     coreutils semantics (new process group, -k, exit 124), which macOS lacks
  tmux        the real one (Homebrew), with the pod's own socket directory
The .venv/bin/python that the fake uv writes runs the laptop's venv python (CPU torch) with the fla stand-in on
PYTHONPATH; for score.py it appends `--device cpu --verify-max-nll 20 --verify-max-len 262144` (no GPU; a random
model's next-token loss is ~12.4; with 6 rollouts on 4 shards, shards 0 and 1 own a single 85-99k-token rollout and
would have nothing <= 2 x chunk to verify, which cannot happen on render-v1: 214-308 such sequences per shard); for gpu_check.py on a uuid listed in fake/hung_gpus it sleeps forever, on one in fake/broken_gpus it appends
`--model <the perturbed checkpoint>` (that GPU "computes wrong values").
"""

import os
import pathlib
import shutil
import sys

ROOT_CODE = pathlib.Path(__file__).resolve().parents[2]
REALPY = ROOT_CODE / ".venv" / "bin" / "python"


def uuid(i):
    return f"GPU-5ea1fa4e-{i:04d}-4b1d-9e7a-00000000000{i}"


SSH = r'''#!/usr/bin/env bash
# rehearsal ssh: runs the remote command in the fake pod named by *@fakepod-<POD>, with only the pod's environment
echo "$(date +%H:%M:%S) $*" >> __ROOT__/ssh.log
host=""
while [ $# -gt 0 ]; do
    case "$1" in *@fakepod-*) host=$1; shift; break ;; esac
    shift
done
[ -n "$host" ] || { echo "fake ssh: no *@fakepod-* host" >&2; exit 255; }
pod=__ROOT__/pods/${host#*@fakepod-}
[ -d "$pod" ] || { echo "ssh: Could not resolve hostname ${host#*@}" >&2; exit 255; }
[ -e "$pod/down" ] && { echo "ssh: connect to host ${host#*@} port 22: Connection refused" >&2; exit 255; }
cmd="$*"
[ -n "$cmd" ] || cmd="bash -l"
exec env -i HOME="$pod/home" USER=root LOGNAME=root SHELL=/bin/bash LANG=C.UTF-8 \
    PATH="$pod/bin:/usr/bin:/bin:/usr/sbin:/sbin" TMPDIR="$pod/tmp" TMUX_TMPDIR="$pod/tmux" \
    /bin/bash -c "$cmd"
'''

NVIDIA_SMI = r'''#!/usr/bin/env bash
# rehearsal nvidia-smi: fake/n_gpus GPUs (default 4)
n=$(cat __POD__/fake/n_gpus 2>/dev/null || echo 4)
q="" fmt=""
for a in "$@"; do
    case "$a" in --query-gpu=*) q=${a#--query-gpu=} ;; --format=*) fmt=${a#--format=} ;; esac
done
if [ -z "$q" ]; then echo "fake nvidia-smi: $n x NVIDIA RTX PRO 6000 Blackwell Server Edition, driver 580.82.07"; exit 0; fi
units=1; header=1
case "$fmt" in *nounits*) units=0 ;; esac
case "$fmt" in *noheader*) header=0 ;; esac
IFS=, read -r -a fields <<< "$q"
if [ "$header" = 1 ]; then
    h=""
    for f in "${fields[@]}"; do
        case "$f" in memory.*) u=" [MiB]" ;; utilization.*) u=" [%]" ;; *) u="" ;; esac
        [ "$units" = 1 ] || u=""
        h="${h:+$h, }$f$u"
    done
    echo "$h"
fi
i=0
while [ "$i" -lt "$n" ]; do
    row=""
    for f in "${fields[@]}"; do
        case "$f" in
            index) v=$i ;;
            uuid) v="GPU-5ea1fa4e-$(printf %04d "$i")-4b1d-9e7a-00000000000$i" ;;
            name) v="NVIDIA RTX PRO 6000 Blackwell Server Edition" ;;
            driver_version) v=580.82.07 ;;
            memory.total) v=97887; [ "$units" = 1 ] && v="$v MiB" ;;
            memory.used) v=0; [ "$units" = 1 ] && v="$v MiB" ;;
            utilization.gpu) v=0; [ "$units" = 1 ] && v="$v %" ;;
            *) v="[N/A]" ;;
        esac
        row="${row:+$row, }$v"
    done
    echo "$row"
    i=$((i + 1))
done
'''

UV = r'''#!/usr/bin/env bash
# rehearsal uv (see tests/rehearsal/fakes.py)
POD=__POD__
case "${1:-}" in
sync)
    mkdir -p .venv/bin
    cat > .venv/bin/python <<'PYEOF'
__PYWRAP__
PYEOF
    chmod +x .venv/bin/python
    echo "Resolved 120 packages; Installed (rehearsal: .venv/bin/python -> the laptop venv, CPU torch + fla stand-in)"
    ;;
run)
    shift
    case "${1:-}" in
    python)
        shift
        if [[ "$*" == *torch.cuda.is_available* ]]; then
            echo "2.14.1 13.0 NVIDIA RTX PRO 6000 Blackwell Server Edition 95 GiB (rehearsal: canned, no CUDA here)"
            exit 0
        fi
        exec "$PWD/.venv/bin/python" "$@" ;;
    hf)
        shift
        dir=""
        while [ $# -gt 0 ]; do [ "$1" = --local-dir ] && dir=$2; shift; done
        [ -n "$dir" ] || { echo "fake hf: no --local-dir" >&2; exit 2; }
        mkdir -p "$dir"
        echo "fake hf download -> $dir"
        if [ -f "$POD/fake/hf_fail_once" ]; then
            rm -f "$POD/fake/hf_fail_once"
            cp __MODEL__/tokenizer.json "$dir/"
            echo "Error: Connection reset by peer (rehearsal: network blip half way)" >&2
            exit 1
        fi
        for f in __MODEL__/*; do [ "$(basename "$f")" = config.json ] || cp "$f" "$dir/"; done
        cp __MODEL__/config.json "$dir/"  # last, as hf's local-dir download finishes files one by one
        ;;
    *) echo "fake uv run: unsupported $*" >&2; exit 2 ;;
    esac ;;
*) echo "fake uv: unsupported $*" >&2; exit 2 ;;
esac
'''

PYWRAP = r'''#!/usr/bin/env bash
# rehearsal "venv" python: the laptop venv (CPU torch) with the fla stand-in; score.py on the CPU
export PYTHONPATH=__SHIM__${PYTHONPATH:+:$PYTHONPATH}
extra=()
gpu=${CUDA_VISIBLE_DEVICES:-}
case "${1:-}" in
*score.py) extra=(--device cpu --verify-max-nll 20 --verify-max-len 262144) ;;
*gpu_check.py)
    if [ -n "$gpu" ] && grep -qxF "$gpu" __POD__/fake/hung_gpus 2>/dev/null; then
        echo "rehearsal: GPU $gpu hangs"; exec sleep 100000
    fi
    if [ -n "$gpu" ] && grep -qxF "$gpu" __POD__/fake/broken_gpus 2>/dev/null; then extra=(--model __BROKEN__); fi ;;
esac
exec __REALPY__ "$@" ${extra[@]+"${extra[@]}"}'''

TIMEOUT = r'''#!__REALPY__ -I
"""rehearsal timeout(1) with coreutils semantics: own process group, TERM on expiry (exit 124), -k KILL later."""
import os, signal, subprocess, sys

def secs(s):
    u = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    return float(s[:-1]) * u[s[-1]] if s[-1] in u else float(s)

a, kill_after = sys.argv[1:], None
while a and a[0].startswith("-"):
    if a[0] in ("-k", "--kill-after"):
        kill_after, a = secs(a[1]), a[2:]
    elif a[0].startswith("--kill-after="):
        kill_after, a = secs(a[0].split("=", 1)[1]), a[1:]
    elif a[0] == "--":
        a = a[1:]
        break
    else:
        sys.exit(f"timeout: unsupported option {a[0]}")
dur, cmd = secs(a[0]), a[1:]
try:
    os.setpgid(0, 0)
except OSError:
    pass
p = subprocess.Popen(cmd)
for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(s, lambda n, f: p.send_signal(n))
try:
    rc = p.wait(timeout=dur if dur > 0 else None)
except subprocess.TimeoutExpired:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    p.send_signal(signal.SIGTERM)
    os.killpg(0, signal.SIGTERM)
    try:
        p.wait(timeout=kill_after)
    except subprocess.TimeoutExpired:
        os.killpg(0, signal.SIGKILL)
    sys.exit(124)
sys.exit(rc if rc >= 0 else 128 - rc)
'''


def write(path, text, **subs):
    for k, v in subs.items():
        text = text.replace(f"__{k}__", str(v))
    path.write_text(text)
    path.chmod(0o755)


def make_pod(root, name, inputs, n_gpus=4):
    pod = root / "pods" / name
    if pod.exists():
        shutil.rmtree(pod)
    for d in ("workspace", "home", "tmp", "tmux", "bin", "fake"):
        (pod / d).mkdir(parents=True)
    (pod / "tmux").chmod(0o700)
    (pod / "fake" / "n_gpus").write_text(f"{n_gpus}\n")
    write(pod / "bin" / "nvidia-smi", NVIDIA_SMI, POD=pod)
    pywrap = PYWRAP
    for k, v in {"SHIM": inputs / "fla_shim", "POD": pod, "BROKEN": inputs / "model-broken", "REALPY": REALPY}.items():
        pywrap = pywrap.replace(f"__{k}__", str(v))
    write(pod / "bin" / "uv", UV, POD=pod, MODEL=inputs / "model", PYWRAP=pywrap)
    write(pod / "bin" / "timeout", TIMEOUT, REALPY=REALPY)
    tmux = shutil.which("tmux")
    if tmux:
        os.symlink(tmux, pod / "bin" / "tmux")
    return pod


def main():
    root = pathlib.Path(sys.argv[1]).resolve()
    inputs = root / "inputs"
    (root / "bin").mkdir(parents=True, exist_ok=True)
    write(root / "bin" / "ssh", SSH, ROOT=root)
    for name in sys.argv[2:]:
        print(f"pod {name}: {make_pod(root, name, inputs)}")


if __name__ == "__main__":
    main()
