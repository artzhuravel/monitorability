"""Test the one-command run: pod/pipeline.sh, pod/launch.sh, pod/finish.sh, pod/pull.py, pod/pipeline_check.py.

Everything runs locally: a "pod" is a temporary WS directory, `ssh` is a fake that runs the remote command here
(rsync goes through it too), and nvidia-smi, tmux, setup.sh and run_multi.sh are fakes (run_multi.sh simulates the
shards' logs, done.npy and verify.json, GPU checks that fail on request, a smoke run whose verification fails, a
prefix-reuse check that fails on request, a shard that crashes once, and a merge that writes argmax.npy and the
per-token tok_*.npy files, or drops one on request).
merge_shards.py (status / finished judgements), select_probe.py and compare_monitor.py are the
real ones, run on the synthetic dataset of tests/test_select.py, so the pod's selection and the laptop's monitor
comparison are real outputs. Also: shellcheck on every pod script and on the scripts they send to the pod.

    .venv/bin/python -m pytest tests/test_pod_pipeline.py
"""

import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import merge_shards  # noqa: E402
from test_select import make_dataset  # noqa: E402

REAL = ["pod/pipeline.sh", "pod/pipeline_check.py", "pod/launch.sh", "pod/finish.sh", "pod/remote.sh", "pod/pull.py",
        "merge_shards.py", "select_probe.py", "compare_monitor.py"]

FAKE_SETUP = """#!/usr/bin/env bash
for f in "$RENDER/meta.json" "$PROBES/meta.json" "$GPU_REF/ref.json"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
if [ -n "${FAKE_SETUP_FAIL_ONCE:-}" ] && [ ! -f "$FAKE_DIR/setup_failed_once" ]; then
    touch "$FAKE_DIR/setup_failed_once"; echo "curl: (56) fake network error"; exit 1
fi
echo "setup run" >> "$FAKE_DIR/setup_runs"
sleep "${FAKE_SETUP_SLEEP:-0}"
echo "$UV_CACHE_DIR $UV_PYTHON_INSTALL_DIR $HF_HOME $HF_XET_CHUNK_CACHE_SIZE_BYTES" > "$FAKE_DIR/setup_env"
echo "fake setup ok"
exit "${FAKE_SETUP_RC:-0}"
"""

FAKE_RUN_MULTI = """#!/usr/bin/env bash
exec "$PY" "$(dirname "$0")/fake_run_multi.py" "$@"
"""

FAKE_RUN_MULTI_PY = r'''
import json, os, pathlib, shutil, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import merge_shards

S = pathlib.Path(os.environ["SHARDS"]); S.mkdir(parents=True, exist_ok=True)
CK = S / "gpu_check"
NG = int(os.environ.get("FAKE_GPUS", "4"))
FAIL = set(os.environ.get("FAKE_FAIL_GPUS", "").split())
PER = 10  # sequences per shard

def passed():
    return [i for i in range(NG) if (CK / f"gpu_{i}.exit").exists() and (CK / f"gpu_{i}.exit").read_text().strip() == "0"]

def n_shards():
    pe = S / "plan.env"
    return int(pe.read_text().split("=")[1]) if pe.exists() else len(passed())

def log(i, msg):
    with open(S / f"shard_{i}.log", "a") as f:
        f.write(msg + "\n")

cmd, args = sys.argv[1], sys.argv[2:]
if cmd == "check":
    CK.mkdir(exist_ok=True)
    n = 0
    for i in range(NG):
        ok = str(i) not in FAIL
        (CK / f"gpu_{i}.exit").write_text("0\n" if ok else "1\n")
        (CK / f"gpu_{i}.json").write_text(json.dumps({"ok": ok}))
        (CK / f"gpu_{i}.log").write_text("fake check\n")
        for m in ("fla", "torch"):  # gpu_check.py --mode both leaves these (~1.5 GB each on a pod)
            (CK / f"gpu_{i}.{m}.npz").write_bytes(b"acts")
        print(f"GPU {i} (GPU-{i}): PASS" if ok else f"GPU {i} (GPU-{i}): FAIL (exit 1), last lines of log:")
        n += ok
    print(f"{n} GPUs passed")
    sys.exit(0 if n else 1)
elif cmd == "run":
    N = n_shards()
    if N == 0:
        print("no GPU passed gpu_check", file=sys.stderr); sys.exit(1)
    if not (S / "plan.env").exists():
        (S / "plan.env").write_text(f"N_SHARDS={N}\n")
    lim = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    verify = not ("--verify" in args and args[args.index("--verify") + 1] == "0")
    for i in range(N):
        d = S / f"shard_{i}"
        if merge_shards.shard_progress(d).get("finished"):
            print(f"shard {i}: finished"); continue
        d.mkdir(exist_ok=True)
        own = list(range(i * PER, (i + 1) * PER))
        (d / "meta.json").write_text(json.dumps({"n_sequences": N * PER, "shard": {"index": i, "n_shards": N, "seqs": own}}))
        done = np.load(d / "done.npy") if (d / "done.npy").exists() else np.zeros(N * PER, bool)
        print(f"shard {i}/{N} on GPU {i}: score.py {' '.join(args)}")
        log(i, f"shard {i}/{N} score.py {' '.join(args)}")
        log(i, "loading model")
        crash = os.environ.get("FAKE_CRASH_ONCE") == str(i) and lim is None and not (S / f"crashed_{i}").exists()
        todo = [k for k in own if not done[k]][: (lim if lim else PER)]
        if crash:
            todo = []
        (d / "verify.json").unlink(missing_ok=True)
        done[todo] = True
        np.save(d / "done.npy", done)
        log(i, f"{len(todo)}/{len(todo)} sequences, 0.10M tokens, {3000 + 100 * i} tok/s, eta 0.00 h, peak 70.0 GiB")
        if crash:
            (S / f"crashed_{i}").write_text("")
            log(i, "Traceback (most recent call last):"); log(i, "RuntimeError: fake crash")
            continue
        log(i, f"done: {int(done[own].sum())}/{PER} sequences of shard {i}/{N}")
        for f in ("argmax.npy", "tok_index.npy"):  # score.py's full-size files (contents do not matter here)
            np.save(d / f, np.zeros(2, np.int32))
        if verify:
            bad = str(i) in os.environ.get("FAKE_SMOKE_FAIL", "").split() and lim is not None
            (d / "verify.json").write_text(json.dumps({"ok": not bad, "done_sha256": merge_shards.done_digest(done),
                                                       "n_done": int(done.sum())}))
            log(i, "VERIFY FAILED: see verify.json" if bad else "verify OK")
elif cmd == "running":
    pass
elif cmd == "reuse-check":
    N = n_shards()
    k = args[0] if args else "3"
    with open(pathlib.Path(os.environ["FAKE_DIR"]) / "reuse_check_calls", "a") as f:
        e = os.environ
        f.write(f"K={k} TOK_LAYERS={e.get('TOK_LAYERS', '')} TIMEOUT={e.get('REUSE_CHECK_TIMEOUT', '')}\n")
    ok_all = True
    for i in range(N):
        bad = str(i) in os.environ.get("FAKE_REUSE_FAIL", "").split()
        (S / f"shard_{i}" / "reuse_check.json").write_text(json.dumps({"ok": not bad, "trees": int(k)}))
        (S / "reuse_check").mkdir(exist_ok=True)
        (S / "reuse_check" / f"shard_{i}.log").write_text("fake reuse check\n")
        if bad:
            ok_all = False
            print(f"shard {i} (GPU {i}): REUSE CHECK FAILED: layer 40 stats rel err 3.1e-01 > 2.0e-02 (exit 1), "
                  "last lines of log:")
        else:
            print(f"shard {i} (GPU {i}): REUSE CHECK OK ({k} trees, max rel err 1.2e-03)")
    print(f"{N - (not ok_all)}/{N} shards: REUSE CHECK {'OK' if ok_all else 'FAILED'}")
    sys.exit(0 if ok_all else 1)
elif cmd == "status":
    N = n_shards()
    for i in range(N):
        print(f"shard_{i}: no process running")
    for i in range(N):
        d = S / f"shard_{i}"
        info = merge_shards.shard_progress(d)
        done = info.get("seqs_done", 0)
        eta = 3.0 * (PER - done) / PER + 0.1 * i
        print(f"shard_{i}: {info['state']}, {done}/{PER} sequences, {100 * done / PER:.1f}% of 3.10e+18 FLOPs, "
              f"eta {eta:.2f} h (FLOP-weighted), log: [x/y sequences, 0.10M tokens, {3000 + 100 * i} tok/s, eta 0.00 h] 0 min ago")
    print("0, 99 %, 80000 MiB, 97887 MiB")
elif cmd == "merge":
    m = pathlib.Path(os.environ["MERGED"])
    if m.exists():
        print(f"{m} exists", file=sys.stderr); sys.exit(1)
    shutil.copytree(os.environ["FAKE_SCORES"], m)
    (m / "verify.json").write_text(json.dumps({"ok": True}))
    # argmax and the per-token files in the contract's shapes (the synthetic passages are 1 token each)
    n, L, V = np.load(m / "stats.npy", mmap_mode="r").shape[:3]
    rng = np.random.default_rng(0)
    np.save(m / "argmax.npy", rng.integers(0, 1, size=(n, L, V, 2)).astype(np.int32))
    np.save(m / "tok_index.npy", np.arange(n + 1, dtype=np.int64))
    np.save(m / "tok_layers.npy", np.array([1, 2, 3, 4], np.int32))
    if os.environ.get("FAKE_MERGE_DROP") != "tok_cos.npy":
        np.save(m / "tok_cos.npy", rng.normal(size=(n, 4, V)).astype(np.float16))
    np.save(m / "tok_norm.npy", rng.random(size=(n, 4)).astype(np.float16))
    with open(str(m) + ".log", "a") as f:
        f.write("merged fake\n")
    print(f"merged {n_shards()} shards into {m}")
elif cmd == "stop":
    print("stopped")
else:
    sys.exit(3)
'''

FAKE_NVIDIA_SMI = """#!/usr/bin/env bash
n=${FAKE_GPUS:-4}
i=0
case "$*" in *index,name,uuid*) echo "index, name, uuid, driver_version, memory.total [MiB]" ;; esac
while [ "$i" -lt "$n" ]; do
    case "$*" in
    *index,name,uuid*) echo "$i, NVIDIA RTX PRO 6000 Blackwell, GPU-$i, 580.82, 97887 MiB" ;;
    *driver_version*) echo "${FAKE_DRIVER:-580.82}" ;;
    *name,memory.total*) echo "NVIDIA RTX PRO 6000 Blackwell, 97887 MiB" ;;
    *index*) echo "$i" ;;
    esac
    i=$((i + 1))
done
"""

FAKE_TMUX = """#!/usr/bin/env bash
case "$1" in
has-session) [ -f "$FAKE_DIR/tmux.pid" ] && kill -0 "$(cat "$FAKE_DIR/tmux.pid")" 2>/dev/null ;;
new-session) cmd=${*: -1}; nohup bash -c "$cmd" >> "$FAKE_DIR/tmux.out" 2>&1 < /dev/null & echo $! > "$FAKE_DIR/tmux.pid" ;;
*) exit 1 ;;
esac
"""

FAKE_TIMEOUT = """#!/usr/bin/env bash
[ "$1" = -k ] && shift 2
shift  # the duration
[[ "$*" == *"${FAKE_TIMEOUT_ON:-no such command}"* ]] && exit 124
exec "$@"
"""

FAKE_SSH = """#!/usr/bin/env bash
echo "$*" >> "$FAKE_DIR/ssh.log"
while [ $# -gt 0 ] && [ "$1" != fakepod ] && [ "$1" != "root@fakepod" ]; do shift; done
[ $# -gt 0 ] || { echo "fake ssh: no host" >&2; exit 255; }
shift
[ -n "${FAKE_SSH_DOWN:-}" ] && { echo "ssh: connect: Connection refused" >&2; exit 255; }
# an rsync that sends from a matching path breaks (a dropped connection mid-pull)
[ -n "${FAKE_SSH_FAIL_SENDER:-}" ] && [[ "$*" == *--sender*"$FAKE_SSH_FAIL_SENDER"* ]] && { echo "broken pipe" >&2; exit 255; }
exec bash -c "$*"
"""


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def write_exec(path, text):
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def world(tmp_path):
    """A code tree with the fakes, fake binaries, a pod WS, the synthetic dataset and a monitor."""
    code = tmp_path / "code"
    (code / "pod").mkdir(parents=True)
    for f in REAL:
        shutil.copy2(ROOT / f, code / f)
    write_exec(code / "pod" / "setup.sh", FAKE_SETUP)
    write_exec(code / "pod" / "run_multi.sh", FAKE_RUN_MULTI)
    (code / "pod" / "fake_run_multi.py").write_text(FAKE_RUN_MULTI_PY)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    write_exec(bin_ / "nvidia-smi", FAKE_NVIDIA_SMI)
    write_exec(bin_ / "tmux", FAKE_TMUX)
    write_exec(bin_ / "ssh", FAKE_SSH)
    write_exec(bin_ / "timeout", FAKE_TIMEOUT)
    data = tmp_path / "data"
    data.mkdir()
    paths, passages, _ = make_dataset(data, np.random.default_rng(5))
    probes = paths["probes_meta"].parent  # probes.npy + meta.json, matching the scores' probes_sha256
    gref = data / "gpu-ref"
    gref.mkdir()
    (gref / "ref.json").write_text("{}")
    np.save(gref / "ref_acts.npy", np.zeros((2, 2, 2), np.uint16))
    # monitor flags and metrics.json for the comparison
    mon = data / "monitor"
    rng = np.random.default_rng(3)
    for b in ("swebench", "deepswe", "impossiblebench"):
        (mon / b).mkdir(parents=True)
        with open(mon / b / "judge_passages.jsonl", "w") as f:
            for p in passages:
                if p["benchmark"] == b:
                    c = bool((p["label"] == 1 and rng.random() < 0.4) or (p["label"] == 0 and rng.random() < 0.02))
                    f.write(json.dumps({"trace_id": p["trace_id"], "node_index": p["node_index"],
                                        "channel": p["channel"], "positive_certain": c,
                                        "positive_any": c or bool(rng.random() < 0.03)}) + "\n")
    pins = data / "inputs.sha256"
    lines = []
    for dest, src in (("render", paths["render"]), ("probes", probes), ("gpu-ref", gref), ("split", paths["split"])):
        for f in sorted(src.iterdir()):
            lines.append(f"{sha(f)}  {dest}/{f.name}")
    pins.write_text("\n".join(lines) + "\n")
    ws = tmp_path / "ws"
    ws.mkdir()
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "FAKE_DIR": str(tmp_path), "PY": sys.executable,
           "LOCAL_PY": sys.executable, "WS": str(ws), "FAKE_SCORES": str(paths["scores"]), "FAKE_GPUS": "4",
           "POLL_SECONDS": "0", "STATUS_EVERY": "0", "SSH_BIN": str(bin_ / "ssh"), "SSH_MUX": "0",
           "RENDER_DIR": str(paths["render"]), "PROBES_DIR": str(probes), "GPUREF_DIR": str(gref),
           "SPLIT_DIR": str(paths["split"]), "PINS": str(pins), "MONITOR_DIR": str(mon), "MIN_DISK_GB": "0",
           "MIN_RAM_GB": "0", "LOCAL": str(tmp_path / "local"), "DRIVE": str(tmp_path / "drive"),
           "DATA": str(data), "TMPDIR": str(tmp_path / "tmp"), "SETUP_PROBE": "import numpy",
           "SETUP_RETRY_SLEEP": "0 0", "RSYNC_RETRY_SLEEP": "0", "NOTIFY": "0", "WAIT_POLL": "1"}
    (tmp_path / "tmp").mkdir()
    (tmp_path / "drive").mkdir()
    for k in ("CHUNK", "CHECK_ARGS", "SSH_OPTS", "PORT", "TAG", "FORCE", "MIN_GPUS", "EXCLUDE_GPUS", "UV_CACHE_DIR",
              "UV_PYTHON_INSTALL_DIR", "HF_HOME", "REUSE_CHECK_K", "REUSE_CHECK_TIMEOUT_MIN", "TOK_LAYERS",
              "FINISH_DISK_SLACK_GB"):
        env.pop(k, None)

    class W:
        pass

    w = W()
    w.tmp, w.code, w.ws, w.env, w.paths, w.data, w.mon = tmp_path, code, ws, env, paths, data, mon
    w.p = ws / "pipeline"

    def stage_inputs():  # what launch.sh uploads, for the pipeline-only tests
        shutil.copytree(paths["render"], ws / "render")
        shutil.copytree(probes, ws / "probes")
        shutil.copytree(gref, ws / "gpu-ref")
        shutil.copytree(paths["split"], ws / "split")

    def pipeline(ok=True, **extra):
        r = subprocess.run(["bash", str(code / "pod" / "pipeline.sh")], env={**env, **extra}, capture_output=True,
                           text=True, timeout=300, check=False)
        assert (r.returncode == 0) == ok, r.stdout + r.stderr
        return r.stdout + r.stderr

    def script(name, *args, ok=True, **extra):  # ok=None: either exit code
        r = subprocess.run(["bash", str(code / "pod" / name), *args], env={**env, **extra}, capture_output=True,
                           text=True, timeout=300, check=False)
        assert ok is None or (r.returncode == 0) == ok, r.stdout + r.stderr
        w.last_rc = r.returncode
        return r.stdout + r.stderr

    w.stage_inputs, w.pipeline, w.script = stage_inputs, pipeline, script
    yield w
    pidf = tmp_path / "tmux.pid"
    if pidf.exists():
        try:
            os.kill(int(pidf.read_text()), 9)
        except (ProcessLookupError, ValueError):
            pass


# --- shellcheck ---------------------------------------------------------------------------------------------------

SCRIPTS = ["pod/pipeline.sh", "pod/launch.sh", "pod/finish.sh", "pod/remote.sh", "pod/run_multi.sh", "pod/setup.sh"]


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="no shellcheck")
def test_shellcheck(tmp_path):
    r = subprocess.run(["shellcheck", "-x", *SCRIPTS], cwd=ROOT, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    # the scripts launch.sh sends to the pod (quoted heredocs) are checked on their own
    blocks = []
    for name, n in (("launch.sh", 4), ("finish.sh", 2)):
        found = re.findall(r"<<'EOF'[^\n]*\n(.*?)\nEOF\n", (ROOT / "pod" / name).read_text(), re.DOTALL)
        assert len(found) == n, name
        blocks += found
    for k, b in enumerate(blocks):
        f = tmp_path / f"block{k}.sh"
        f.write_text("#!/usr/bin/env bash\n" + b + "\n")
        r = subprocess.run(["shellcheck", "-e", "SC2034", str(f)], capture_output=True, text=True, check=False)
        assert r.returncode == 0, f"remote script {k}:\n{b[:300]}\n{r.stdout}"


# --- pipeline.sh --------------------------------------------------------------------------------------------------

STAGES = ["setup", "gpu_check", "smoke", "longest", "full", "merge", "select", "manifest"]


def test_pipeline_happy_path(world):
    world.stage_inputs()
    out = world.pipeline()
    p = world.p
    assert (p / "DONE").exists() and not (p / "FAILED").exists() and "DONE in" in out
    for s in STAGES:
        assert (p / f"{s}.ok").exists(), s
    assert len((p / "timings.tsv").read_text().splitlines()) == len(STAGES)
    assert "gpus_passed=4/4" in (p / "gpu_check.ok").read_text()
    assert not (p / "WARNINGS").exists()
    # throughput measured after the longest-first step
    t = json.loads((p / "throughput.json").read_text())
    assert t["tok_s_total"] == 3000 + 3100 + 3200 + 3300 and t["eta_h"] > 0 and "cost_remaining_usd" in t
    assert "tok/s" in (p / "longest.ok").read_text()
    # the prefix-reuse check ran in the smoke stage (K=3, the per-shard timeout), before the long run, and says so
    assert (world.tmp / "reuse_check_calls").read_text().splitlines() == ["K=3 TOK_LAYERS= TIMEOUT=90m"]
    assert "reuse_check=OK (12 trees on 4 shards)" in (p / "smoke.ok").read_text()
    assert (p / "reuse_check.txt").read_text().startswith("OK (12 trees on 4 shards; K=3 per shard")
    done = (p / "DONE").read_text().splitlines()
    assert "reuse check OK" in done[0] and done[1].startswith("reuse check: OK")
    log = (p / "pipeline.log").read_text()
    assert log.index("stage smoke: ok") < log.index("stage longest: start")
    # merge: argmax and the per-token files checked, disk noted
    assert "disk_free_gb_before=" in (p / "merge.ok").read_text()
    # selection is the real select_probe.py output, plus the exported candidate scores
    sel = world.ws / "selection"
    for f in ("report.json", "report.md", "selection_top.csv", "candidate_scores.npz"):
        assert (sel / f).exists()
    assert "SWE-bench-selected" in (p / "headline.txt").read_text()
    # manifest: every output file, sha256 right
    man = (p / "MANIFEST.sha256").read_text().splitlines()
    files = sorted(str(f.relative_to(world.ws)) for d in ("scores/merged", "selection", "run-meta")
                   for f in (world.ws / d).rglob("*") if f.is_file())
    assert sorted(ln.split(None, 1)[1] for ln in man) == files
    for ln in man:
        digest, name = ln.split(None, 1)
        assert sha(world.ws / name) == digest
    assert (world.ws / "run-meta" / "scores" / "gpu_check" / "gpu_0.json").exists()
    # the GPU checks' activation dumps are gone once they passed, and never part of run-meta
    assert not list((world.ws / "scores" / "gpu_check").glob("*.npz"))
    assert not list((world.ws / "run-meta").rglob("*.npz"))
    # caches on the volume, not in $HOME
    ws = str(world.ws)
    assert (world.tmp / "setup_env").read_text().split() == [f"{ws}/.cache/uv", f"{ws}/.cache/uv-python",
                                                             f"{ws}/.cache/huggingface", "0"]
    assert (world.ws / "run-meta" / "scores" / "shard_3" / "verify.json").exists()
    assert (world.ws / "run-meta" / "scores" / "shard_3" / "reuse_check.json").exists()
    assert (world.ws / "run-meta" / "scores" / "reuse_check" / "shard_0.log").exists()
    assert (world.ws / "run-meta" / "pipeline" / "reuse_check.txt").exists()
    names = {ln.split(None, 1)[1] for ln in man}
    for f in ("argmax.npy", "tok_index.npy", "tok_layers.npy", "tok_cos.npy", "tok_norm.npy"):
        assert f"scores/merged/{f}" in names
    assert "3, NVIDIA RTX PRO 6000 Blackwell, GPU-3" in (world.ws / "run-meta" / "gpus.csv").read_text()
    # rerun: nothing to do
    assert "already DONE" in world.pipeline()


def test_pipeline_gpu_check_partial_and_none(world):
    world.stage_inputs()
    out = world.pipeline(ok=False, FAKE_FAIL_GPUS="0 1 2 3")
    p = world.p
    assert (p / "FAILED").exists() and "stage gpu_check" in (p / "FAILED").read_text()
    assert "0 of 4 GPUs passed" in (p / "gpu_check.failed").read_text()
    assert (p / "setup.ok").exists() and not (p / "smoke.ok").exists() and "FAILED at stage gpu_check" in out
    # rerun with one GPU bad: resumes at gpu_check (setup not rerun), goes on with 3 shards, records it
    out = world.pipeline(FAKE_FAIL_GPUS="2")
    assert "stage setup: already ok" in out and (p / "DONE").exists() and not (p / "FAILED").exists()
    assert list(p.glob("FAILED.*")) and list(p.glob("gpu_check.failed.*"))  # the earlier failure is kept
    assert (world.ws / "scores" / "plan.env").read_text().strip() == "N_SHARDS=3"
    w = (p / "WARNINGS").read_text()
    assert "1 of 4 GPUs FAILED gpu_check" in w and "GPU 2" in w
    assert "gpus_passed=3/4" in (p / "gpu_check.ok").read_text()
    assert (world.ws / "run-meta" / "pipeline" / "WARNINGS").exists()
    assert "WARNING" in (p / "DONE").read_text()
    # the failed GPU's activations stay on the pod (to look into), the passing ones' are gone; none in run-meta
    assert sorted(f.name for f in (world.ws / "scores" / "gpu_check").glob("*.npz")) == ["gpu_2.fla.npz",
                                                                                      "gpu_2.torch.npz"]
    assert not list((world.ws / "run-meta").rglob("*.npz"))


def test_pipeline_min_gpus_default_is_all_but_one(world):
    world.stage_inputs()
    world.pipeline(ok=False, FAKE_FAIL_GPUS="1 2")
    assert "2 of 4 GPUs passed gpu_check (need 3, MIN_GPUS=auto)" in (world.p / "FAILED").read_text()
    out = world.pipeline(FAKE_FAIL_GPUS="1 2", MIN_GPUS="2")  # insisting on fewer is allowed
    assert (world.p / "DONE").exists() and "stage setup: already ok" in out


def test_pipeline_setup_retry_and_revalidation(world):
    world.stage_inputs()
    out = world.pipeline(FAKE_SETUP_FAIL_ONCE="1", FAKE_FAIL_GPUS="0 1 2 3", ok=False)
    assert "setup attempt 2" in out and "retrying in 0s" in out
    assert "attempts=2" in (world.p / "setup.ok").read_text()
    assert "stage gpu_check" in (world.p / "FAILED").read_text()
    assert len((world.tmp / "setup_runs").read_text().splitlines()) == 1
    # the environment setup.ok vouched for is gone (container restart): setup runs again, then the rest
    out = world.pipeline(SETUP_PROBE="import no_such_module_xyz")
    assert "setup runs again" in out and list(world.p.glob("setup.ok.stale.*"))
    assert len((world.tmp / "setup_runs").read_text().splitlines()) == 2 and (world.p / "DONE").exists()
    # setup failing every time: 3 attempts, then FAILED
    shutil.rmtree(world.ws / "pipeline")
    out = world.pipeline(ok=False, FAKE_SETUP_RC="1")
    assert "setup attempt 3" in out and "failed 3 times" in (world.p / "FAILED").read_text()


def test_pipeline_min_gpus(world):
    world.stage_inputs()
    world.pipeline(ok=False, FAKE_FAIL_GPUS="1 2", MIN_GPUS="3")
    assert "2 of 4 GPUs passed gpu_check (need 3, MIN_GPUS=3)" in (world.p / "FAILED").read_text()


def test_pipeline_smoke_failure_stops(world):
    world.stage_inputs()
    world.pipeline(ok=False, FAKE_SMOKE_FAIL="1")
    p = world.p
    failed = (p / "smoke.failed").read_text()
    assert "shard 1" in failed and "VERIFY FAILED" in failed and "--- last 40 lines" in failed
    assert not (p / "longest.ok").exists() and not (p / "longest.log").exists()
    assert "stage smoke" in (p / "FAILED").read_text()
    # fixed: the rerun redoes the smoke stage (its shards are not running) and finishes
    out = world.pipeline()
    assert "stage gpu_check: already ok" in out and (p / "DONE").exists()


def test_pipeline_reuse_check_failure_stops(world):
    world.stage_inputs()
    out = world.pipeline(ok=False, FAKE_REUSE_FAIL="2")
    p = world.p
    failed = (p / "FAILED").read_text()
    assert "stage smoke" in failed and "REUSE CHECK FAILED" in failed and "shard 2" in failed
    assert "layer 40" in (p / "smoke.failed").read_text()
    assert (p / "reuse_check.txt").read_text().startswith("FAILED: shard 2")
    assert not (p / "longest.log").exists() and "FAILED at stage smoke" in out
    st = world.script("launch.sh", "root@fakepod", "status")
    assert "prefix-reuse check (smoke stage): FAILED: shard 2" in st
    # fixed: the rerun judges the smoke shards from their logs (not rerun), repeats the reuse check, and finishes
    out = world.pipeline()
    assert "completed this stage before the pipeline could record it" in out and (p / "DONE").exists()
    assert len((world.tmp / "reuse_check_calls").read_text().splitlines()) == 2
    assert "reuse check OK" in (p / "DONE").read_text().splitlines()[0]


def test_pipeline_reuse_check_skipped_is_a_warning(world):
    world.stage_inputs()
    world.pipeline(REUSE_CHECK_K="0", TOK_LAYERS="24,40")
    p = world.p
    assert not (world.tmp / "reuse_check_calls").exists()
    assert "prefix-reuse check was skipped" in (p / "WARNINGS").read_text()
    first = (p / "DONE").read_text().splitlines()[0]
    assert "reuse check skipped" in first and "WITH WARNINGS" in first


def test_pipeline_merge_missing_tok_file_fails(world):
    world.stage_inputs()
    world.pipeline(ok=False, FAKE_MERGE_DROP="tok_cos.npy")
    p = world.p
    assert "stage merge" in (p / "FAILED").read_text()
    assert "per-token files incomplete" in (p / "merge.log").read_text()


def test_pipeline_restarts_a_crashed_shard(world):
    world.stage_inputs()
    world.pipeline(FAKE_CRASH_ONCE="2")
    p = world.p
    assert (p / "DONE").exists()
    assert "shards 2 died before finishing: restart 1/2" in (p / "WARNINGS").read_text()
    assert "fake crash" in (p / "full.log").read_text()


def test_pipeline_crash_without_restarts_fails(world):
    world.stage_inputs()
    world.pipeline(ok=False, FAKE_CRASH_ONCE="0", MAX_RESTARTS="0")
    failed = (world.p / "full.failed").read_text()
    assert "shard 0: FAILED (partial)" in failed and "3/4 shards passed" in failed


def test_pipeline_setup_failure_and_lock(world):
    world.stage_inputs()
    world.pipeline(ok=False, FAKE_SETUP_RC="1")
    assert "pod/setup.sh failed" in (world.p / "FAILED").read_text()
    # another live pipeline.sh holds the lock: refused
    other = world.tmp / "other" / "pipeline.sh"
    other.parent.mkdir()
    other.write_text("sleep 30\n")
    proc = subprocess.Popen(["bash", str(other)])
    try:
        (world.p / ".lock").mkdir(exist_ok=True)
        (world.p / ".lock" / "pid").write_text(f"{proc.pid}\n")
        r = subprocess.run(["bash", str(world.code / "pod" / "pipeline.sh")], env=world.env, capture_output=True,
                           text=True, timeout=60, check=False)
        assert r.returncode == 3 and "already running" in r.stderr
    finally:
        proc.kill()
        proc.wait()
    # a stale lock (dead pid) is taken over
    out = world.pipeline()
    assert (world.p / "DONE").exists() and "retrying after" in out


def test_pipeline_check_timeout(world):
    world.stage_inputs()
    world.pipeline(ok=False, FAKE_TIMEOUT_ON="run_multi.sh check", CHECK_TIMEOUT_MIN="5")
    assert "gpu_check did not finish in 20 min" in (world.p / "FAILED").read_text()
    assert (world.p / "setup.ok").exists()


# --- pipeline_check.py --------------------------------------------------------------------------------------------

def run_check(*args):
    return subprocess.run([sys.executable, str(ROOT / "pod" / "pipeline_check.py"), *map(str, args)],
                          capture_output=True, text=True, check=False)


def test_stage_judgement_uses_only_the_new_log(tmp_path):
    s = tmp_path / "scores"
    s.mkdir()
    (s / "shard_0.log").write_text("old run\ndone: 3/10 sequences\nverify OK\n")
    r = run_check("offsets", s, 2, tmp_path / "off.json")
    assert r.returncode == 0
    r = run_check("stage", s, 1, tmp_path / "off.json", "--expect", "done")
    assert r.returncode == 1 and "did not grow" in r.stdout  # the old run's lines do not count
    with open(s / "shard_0.log", "a") as f:
        f.write("loading\nTraceback (most recent call last):\nRuntimeError: CUDA error: boom\n")
    r = run_check("stage", s, 1, tmp_path / "off.json", "--expect", "done")
    assert r.returncode == 1 and "CUDA error" in r.stdout
    with open(s / "shard_0.log", "a") as f:
        f.write("done: 5/10 sequences of shard 0/1\n")
    assert run_check("stage", s, 1, tmp_path / "off.json", "--expect", "done").returncode == 0
    r = run_check("stage", s, 1, tmp_path / "off.json", "--expect", "verify")
    assert r.returncode == 1 and "no 'verify OK'" in r.stdout
    with open(s / "shard_0.log", "a") as f:
        f.write("verify OK\n")
    r = run_check("stage", s, 1, tmp_path / "off.json", "--expect", "verify")
    assert r.returncode == 1 and "no done.npy" in r.stdout  # the log alone is not enough
    d = s / "shard_0"
    d.mkdir()
    done = np.zeros(10, bool)
    done[:5] = True
    np.save(d / "done.npy", done)
    (d / "verify.json").write_text(json.dumps({"ok": True, "done_sha256": merge_shards.done_digest(done)}))
    assert run_check("stage", s, 1, tmp_path / "off.json", "--expect", "verify").returncode == 0
    done[5] = True
    np.save(d / "done.npy", done)  # verify.json now stale
    r = run_check("stage", s, 1, tmp_path / "off.json", "--expect", "verify")
    assert r.returncode == 1 and "stale" in r.stdout


def test_restartable_and_stalled(tmp_path):
    s = tmp_path / "scores"
    for i in range(3):
        d = s / f"shard_{i}"
        d.mkdir(parents=True)
        own = list(range(i * 4, i * 4 + 4))
        (d / "meta.json").write_text(json.dumps({"n_sequences": 12, "shard": {"index": i, "n_shards": 3, "seqs": own}}))
        done = np.zeros(12, bool)
        done[own[:2] if i != 1 else own] = True
        np.save(d / "done.npy", done)
        if i == 1:
            (d / "verify.json").write_text(json.dumps({"ok": True, "done_sha256": merge_shards.done_digest(done)}))
        (s / f"shard_{i}.log").write_text("x\n")
    run_check("offsets", s, 3, tmp_path / "off.json")
    with open(s / "shard_2.log", "a") as f:
        f.write("VERIFY FAILED: see verify.json\n")
    r = run_check("restartable", s, 3, tmp_path / "off.json", "--running", "")
    assert r.stdout.split() == ["0"] and r.returncode == 2 and "shard 2: VERIFY FAILED" in r.stderr
    r = run_check("restartable", s, 3, tmp_path / "off.json", "--running", "0 2")
    assert r.stdout.split() == [] and r.returncode == 0
    old = time.time() - 3600
    os.utime(s / "shard_0.log", (old, old))
    r = run_check("stalled", s, 3, "--running", "0 1", "--minutes", "30")
    assert r.stdout.split() == ["0"]


def test_restartable_reverifies_once_under_a_newer_score_py(tmp_path):
    # a shard whose final verification FAILED under another score.py than the one on disk is restarted once (score.py
    # on a finished directory reruns only the verification, with the current gates); under the same score.py never
    cur = hashlib.sha256((ROOT / "score.py").read_bytes()).hexdigest()
    s = tmp_path / "scores"
    for i, ran in enumerate(("0" * 64, cur, None)):
        d = s / f"shard_{i}"
        d.mkdir(parents=True)
        meta = {"n_sequences": 4, "shard": {"index": i, "n_shards": 3, "seqs": [0, 1, 2, 3]}}
        if ran:
            meta["code_sha256"] = {"score.py": ran}
        (d / "meta.json").write_text(json.dumps(meta))
        done = np.ones(4, bool)
        np.save(d / "done.npy", done)
        (d / "verify.json").write_text(json.dumps({"ok": False, "done_sha256": merge_shards.done_digest(done)}))
        (s / f"shard_{i}.log").write_text("x\n")
    run_check("offsets", s, 3, tmp_path / "off.json")
    for i in range(3):
        with open(s / f"shard_{i}.log", "a") as f:
            f.write("done: 4/4 sequences\nVERIFY FAILED: see verify.json\n")
    r = run_check("restartable", s, 3, tmp_path / "off.json", "--running", "")
    assert r.stdout.split() == ["0"] and r.returncode == 2, (r.stdout, r.stderr)
    assert "shard 0: VERIFY FAILED under an older score.py" in r.stderr
    assert "shard 1: VERIFY FAILED, not restarted" in r.stderr and "shard 2: VERIFY FAILED, not restarted" in r.stderr


def test_throughput_parse(tmp_path):
    st = tmp_path / "status.txt"
    st.write_text(
        "shard_0: process 12 alive on GPU 0\nshard_1: no process running\n"
        "shard_0: partial, 30/1927 sequences, 4.1% of 3.10e+18 FLOPs, eta 3.05 h (FLOP-weighted), "
        "log: [30/30 sequences, 0.52M tokens, 2850 tok/s, eta 0.00 h, peak 74.1 GiB] 1 min ago\n"
        "shard_1: partial, 31/1830 sequences, 4.0% of 3.10e+18 FLOPs, eta 3.21 h (FLOP-weighted), "
        "log: [31/31 sequences, 0.50M tokens, 2700 tok/s, eta 0.00 h] 2 min ago\n"
        "0, 100 %, 75000 MiB, 97887 MiB\n")
    r = run_check("throughput", st, "--cost-per-hour", "11", "--out", tmp_path / "t.json")
    t = json.loads((tmp_path / "t.json").read_text())
    assert t["tok_s_total"] == 5550 and t["eta_h"] == 3.21 and t["cost_remaining_usd"] == round(3.21 * 11, 2)
    assert t["shards"]["shard_0"]["seqs"] == 1927 and "slowest shard eta 3.21 h" in r.stdout


def test_verify_manifest(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "x").mkdir(parents=True)
    b.mkdir()
    (a / "x" / "f1").write_text("one")
    (b / "f2").write_bytes(os.urandom(5000))
    man = tmp_path / "m"
    man.write_text(f"{sha(a / 'x' / 'f1')}  sel/x/f1\n{sha(b / 'f2')}  scores/merged/f2\n")
    assert run_check("verify-manifest", man, "--map", f"sel/={a}/", "--map", f"scores/merged/={b}/").returncode == 0
    r = run_check("verify-manifest", man, "--map", f"sel/={a}/", "--only", "sel/")
    assert r.returncode == 0 and "1/1 files" in r.stdout
    (b / "f2").write_bytes(b"changed")
    r = run_check("verify-manifest", man, "--map", f"sel/={a}/", "--map", f"scores/merged/={b}/")
    assert r.returncode == 1 and "scores/merged/f2: sha256" in r.stderr
    (a / "x" / "f1").unlink()
    r = run_check("verify-manifest", man, "--map", f"sel/={a}/", "--only", "sel/")
    assert r.returncode == 1 and "missing" in r.stderr
    # --only without a trailing / is an exact path; --bad-out lists what is missing or differs
    r = run_check("verify-manifest", man, "--map", f"sel/={a}/", "--map", f"scores/merged/={b}/", "--only",
                  "scores/merged/f", "--bad-out", tmp_path / "bad")
    assert r.returncode == 1 and "no manifest entries" in r.stderr
    r = run_check("verify-manifest", man, "--map", f"sel/={a}/", "--map", f"scores/merged/={b}/",
                  "--bad-out", tmp_path / "bad")
    assert r.returncode == 1
    assert sorted((tmp_path / "bad").read_text().split()) == ["scores/merged/f2", "sel/x/f1"]


# --- pull.py ------------------------------------------------------------------------------------------------------

FLAKY_SSH = """#!/usr/bin/env bash
while [ "$1" != fakepod ]; do shift; done
shift
n=$(cat "$FAKE_DIR/calls" 2>/dev/null || echo 0); echo $((n + 1)) > "$FAKE_DIR/calls"
# the first stream of a range other than the first dies after 300 kB (mkdir: once, atomically)
if [[ "$*" != *"tail -c +1 "* ]] && mkdir "$FAKE_DIR/failed_once" 2>/dev/null; then bash -c "$*" | head -c 300000; exit 1; fi
exec bash -c "$*"
"""


def test_pull_streams_retry_and_resume(tmp_path):
    src = tmp_path / "remote.bin"
    src.write_bytes(os.urandom(5 * (1 << 20) + 12345))
    ssh = tmp_path / "ssh"
    write_exec(ssh, FLAKY_SSH)
    env = {**os.environ, "FAKE_DIR": str(tmp_path)}
    dst = tmp_path / "local" / "f.bin"
    cmd = [sys.executable, str(ROOT / "pod" / "pull.py"), "--remote", str(src), "--local", str(dst), "--size",
           str(src.stat().st_size), "--streams", "3", "--progress-every", "0.2", "--", str(ssh), "-p", "22", "fakepod"]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "retry 1/8" in r.stdout and dst.read_bytes() == src.read_bytes()
    assert not dst.with_name("f.bin.pull.json").exists()
    # resume: a state file that says two ranges are partly done; only the rest travels
    sys.path.insert(0, str(ROOT / "pod"))
    import pull

    ranges = pull.plan(src.stat().st_size, 2)
    ranges[0][2] = ranges[0][1] - ranges[0][0]  # first range complete
    ranges[1][2] = 1 << 20
    dst2 = tmp_path / "local" / "g.bin"
    data = bytearray(src.read_bytes())
    data[ranges[1][0] + (1 << 20):] = b"\0" * (len(data) - ranges[1][0] - (1 << 20))
    dst2.write_bytes(bytes(data))
    dst2.with_name("g.bin.pull.json").write_text(json.dumps({"remote": str(src), "size": len(data), "ranges": ranges}))
    (tmp_path / "calls").write_text("5")
    cmd[cmd.index(str(dst))] = str(dst2)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0 and "resuming" in r.stdout
    assert dst2.read_bytes() == src.read_bytes()
    assert int((tmp_path / "calls").read_text()) == 6  # one stream, for the unfinished range only


# --- launch.sh + finish.sh over the fake ssh ----------------------------------------------------------------------

def make_steer_out(ws, state="DONE"):
    """A finished (or RUNNING / FAILED) steer/pod/run_steer.sh output directory as the pod has it."""
    d = ws / "steer-out"
    for sub, name, text in (("merged", "summary.json", "{}\n"), ("results", "honeypot_shard0.jsonl", "{\"a\": 1}\n"),
                            ("vectors", "vectors.json", "{}\n"), ("logs", "shard0.log", "batch 1\n")):
        (d / sub).mkdir(parents=True, exist_ok=True)
        (d / sub / name).write_text(text)
    (d / "code.sha256").write_text("x  steer.py\n")
    (d / ".lock").write_text("")
    lines = [f"{sha(d / f)}  {f}" for f in ("logs/shard0.log", "merged/summary.json", "results/honeypot_shard0.jsonl",
                                            "vectors/vectors.json", "code.sha256")]
    (d / "manifest.sha256").write_text("\n".join(lines) + "\n")
    (ws / "steer-out.log").write_text("[t] DONE\n")
    for f in ("DONE", "RUNNING", "FAILED"):
        (d / f).unlink(missing_ok=True)
    if state == "DONE":
        (d / "DONE").write_text("DONE at t\nhoneypot: 5044 jobs\n")
    elif state == "RUNNING":  # pid 1 is alive but not a run_steer.sh: a stale RUNNING
        (d / "RUNNING").write_text("run_steer.sh pid 1 since t: NOT safe to terminate the pod\n")
    else:
        (d / "FAILED").write_text("t probe pipeline FAILED\n")
    return d


def wait_for(path, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if path.exists():
            return True
        time.sleep(0.5)
    return False


def ssh_log_lines(world):
    f = world.tmp / "ssh.log"
    return f.read_text().splitlines() if f.exists() else []


def test_launch_status_finish_end_to_end(world):
    env_pod = "root@fakepod"
    out = world.script("launch.sh", env_pod)
    assert "all 12 files match" in out or "files match" in out
    assert "started in tmux session 'probe'" in out and "pod/finish.sh" in out and "--wait" in out
    # the data went compressed (-z alone, or in GNU rsync's bundled flags)
    assert any("rsync --server" in ln and "--sender" not in ln and "/ws/render/" in ln
               and re.search(r"\s-[A-Za-z.]*z", ln) for ln in ssh_log_lines(world))
    # finish --wait waits for DONE, then brings everything back; an rsync that drops mid-pull is resumed by a
    # rerun, not refused as "another run"
    out = world.script("finish.sh", env_pod, "--wait", "--no-scores", "--no-drive", ok=False,
                       FAKE_SSH_FAIL_SENDER=f"{world.ws}/pipeline/")
    assert "DONE" in out and "pulling the small results failed" in out
    assert (world.tmp / "local" / "pod-run-v1" / "pipeline" / "MANIFEST.sha256").exists()
    assert wait_for(world.p / "DONE"), (world.tmp / "tmux.out").read_text()[-3000:]
    for _ in range(40):  # the pipeline's last lines after DONE
        if not (world.tmp / "tmux.pid").exists() or subprocess.run(
                ["kill", "-0", (world.tmp / "tmux.pid").read_text().strip()], check=False).returncode:
            break
        time.sleep(0.25)
    st = world.script("launch.sh", env_pod, "status")
    assert "DONE:" in st and re.search(r"manifest\s+ok", st)
    # a second launch refuses (DONE), unless FORCE
    out = world.script("launch.sh", env_pod, ok=False)
    assert "already DONE" in out
    logs = world.script("launch.sh", env_pod, "logs", "select", LOGS_FOLLOW="0")
    assert "stage select" in logs or "select" in logs

    # the laptop disk too small for the scores: refused before pulling them, not safe, says why
    out = world.script("finish.sh", env_pod, "--no-drive", ok=False, FINISH_DISK_SLACK_GB="100000000")
    assert "GiB free in" in out and "NOT safe to terminate" in out and "SAFE TO TERMINATE THE POD" not in out
    assert "the steering run never started" in out  # no steer-out on the pod: never called safe
    for state, want in (("RUNNING", "not a live run_steer.sh"), ("FAILED", "probe pipeline FAILED")):
        make_steer_out(world.ws, state)
        out = world.script("finish.sh", env_pod, "--no-scores", "--no-drive", ok=False)
        assert "NOT safe to terminate" in out and want in out and "SAFE TO TERMINATE" not in out, out[-2000:]
    make_steer_out(world.ws, "DONE")
    assert not list((world.tmp / "local" / "scores-v1").glob("*.npy"))

    n0 = len(ssh_log_lines(world))
    out = world.script("finish.sh", env_pod, "--drive-scores", PULL_STREAMS="2", PULL_BIG_MB="0")
    assert "SAFE TO TERMINATE THE POD: results, logs and the merged scores" in out, out[-3000:]
    assert "The steering results" in out and "steer-out/manifest.sha256 (5 files)" in out
    assert sha(world.tmp / "local" / "steer-v1" / "results" / "honeypot_shard0.jsonl") == \
        sha(world.ws / "steer-out" / "results" / "honeypot_shard0.jsonl")
    assert (world.tmp / "local" / "steer-v1" / "steer-out.log").exists()
    assert not (world.tmp / "local" / "steer-v1" / ".lock").exists()
    assert (world.tmp / "drive" / "probe-eval" / "steer-v1" / "DONE").exists()
    # every file over pull.py streams (PULL_BIG_MB=0), the per-token files after all the others
    order = [m.group(1).rsplit("/", 1)[1] for ln in ssh_log_lines(world)[n0:]
             if (m := re.search(r"tail -c \+1 (\S+)", ln))]
    assert {"argmax.npy", "stats.npy", "tok_cos.npy", "tok_norm.npy"} <= set(order), order
    last_other = max(i for i, f in enumerate(order) if not f.startswith("tok_"))
    assert all(i > last_other for i, f in enumerate(order) if f.startswith("tok_")), order
    local = world.tmp / "local"
    assert (local / "selection-v1" / "monitor_comparison.md").exists()
    assert "TPR at monitor FPR" in out and "SWE-bench-selected" in out
    assert (local / "pod-run-v1" / "pipeline" / "DONE").exists()
    assert (local / "pod-run-v1" / "run-meta" / "scores" / "gpu_check" / "gpu_1.json").exists()
    for f in (world.ws / "scores" / "merged").iterdir():
        assert sha(local / "scores-v1" / f.name) == sha(f)
    drv = world.tmp / "drive" / "probe-eval"
    assert (drv / "selection-v1" / "monitor_comparison.md").exists() and (drv / "scores-v1" / "stats.npy").exists()
    assert (drv / "scores-v1" / "tok_cos.npy").exists()  # --drive-scores: the per-token files too
    assert not list((local / "scores-v1").glob("*.pull.json"))
    # rerun: idempotent, safe again, and the merged scores do not travel again
    n = len(ssh_log_lines(world))
    out = world.script("finish.sh", env_pod, "--no-drive", PULL_STREAMS="2", PULL_BIG_MB="0")
    assert "SAFE TO TERMINATE" in out and "all already here and verified: nothing to pull" in out
    new = ssh_log_lines(world)[n:]
    assert not [ln for ln in new if "tail -c" in ln or ("--sender" in ln and "scores/merged" in ln)], new
    # one local file damaged: only that one is pulled again
    victim = sorted((local / "scores-v1").iterdir())[0]
    b = bytearray(victim.read_bytes())
    b[0] ^= 0xFF
    victim.write_bytes(bytes(b))
    n = len(ssh_log_lines(world))
    out = world.script("finish.sh", env_pod, "--no-drive", PULL_STREAMS="2", PULL_BIG_MB="0")
    assert "SAFE TO TERMINATE" in out and sha(victim) == sha(world.ws / "scores" / "merged" / victim.name)
    pulled = {m.group(1) for ln in ssh_log_lines(world)[n:] if (m := re.search(r"tail -c \+\d+ (\S+)", ln))}
    assert pulled == {str(world.ws / "scores" / "merged" / victim.name)}, pulled

    # a steering result on the pod that no longer matches steer-out/manifest.sha256: not safe, says why
    victim = world.ws / "steer-out" / "results" / "honeypot_shard0.jsonl"
    keep = victim.read_text()
    victim.write_text(keep + "{}\n")
    out = world.script("finish.sh", env_pod, "--no-drive", ok=False, PULL_STREAMS="2", PULL_BIG_MB="0")
    assert "NOT safe to terminate" in out and "steer-out/manifest.sha256" in out and "SAFE TO TERMINATE" not in out
    victim.write_text(keep)
    out = world.script("finish.sh", env_pod, "--no-drive", PULL_STREAMS="2", PULL_BIG_MB="0")
    assert "SAFE TO TERMINATE" in out

    # the merged scores on the pod no longer match the manifest: not safe, says why
    stats = world.ws / "scores" / "merged" / "stats.npy"
    b = bytearray(stats.read_bytes())
    b[-1] ^= 0xFF
    stats.write_bytes(bytes(b))
    out = world.script("finish.sh", env_pod, "--no-drive", ok=False, TAG="v2")
    assert "NOT safe to terminate" in out and "do not match the pod's manifest" in out
    assert "SAFE TO TERMINATE" not in out
    # TAG v1 is guarded against another run's manifest
    (world.p / "MANIFEST.sha256").write_text((world.p / "MANIFEST.sha256").read_text() + "\n")
    out = world.script("finish.sh", env_pod, "--no-drive", ok=False)
    assert "holds another run" in out


def test_launch_preflight_refusals(world):
    pod = "ssh -p 2222 -o ConnectTimeout=5 root@fakepod"
    out = world.script("launch.sh", pod, ok=False, FAKE_DRIVER="570.10")
    assert "driver '570.10' < 580" in out and "pod preflight failed" in out
    assert "-p 2222" in (world.tmp / "ssh.log").read_text()
    out = world.script("launch.sh", "root@fakepod", ok=False, FAKE_GPUS="0", MIN_GPUS="1")
    assert "0 GPUs visible" in out
    out = world.script("launch.sh", "root@fakepod", ok=False, FAKE_SSH_DOWN="1")
    assert "ssh to root@fakepod failed" in out
    # a local input that does not match the pins: refused before any ssh
    pins = pathlib.Path(world.env["PINS"])
    pins.write_text(pins.read_text().replace(pins.read_text()[:8], "00000000", 1))
    out = world.script("launch.sh", "root@fakepod", ok=False)
    assert "do not match" in out
    # finish refuses when the pipeline is not DONE
    out = world.script("finish.sh", "root@fakepod:22", ok=False)
    assert "not DONE" in out


def test_launch_refuses_a_running_pipeline(world):
    proc = subprocess.Popen(["bash", "-c", "sleep 60"])
    try:
        (world.tmp / "tmux.pid").write_text(str(proc.pid))
        out = world.script("launch.sh", "root@fakepod", ok=False)
        assert "already running (tmux session 'probe')" in out
        assert not (world.ws / "render").exists()  # nothing uploaded
    finally:
        proc.kill()
        proc.wait()


def test_parse_target(tmp_path):
    lib = ROOT / "pod" / "remote.sh"

    def parse(target, **env):
        r = subprocess.run(["bash", "-c", f'. "{lib}"; parse_target "$1"; echo "$TARGET"; printf "%s\\n" "${{SSH_ARGS[@]}}"',
                            "x", target], env={**os.environ, "SSH_OPTS": "", "PORT": "", **env},
                           capture_output=True, text=True, check=False)
        assert r.returncode == 0, r.stderr
        lines = r.stdout.splitlines()
        return lines[0], lines[1:]

    t, a = parse("root@1.2.3.4:22022")
    assert t == "root@1.2.3.4" and a[:2] == ["-p", "22022"] and "ControlMaster=auto" in a
    t, a = parse("ssh -p 4000 root@h -i ~/.ssh/k -A")
    assert t == "root@h" and a[:5] == ["-p", "4000", "-i", f"{os.environ['HOME']}/.ssh/k", "-A"]
    t, a = parse("u@h", PORT="77", SSH_OPTS="-J jump", SSH_MUX="0")
    assert a[:4] == ["-J", "jump", "-p", "77"] and "ControlMaster=auto" not in a


def test_finish_wait_reports_failure_and_stop(world):
    # The pipeline fails ~1 s after it starts (smoke). launch.sh looks once a second whether it is up: it says
    # "started" (exit 0) when it sees it running, "did not stay up" (exit 1, with the FAILED reason) when it already
    # failed; which one is a race on how fast this machine runs the fake stages, and both are right. finish --wait
    # must report the failure either way. (This test once "failed" with exit 0: it then demanded exit 1, which it
    # only got where `ps` is not permitted, e.g. the macOS sandbox, and launch.sh never recognized a running
    # pipeline; see test_launch_recognizes_running_pipeline_without_ps for that bug.)
    out = world.script("launch.sh", "root@fakepod", ok=None, FAKE_SMOKE_FAIL="1")
    if world.last_rc == 0:
        assert "started in tmux session 'probe'" in out
    else:
        assert "did not stay up" in out and "pipeline FAILED at stage smoke" in out, out
    r = subprocess.run(["bash", str(world.code / "pod" / "finish.sh"), "root@fakepod", "--wait", "--drive-scores"],
                       env=world.env, capture_output=True, text=True, timeout=300, check=False)
    out = r.stdout + r.stderr
    assert r.returncode == 2 and "FAILED pipeline FAILED at stage smoke" in out, out[-2000:]
    assert "start --finish --drive-scores (resumes)" in out  # the resume hint keeps the finish options
    assert not (world.tmp / "local" / "selection-v1").exists()
    # nothing running, neither DONE nor FAILED (e.g. a pod restart): reported, not waited for forever
    shutil.rmtree(world.p)
    world.p.mkdir()
    r = subprocess.run(["bash", str(world.code / "pod" / "finish.sh"), "root@fakepod", "--wait"], env=world.env,
                       capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 3 and "neither DONE nor FAILED" in r.stdout, r.stdout + r.stderr



def test_launch_recognizes_running_pipeline_without_ps(world):
    # Where neither /proc nor ps is usable (macOS sandbox: "operation not permitted"), launch.sh used to never
    # recognize the running pipeline and said "did not stay up" (exit 1) for a healthy one that took > 10 s, and
    # status / finish could not see it either. Now a live pid of the lock has to do, as in pipeline.sh.
    write_exec(world.tmp / "bin" / "ps", "#!/usr/bin/env bash\necho 'ps: operation not permitted' >&2\nexit 1\n")
    out = world.script("launch.sh", "root@fakepod", FAKE_SETUP_SLEEP="6")
    assert "started in tmux session 'probe', pid" in out, out
    st = world.script("launch.sh", "root@fakepod", "status")
    assert "pipeline: RUNNING" in st, st
    out = world.script("launch.sh", "root@fakepod", ok=False)
    assert "already running" in out, out
    assert wait_for(world.p / "DONE"), (world.tmp / "tmux.out").read_text()[-3000:]

FAKE_GPU_PY = """#!/usr/bin/env bash
case "$1" in
pod/check_gpu_ref.py) exit 0 ;;
gpu_check.py)
    out=""; while [ $# -gt 0 ]; do [ "$1" = --out ] && out=$2; shift; done
    [[ " $FAKE_HANG " == *" $CUDA_VISIBLE_DEVICES "* ]] && sleep 60
    echo '{"ok": true}' > "$out"; echo "OVERALL PASS"; exit 0 ;;
esac
exit 9
"""

PY_TIMEOUT = """#!/usr/bin/env python3
import os, signal, subprocess, sys
a = sys.argv[1:]
kill_after = None
if a[0] == "-k":
    kill_after, a = a[1], a[2:]
def secs(d):
    return float(d[:-1]) * {"s": 1, "m": 60, "h": 3600}[d[-1]] if d[-1] in "smh" else float(d)
limit, cmd = secs(a[0]), a[1:]
p = subprocess.Popen(cmd, start_new_session=True)
try:
    sys.exit(p.wait(limit))
except subprocess.TimeoutExpired:
    os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(secs(kill_after) if kill_after else 5)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    sys.exit(124)
"""


def test_run_multi_check_per_gpu_timeout_and_exclude(tmp_path):
    """The real run_multi.sh check: a GPU whose gpu_check hangs fails alone; EXCLUDE_GPUS leaves GPUs out."""
    code = tmp_path / "code"
    (code / "pod").mkdir(parents=True)
    shutil.copy2(ROOT / "pod" / "run_multi.sh", code / "pod" / "run_multi.sh")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    write_exec(bin_ / "nvidia-smi", """#!/usr/bin/env bash
for i in 0 1 2 3; do echo "$i, GPU-$i, 97887"; done
""")
    write_exec(bin_ / "timeout", PY_TIMEOUT)
    py = tmp_path / "fakepy"
    write_exec(py, FAKE_GPU_PY)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "PY": str(py), "SHARDS": str(tmp_path / "scores"),
           "GPU_REF": str(tmp_path), "MODEL_DIR": str(tmp_path), "RENDER": str(tmp_path), "FAKE_HANG": "GPU-2",
           "GPU_CHECK_TIMEOUT": "2s", "GPU_CHECK_KILL_AFTER": "2s"}
    env.pop("EXCLUDE_GPUS", None)
    t0 = time.time()
    r = subprocess.run(["bash", str(code / "pod" / "run_multi.sh"), "check"], env=env, capture_output=True, text=True,
                       timeout=120, check=False)
    assert r.returncode == 0 and time.time() - t0 < 30, r.stdout + r.stderr
    assert "GPU 2 (GPU-2): FAIL (exit 124: timed out after 2s)" in r.stdout and "3 GPUs passed" in r.stdout
    for i in (0, 1, 3):
        assert f"GPU {i} (GPU-{i}): PASS" in r.stdout
    # the hung GPU left out (by uuid), and one more by index: only two are checked, both pass
    r = subprocess.run(["bash", str(code / "pod" / "run_multi.sh"), "check"], env={**env, "EXCLUDE_GPUS": "GPU-2,0"},
                       capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0 and "2 GPUs passed" in r.stdout and "GPU 2" not in r.stdout and "GPU 0" not in r.stdout


def test_merged_ok_checks_argmax_and_tok_files(tmp_path):
    m = tmp_path / "merged"
    m.mkdir()
    n, L, V, K = 5, 3, 4, 2
    lengths = np.array([3, 1, 4, 1, 5])
    idx = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.save(m / "stats.npy", np.zeros((n, L, V, 4), np.float32))
    np.save(m / "done.npy", np.ones(3, bool))
    (m / "meta.json").write_text("{}")
    (m / "verify.json").write_text(json.dumps({"ok": True}))
    assert run_check("merged-ok", m).returncode == 0  # a run without argmax / per-token files (older score.py)
    shards = tmp_path / "s"
    (shards / "shard_0").mkdir(parents=True)
    np.save(shards / "shard_0" / "argmax.npy", np.zeros(1))
    r = run_check("merged-ok", m, "--shards", shards, "--n", 1)
    assert r.returncode == 1 and "argmax.npy is in the shard directories" in r.stdout
    np.save(m / "argmax.npy", np.zeros((n, L, V, 1), np.int32))
    r = run_check("merged-ok", m, "--shards", shards, "--n", 1)
    assert r.returncode == 1 and "argmax.npy shape" in r.stdout
    np.save(m / "argmax.npy", np.zeros((n, L, V, 2), np.int32))
    np.save(m / "tok_index.npy", idx)
    r = run_check("merged-ok", m)
    assert r.returncode == 1 and "per-token files incomplete" in r.stdout
    np.save(m / "tok_layers.npy", np.array([1, 2], np.int32))
    np.save(m / "tok_cos.npy", np.zeros((idx[-1], K, V), np.float16))
    np.save(m / "tok_norm.npy", np.zeros((idx[-1] - 1, K), np.float16))
    r = run_check("merged-ok", m)
    assert r.returncode == 1 and "tok_norm.npy shape" in r.stdout
    np.save(m / "tok_norm.npy", np.zeros((idx[-1], K), np.float16))
    r = run_check("merged-ok", m, "--shards", shards, "--n", 1)
    assert r.returncode == 0 and "with argmax.npy, tok_index.npy" in r.stdout, r.stdout
    assert run_check("merged-size", shards / "shard_0").stdout.strip() == "1"


FAKE_SCORE_PY = """#!/usr/bin/env bash
# fake python for run_multi.sh reuse-check: score.py --reuse-check prints a verdict and writes reuse_check.json
[ "$1" = score.py ] || exit 9
echo "$CUDA_VISIBLE_DEVICES $*" >> "$FAKE_DIR/score_calls"
out=""; while [ $# -gt 0 ]; do [ "$1" = --out ] && out=$2; shift; done
[[ " $FAKE_HANG " == *" $CUDA_VISIBLE_DEVICES "* ]] && sleep 60
if [[ " $FAKE_BAD " == *" $CUDA_VISIBLE_DEVICES "* ]]; then
    echo "REUSE CHECK FAILED: tree 12 layer 40 max_cos rel err 0.3 > 0.02"
    echo '{"ok": false}' > "$out/reuse_check.json"; exit 1
fi
echo "REUSE CHECK OK (3 trees)"; echo '{"ok": true}' > "$out/reuse_check.json"; exit 0
"""


def test_run_multi_reuse_check(tmp_path):
    """The real run_multi.sh reuse-check: one score.py --reuse-check per shard at once, each on its shard's GPU (or a
    free passing one), at the production chunk; a failed or hung shard fails the check; outputs untouched."""
    code = tmp_path / "code"
    (code / "pod").mkdir(parents=True)
    shutil.copy2(ROOT / "pod" / "run_multi.sh", code / "pod" / "run_multi.sh")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    write_exec(bin_ / "nvidia-smi", """#!/usr/bin/env bash
for i in 0 1 2 3; do echo "$i, GPU-$i, 97887"; done
""")
    write_exec(bin_ / "timeout", PY_TIMEOUT)
    py = tmp_path / "fakepy"
    write_exec(py, FAKE_SCORE_PY)
    sh = tmp_path / "scores"
    (sh / "gpu_check").mkdir(parents=True)
    for i in range(4):  # GPUs 0, 1, 3 passed; shards 0-2 ran on GPUs 3, 0, 1
        (sh / "gpu_check" / f"gpu_{i}.exit").write_text("1\n" if i == 2 else "0\n")
        (sh / "gpu_check" / f"gpu_{i}.uuid").write_text(f"GPU-{i}\n")
    (sh / "plan.env").write_text("N_SHARDS=3\n")
    for i, g in enumerate((3, 0, 1)):
        (sh / f"shard_{i}").mkdir()
        (sh / f"shard_{i}.gpu").write_text(f"{g}\n")
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "PY": str(py), "SHARDS": str(sh),
           "FAKE_DIR": str(tmp_path), "RENDER": "/r", "PROBES": "/p", "MODEL_DIR": "/m", "TOK_LAYERS": "8,16",
           "REUSE_CHECK_TIMEOUT": "3s", "GPU_CHECK_KILL_AFTER": "2s", "FAKE_BAD": "", "FAKE_HANG": ""}
    for k in ("CHUNK", "EXCLUDE_GPUS", "N_SHARDS"):
        env.pop(k, None)

    def run(*args, **extra):
        return subprocess.run(["bash", str(code / "pod" / "run_multi.sh"), "reuse-check", *args], env={**env, **extra},
                              capture_output=True, text=True, timeout=120, check=False)

    t0 = time.time()
    r = run()
    assert r.returncode == 0 and "3/3 shards: REUSE CHECK OK" in r.stdout, r.stdout + r.stderr
    calls = sorted((tmp_path / "score_calls").read_text().splitlines())
    assert len(calls) == 3 and time.time() - t0 < 20
    for i, g in enumerate((3, 0, 1)):
        c = next(c for c in calls if f"--out {sh}/shard_{i} " in c)
        assert c.startswith(f"GPU-{g} score.py ") and f"--shard {i} --n-shards 3" in c
        assert "--chunk 8192" in c and "--tok-layers 8,16" in c and c.endswith("--reuse-check 3")
        assert f"shard {i} (GPU {g}): REUSE CHECK OK (3 trees)" in r.stdout
    assert (sh / "shard_1" / "reuse_check.json").exists() and (sh / "reuse_check" / "shard_1.log").exists()
    # one shard's check fails, another hangs (killed by REUSE_CHECK_TIMEOUT): the check fails, naming both
    r = run("2", FAKE_BAD="GPU-0", FAKE_HANG="GPU-1", CHUNK="4096")
    assert r.returncode == 1 and "1/3 shards: REUSE CHECK FAILED" in r.stdout, r.stdout + r.stderr
    assert "shard 1 (GPU 0): REUSE CHECK FAILED: tree 12 layer 40" in r.stdout
    assert "shard 2 (GPU 1): REUSE CHECK FAILED: no verdict line (exit 124: timed out after 3s)" in r.stdout
    assert "--chunk 4096" in (tmp_path / "score_calls").read_text().splitlines()[-1]
    # a shard GPU that no longer passes: the next free passing GPU; none left: refused
    (sh / "gpu_check" / "gpu_3.exit").write_text("1\n")
    r = run()
    assert r.returncode == 1 and "no free GPU that passed gpu_check" in r.stderr
    r = run("x")
    assert r.returncode == 1 and "positive number" in r.stderr


def test_launch_start_then_finish(world):
    out = world.script("launch.sh", "root@fakepod", "start", "--finish", "--no-drive", "--no-steer", PULL_STREAMS="2",
                       PULL_BIG_MB="0")
    assert "now waiting for DONE" in out and "SAFE TO TERMINATE THE POD: results, logs and the merged scores" in out
    assert "WITHOUT THE STEERING RESULTS (--no-steer)" in out
    out = world.script("launch.sh", "root@fakepod", "start", "--bogus", ok=False)
    assert "unexpected arguments after start" in out
