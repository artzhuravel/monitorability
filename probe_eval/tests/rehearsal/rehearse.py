"""Local dress rehearsal of the one-command 4-GPU flow: the real launch.sh / pipeline.sh / setup.sh / run_multi.sh /
gpu_check.py / score.py / merge_shards.py / select_probe.py / compare_monitor.py / finish.sh / pull.py, against fake
pods on this Mac (tests/rehearsal/fakes.py), with a tiny model of the real architecture on 6 real rollouts
(tests/rehearsal/make_inputs.py) and the real DeepSeek monitor labels. Nothing touches ~/data (read only) or the
real Google Drive folder. Needs tmux; run outside a sandbox that forbids unix sockets (tmux's).
It last passed before finish.sh gained the steering step (4b); its finish.sh calls pass no --no-steer and the fake
pods have no steer-out/, so as written finish ends "NOT safe". tests/test_pod_pipeline.py covers step 4b.

    .venv/bin/python tests/rehearsal/rehearse.py [--root DIR] [--only clean|faulty]   # ~25 min on a laptop CPU

clean   the user's sequence on a healthy 4-GPU pod: launch.sh -> (launch again: refused while running) -> status
        until DONE (the smoke stage's prefix-reuse check, score.py --reuse-check on every shard, says OK) ->
        finish.sh (pull of stats, close, argmax and the per-token tok_* files, the latter last; verify, monitor
        comparison, copy to a fake Drive folder with a space in its path, without the scores) -> SAFE TO TERMINATE;
        then idempotence: launch again (refused: DONE), FORCE=1 (no-op), finish again (nothing pulled).
faulty  GPU 2 computes wrong values (perturbed weights), GPU 3 hangs, the model download breaks once:
        1. launch.sh start --finish: setup retried; GPU 3 killed by the per-GPU timeout, GPU 2 fails the reference
           gates -> 2 of 4 < 3 -> FAILED at gpu_check; finish --wait exits 2;
        2. EXCLUDE_GPUS=3 launch.sh start --finish: resumes at gpu_check (setup not rerun), 2 of 3 pass -> 2 shards,
           WARNINGS; mid full run the pipeline's tmux session is killed: the shard keeps running, finish --wait
           exits 3;
        3. launch.sh start --finish again: the new pipeline waits for the running shard instead of starting another;
           the shard is then killed (-9) and restarted by the pipeline, resumes, DONE WITH WARNINGS; finish refuses to
           write over the clean run's *-v1 (TAG guard);
        4. TAG=v2 finish.sh --drive-scores (DRIVE_VERIFY_SCORES=1): SAFE, the per-token files on Drive too; its merged
           scores (2 shards, chunk 128) equal the clean run's (4 shards, chunk 8192) to bf16 precision: stats and
           tok_cos / tok_norm; argmax agreement is reported.
"""

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

import numpy as np

CODE = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE / "tests" / "rehearsal"))

import fakes  # noqa: E402

LOG = []


def say(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.append(line)


class Step:
    def __init__(self, root):
        self.root = root
        self.timings = []

    def run(self, name, args, env, expect_rc=0, timeout=3600, background=False):
        out = self.root / "out" / f"{len(self.timings):02d}-{name}.out"
        out.parent.mkdir(exist_ok=True)
        say(f"$ {' '.join(args)}  [{name}]")
        t0 = time.time()
        f = open(out, "w")
        p = subprocess.Popen(args, cwd=CODE, env=env, stdout=f, stderr=subprocess.STDOUT, text=True)
        if background:
            return p, out, t0, name, expect_rc
        return self.finish((p, out, t0, name, expect_rc), timeout)

    def finish(self, bg, timeout=3600):
        p, out, t0, name, expect_rc = bg
        rc = p.wait(timeout=timeout)
        dt = time.time() - t0
        text = out.read_text()
        self.timings.append((name, rc, dt))
        say(f"  -> rc {rc} in {dt:.0f}s (output {out})")
        if expect_rc is not None and rc != expect_rc:
            print(text[-6000:])
            raise SystemExit(f"step {name}: rc {rc}, expected {expect_rc}")
        return text


def check(cond, what):
    if not cond:
        raise SystemExit(f"CHECK FAILED: {what}")
    say(f"  ok: {what}")


def wait_for(cond, what, timeout=1800, every=1.0):
    t0 = time.time()
    while not cond():
        if time.time() - t0 > timeout:
            raise SystemExit(f"timed out waiting for: {what}")
        time.sleep(every)
    say(f"  reached: {what} (after {time.time() - t0:.0f}s)")


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def base_env(root):
    env = {k: v for k, v in os.environ.items()
           if k not in ("CHUNK", "CHECK_MODE", "CHECK_ARGS", "MIN_GPUS", "EXCLUDE_GPUS", "SMOKE_LIMIT", "MAX_RESTARTS",
                        "STALL_MINUTES", "POLL_SECONDS", "STATUS_EVERY", "COST_PER_HOUR", "SETUP_TIMEOUT_MIN",
                        "SETUP_RETRY_SLEEP", "CHECK_TIMEOUT_MIN", "TAG", "FORCE", "SSH_OPTS", "PORT", "WS")}
    i = root / "inputs"
    env.update(SSH_BIN=str(root / "bin" / "ssh"), RENDER_DIR=str(i / "render"), PROBES_DIR=str(i / "probes"),
               GPUREF_DIR=str(i / "gpu-ref"), SPLIT_DIR=str(i / "split"), PINS=str(i / "inputs.sha256"),
               LOCAL=str(root / "laptop" / "probe-eval"), DRIVE=str(root / "GoogleDrive" / "My Drive" / "monitorability"),
               MIN_RAM_GB="0", NOTIFY="0", WAIT_POLL="10", PULL_BIG_MB="1", RSYNC_RETRY_SLEEP="1",
               # forwarded to the pipeline (launch.sh FORWARD): gpu_check on the CPU with one ~14k-token long
               # sequence instead of 32k/128k/max (all three pass too, ~7 min per GPU on this CPU), fast polling
               CHECK_ARGS="--device cpu --long-lengths 16384", POLL_SECONDS="3", STATUS_EVERY="15",
               SETUP_RETRY_SLEEP="5 5")
    return env


def clean(st, root):
    pod = fakes.make_pod(root, "clean", root / "inputs")
    ws = pod / "workspace"
    target = "ssh -p 22022 root@fakepod-clean"
    env = {**base_env(root), "WS": str(ws)}
    t_start = time.time()
    out = st.run("launch", ["pod/launch.sh", target], env)
    check("started in tmux session 'probe'" in out, "launch started the pipeline in tmux")
    out = st.run("launch-again-running", ["pod/launch.sh", target], env, expect_rc=1)
    check("already running" in out, "a second launch is refused while the pipeline runs")
    out = st.run("status-running", ["pod/launch.sh", target, "status"], env)
    check("pipeline: RUNNING" in out, "status shows RUNNING")
    wait_for(lambda: (ws / "pipeline" / "DONE").exists() or (ws / "pipeline" / "FAILED").exists(), "DONE or FAILED")
    t_done = time.time()
    check((ws / "pipeline" / "DONE").exists(), "pipeline DONE (no FAILED)")
    check(not (ws / "pipeline" / "WARNINGS").exists(), "no warnings")
    check(re.match(r"OK \(\d+ trees on 4 shards", (ws / "pipeline" / "reuse_check.txt").read_text()) is not None,
          "the smoke stage's prefix-reuse check passed on all 4 shards")
    check("reuse check OK" in (ws / "pipeline" / "DONE").read_text().splitlines()[0], "DONE header: reuse check OK")
    rc = [json.loads((ws / "scores" / f"shard_{i}" / "reuse_check.json").read_text()) for i in range(4)]
    check(all(r["ok"] for r in rc), f"reuse_check.json ok on every shard ({sum(len(r['trees']) for r in rc)} trees)")
    out = st.run("status-done", ["pod/launch.sh", target, "status"], env)
    check("DONE: DONE at" in out, "status shows DONE")
    out = st.run("finish", ["pod/finish.sh", target], env)
    t_safe = time.time()
    check("SAFE TO TERMINATE THE POD: results, logs and the merged scores" in out, "finish: SAFE TO TERMINATE")
    loc = root / "laptop" / "probe-eval"
    for f in ("selection-v1/report.md", "selection-v1/monitor_comparison.md", "selection-v1/monitor_comparison.json",
              "selection-v1/candidate_scores.npz", "scores-v1/stats.npy", "scores-v1/verify.json",
              "scores-v1/argmax.npy", "scores-v1/tok_index.npy", "scores-v1/tok_layers.npy", "scores-v1/tok_cos.npy",
              "scores-v1/tok_norm.npy", "pod-run-v1/run-meta/scores/shard_0/reuse_check.json",
              "pod-run-v1/pipeline/MANIFEST.sha256", "pod-run-v1/run-meta/scores/gpu_check/gpu_3.json"):
        check((loc / f).is_file(), f"laptop has {f}")
    check(not list((loc / "pod-run-v1").rglob("*.npz")), "no gpu_check activation dumps pulled")
    check(not list((ws / "scores" / "gpu_check").glob("*.npz")), "passing GPUs' activation dumps deleted on the pod")
    for f in ("stats.npy", "argmax.npy", "tok_cos.npy", "tok_norm.npy"):
        check(np.array_equal(np.load(loc / "scores-v1" / f), np.load(ws / "scores" / "merged" / f)),
              f"laptop {f} equals the pod's")
    check(json.loads((loc / "selection-v1" / "report.json").read_text())["provenance"]["verified"],
          "select_probe.py: scores verified and scored with these probes")
    drv = root / "GoogleDrive" / "My Drive" / "monitorability" / "probe-eval"
    check((drv / "selection-v1" / "monitor_comparison.md").is_file() and (drv / "pod-run-v1" / "run-meta").is_dir()
          and not (drv / "scores-v1").exists(), "fake Drive has selection-v1 and pod-run-v1 (not the scores)")
    check(" tail -c " in (root / "ssh.log").read_text(), "stats.npy came over pull.py streams")
    order = [m.group(1).rsplit("/", 1)[1] for m in re.finditer(r"tail -c \+1 (\S+)", (root / "ssh.log").read_text())]
    tok = [i for i, f in enumerate(order) if f.startswith("tok_")]
    other = [i for i, f in enumerate(order) if not f.startswith("tok_")]
    check(tok and other and min(tok) > max(other), f"the per-token files were pulled after the others ({order})")
    mc = json.loads((loc / "selection-v1" / "monitor_comparison.json").read_text())
    check(set(mc["sets"]) == {"swebench", "deepswe", "impossiblebench"}, "monitor comparison covers all 3 eval sets")

    # idempotence
    out = st.run("launch-after-done", ["pod/launch.sh", target], env, expect_rc=1)
    check("already DONE" in out, "launch on a DONE pod is refused")
    out = st.run("launch-force", ["pod/launch.sh", target], {**env, "FORCE": "1"})
    check("already DONE" in out or "started in" in out, "FORCE=1 launch is a no-op start")
    time.sleep(3)
    check("already DONE" in (ws / "pipeline" / "pipeline.log").read_text().splitlines()[-1], "pipeline said already DONE")
    n_ssh = len((root / "ssh.log").read_text().splitlines())
    out = st.run("finish-again", ["pod/finish.sh", target], env)
    new = (root / "ssh.log").read_text().splitlines()[n_ssh:]
    check("nothing to pull" in out and "SAFE TO TERMINATE" in out, "finish rerun: nothing pulled, SAFE")
    check(not any(" tail -c " in ln or "scores/merged" in ln and "--sender" in ln for ln in new),
          "finish rerun opened no pull stream and no rsync of scores/merged")
    timings = (ws / "pipeline" / "timings.tsv").read_text()
    say("clean pod stage timings:\n" + timings)
    return {"launch_to_done_s": round(t_done - t_start), "done_to_safe_s": round(t_safe - t_done), "timings": timings}


def faulty(st, root):
    pod = fakes.make_pod(root, "faulty", root / "inputs")
    ws = pod / "workspace"
    (pod / "fake" / "broken_gpus").write_text(fakes.uuid(2) + "\n")
    (pod / "fake" / "hung_gpus").write_text(fakes.uuid(3) + "\n")
    (pod / "fake" / "hf_fail_once").write_text("")
    target = "root@fakepod-faulty:22022"
    env = {**base_env(root), "WS": str(ws), "SMOKE_LIMIT": "1", "CHUNK": "128", "WAIT_POLL": "3"}
    P = ws / "pipeline"

    # 1. two GPUs bad: FAILED at gpu_check, finish --wait exits 2
    # (CHECK_TIMEOUT_MIN=3: long enough for a healthy CPU "GPU" check under 4-way load, so GPU 3 is the only one killed)
    out = st.run("faulty-1-start-finish", ["pod/launch.sh", target, "start", "--finish"],
                 {**env, "CHECK_TIMEOUT_MIN": "3"}, expect_rc=2)
    check("FAILED" in out and "fix the cause" in out, "finish --wait reports FAILED and exits 2")
    check("attempts=2" in (P / "setup.ok").read_text(), "setup retried once after the download broke")
    failed = (P / "FAILED").read_text()
    check("2 of 4 GPUs passed gpu_check (need 3, MIN_GPUS=auto)" in failed, "FAILED: 2 of 4 GPUs passed")
    gc = (P / "gpu_check.out").read_text()
    check("GPU 3 (" in gc and "FAIL (exit 124: timed out after 3m)" in gc, "GPU 3 killed by the per-GPU timeout")
    check(re.search(r"GPU 2 \(.*\): FAIL \(exit 1\)", gc) is not None, "GPU 2 failed the reference gates (exit 1)")
    check("FAIL at layers" in (ws / "scores" / "gpu_check" / "gpu_2.log").read_text(), "GPU 2's log names the layers")
    npz = sorted(f.name for f in (ws / "scores" / "gpu_check").glob("*.npz"))
    check(npz and all(n.startswith(("gpu_2.", "gpu_3.")) for n in npz), f"only failed GPUs' dumps kept ({npz})")

    # 2. EXCLUDE_GPUS=3: resumes at gpu_check; the pipeline is killed mid full run; finish --wait exits 3
    env2 = {**env, "EXCLUDE_GPUS": "3"}
    bg = st.run("faulty-2-exclude", ["pod/launch.sh", target, "start", "--finish", "--drive-scores"], env2,
                expect_rc=3, background=True)

    found = []

    def shard_in_full():  # a live shard whose full-stage run (no extra args) has sequences to score
        if not ((P / "CURRENT").exists() and (P / "CURRENT").read_text().strip() == "full"):
            return False
        for f in (ws / "scores").glob("shard_*.pid"):
            log = f.with_suffix(".log")
            parts = log.read_text().split("score.py --chunk 128 \n") if log.exists() else []
            m = re.search(r"^(\d+) of \d+ sequences .* to process", parts[-1], re.M) if len(parts) > 1 else None
            if m and int(m.group(1)) > 0 and pid_alive(int(f.read_text())):
                found[:] = [f]
                return True
        return False

    wait_for(shard_in_full, "a shard scoring in the full stage", timeout=2400, every=0.5)
    shard_pid, shard = int(found[0].read_text()), found[0].stem
    subprocess.run([str(root / "bin" / "ssh"), target.split(":")[0], "tmux kill-session -t probe"], check=True)
    say(f"  killed the pipeline's tmux session; {shard} (pid {shard_pid}) keeps running")
    st.finish(bg, timeout=600)
    check(pid_alive(shard_pid), f"{shard} survived the pipeline's death (nohup)")
    check("start --finish --drive-scores (resumes)" in (root / "out").joinpath(sorted(
        f.name for f in (root / "out").glob("*faulty-2-exclude.out"))[-1]).read_text(), "the resume hint keeps --drive-scores")
    check("1 of 3 GPUs FAILED gpu_check" in (P / "WARNINGS").read_text(), "WARNINGS: 1 of 3 GPUs failed")
    check("stage setup: already ok" in (P / "pipeline.log").read_text(), "setup not rerun on resume")
    check((ws / "scores" / "plan.env").read_text().strip() == "N_SHARDS=2", "2 shards")

    # 3. relaunch: waits for the running shard; it is killed and restarted; finish hits the TAG guard
    bg = st.run("faulty-3-relaunch", ["pod/launch.sh", target, "start", "--finish", "--drive-scores"], env2,
                expect_rc=1, background=True)
    wait_for(lambda: "still running from an earlier invocation" in (P / "full.log").read_text(),
             "the new pipeline waits for the running shard", timeout=120, every=0.5)
    if pid_alive(shard_pid):
        os.kill(shard_pid, 9)
        say(f"  kill -9 {shard} (pid {shard_pid})")
        killed = True
    else:
        say(f"  {shard} finished before it could be killed")
        killed = False
    out = st.finish(bg, timeout=2400)
    check((P / "DONE").exists() and "WITH WARNINGS" in (P / "DONE").read_text(), "DONE WITH WARNINGS")
    if killed:
        check("died before finishing: restart 1/2" in (P / "WARNINGS").read_text(), "the killed shard was restarted")
    check("holds another run" in out or "exists from another run" in out, "finish refuses to overwrite the clean *-v1")

    # 4. TAG=v2
    out = st.run("faulty-4-finish-v2", ["pod/finish.sh", target, "--drive-scores"],
                 {**env2, "TAG": "v2", "DRIVE_VERIFY_SCORES": "1"})
    check("SAFE TO TERMINATE THE POD" in out and "scores-v2 hashed too" in out, "TAG=v2 finish: SAFE, Drive scores hashed")
    loc = root / "laptop" / "probe-eval"
    drv = root / "GoogleDrive" / "My Drive" / "monitorability" / "probe-eval"
    check((drv / "scores-v2" / "tok_cos.npy").is_file(), "--drive-scores: the per-token files are on Drive too")
    a, b = np.load(loc / "scores-v1" / "stats.npy"), np.load(loc / "scores-v2" / "stats.npy")
    err = float(np.abs(a - b).max() / np.abs(a).max())
    say(f"  clean (4 shards, chunk 8192) vs faulty (2 shards, chunk 128) stats.npy: max rel diff {err:.2e}")
    check(err < 2e-2, "both runs' merged scores agree to bf16 precision")
    for f in ("tok_cos.npy", "tok_norm.npy"):
        a = np.load(loc / "scores-v1" / f).astype(np.float32)
        b = np.load(loc / "scores-v2" / f).astype(np.float32)
        e = float(np.abs(a - b).max() / np.abs(a).max())
        say(f"  clean vs faulty {f} {a.shape}: max rel diff {e:.2e}")
        check(a.shape == b.shape and e < 2e-2, f"both runs' {f} agree to bf16 precision")
    a, b = np.load(loc / "scores-v1" / "argmax.npy"), np.load(loc / "scores-v2" / "argmax.npy")
    agree = float((a == b).mean())
    say(f"  clean vs faulty argmax.npy: {agree:.4f} of entries identical (the rest near-ties at bf16)")
    check(a.shape == b.shape and (a >= 0).all() and agree > 0.5, "argmax: every entry scored, mostly identical")
    timings = (P / "timings.tsv").read_text()
    say("faulty pod stage timings:\n" + timings)
    return {"timings": timings, "killed_shard": killed, "stats_rel_diff": err, "argmax_agreement": agree}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / "rehearsal")
    ap.add_argument("--only", choices=["clean", "faulty"])
    a = ap.parse_args()
    root = a.root.resolve()
    if not shutil.which("tmux"):
        raise SystemExit("needs tmux")
    if not (root / "inputs" / "inputs.sha256").exists():
        subprocess.run([sys.executable, str(CODE / "tests" / "rehearsal" / "make_inputs.py"), str(root / "inputs")],
                       check=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    (root / "bin").mkdir(parents=True, exist_ok=True)
    fakes.write(root / "bin" / "ssh", fakes.SSH, ROOT=root)
    if a.only != "faulty":
        for d in ("laptop", "GoogleDrive", "out"):
            shutil.rmtree(root / d, ignore_errors=True)
    (root / "GoogleDrive" / "My Drive" / "monitorability").mkdir(parents=True, exist_ok=True)
    (root / "ssh.log").write_text("")
    st = Step(root)
    res = {}
    t0 = time.time()
    if a.only in (None, "clean"):
        res["clean"] = clean(st, root)
    if a.only in (None, "faulty"):
        res["faulty"] = faulty(st, root)
    res["steps"] = [(n, rc, round(dt)) for n, rc, dt in st.timings]
    res["total_s"] = round(time.time() - t0)
    (root / "rehearsal.json").write_text(json.dumps(res, indent=1) + "\n")
    (root / "rehearsal.log").write_text("\n".join(LOG) + "\n")
    say(f"REHEARSAL PASSED in {res['total_s']}s; {root / 'rehearsal.json'}")


if __name__ == "__main__":
    main()
