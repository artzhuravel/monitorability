"""pod/run_steer.sh while the probe pipeline is FAILED: by default it keeps waiting (RUNNING stays, so the pod never
looks safe to terminate) and starts once a relaunched pipeline writes DONE; STEER_ON_FAILED=stop gives up."""

import os
import pathlib
import subprocess
import time

CODE = pathlib.Path(__file__).resolve().parents[1]


def start(tmp_path, **env):
    ws = tmp_path / "ws"
    (ws / "pipeline").mkdir(parents=True, exist_ok=True)
    (ws / "scores").mkdir(exist_ok=True)
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    (b / "pgrep").write_text("#!/bin/sh\nexit 1\n")  # no score.py here (the pod's real ones must not count)
    (b / "pgrep").chmod(0o755)
    e = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "WS": str(ws), "STEER_OUT": str(ws / "steer-out"),
         "POLL_SECONDS": "1", "PY": "/nonexistent/python", **env}
    log = open(tmp_path / "run.log", "w")
    p = subprocess.Popen(["bash", str(CODE / "pod" / "run_steer.sh")], env=e, stdout=log, stderr=subprocess.STDOUT)
    return p, ws, tmp_path / "run.log"


def wait_for(cond, timeout=20):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(0.2)
    return False


def test_keeps_waiting_through_a_pipeline_failure(tmp_path):
    p, ws, log = start(tmp_path)
    try:
        (ws / "pipeline" / "FAILED").write_text("pipeline FAILED at stage smoke: boom\n")
        assert wait_for(lambda: "still waiting" in log.read_text()), log.read_text()
        time.sleep(2.5)
        assert p.poll() is None, log.read_text()  # still alive
        out = ws / "steer-out"
        assert (out / "RUNNING").exists() and not (out / "FAILED").exists()
        assert log.read_text().count("still waiting") == 1  # said once per distinct FAILED
        # the pipeline is relaunched (FAILED renamed), then finishes
        (ws / "pipeline" / "FAILED").rename(ws / "pipeline" / "FAILED.1")
        (ws / "pipeline" / "DONE").write_text("DONE\n")
        assert wait_for(lambda: p.poll() is not None), log.read_text()
        text = log.read_text()
        assert "probe pipeline done; starting the steering run" in text
        assert "no python at /nonexistent/python" in text  # went on to the inputs (and stops there in this test)
    finally:
        p.kill()
        p.wait()


def test_stop_mode_gives_up(tmp_path):
    p, ws, log = start(tmp_path, STEER_ON_FAILED="stop")
    try:
        (ws / "pipeline" / "FAILED").write_text("pipeline FAILED at stage smoke: boom\n")
        assert wait_for(lambda: p.poll() is not None), log.read_text()
        assert p.returncode == 1 and (ws / "steer-out" / "FAILED").exists()
        assert not (ws / "steer-out" / "RUNNING").exists()
    finally:
        p.kill()
        p.wait()
