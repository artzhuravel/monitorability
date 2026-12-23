"""prepare.sh, launch.sh and pod/run.sh against stub tools (no GPU, no network, no pod): the stage manifest survives
launch.sh's filtered upload, configs.json keeps its bytes when the rules do not change, and a redone subsets stage
keeps the scores unless the directions changed. Run: probe_eval/.venv/bin/python -m pytest scaling/tests."""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not (shutil.which("bash") and shutil.which("rsync")), reason="needs bash and rsync")


def put(path, text, mode=0o644):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)
    return path


def python_wrapper(path):  # a venv python: "import torch, fla" passes, the rest runs this interpreter
    put(path, f'#!/bin/sh\ncase "$*" in *"torch, fla"*) exit 0 ;; esac\nexec "{sys.executable}" "$@"\n', 0o755)


def bash(script, *args, env=None, cwd=None):
    return subprocess.run(["bash", str(script), *args], env={**os.environ, **(env or {})}, cwd=cwd,
                          capture_output=True, text=True, timeout=300)


SHA = "sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()\narg = lambda k: sys.argv[sys.argv.index(k) + 1]\n"
RENDER_STUB = "import hashlib, json, os, sys\n" + SHA + """
traces, split, out = sys.argv[1:4]
os.makedirs(out)
for f in ("tokens.npy", "sequences.jsonl", "passages.jsonl"):
    open(f"{out}/{f}", "w").write("x\\n")
json.dump({"traces": traces, "traces_bytes": os.path.getsize(traces), "only": arg("--only"), "limit": None,
           "split_passages_sha256": sha(f"{split}/passages.jsonl"), "split_json_sha256": sha(f"{split}/split.json"),
           "n_rollouts": 2, "n_sequences": 2, "n_passages": 4, "passages_by_channel": {"b/tool_calls": 1, "b/cot": 3}},
          open(f"{out}/meta.json", "w"))
print("rendered")
"""
CONFIGS_STUB = "import hashlib, json, os, random, sys\n" + SHA + """
r, s, pm, sp, rep = map(arg, ("--render", "--scores", "--probes-meta", "--split", "--selection-report"))
rule = os.environ.get("STUB_RULE", "r1")
json.dump({"rules": [{"name": rule}], "mixture_rule": rule, "bases": ["b"], "layers": [10],
           "inputs": {"render": r, "scores": s, "probes_meta": pm, "split": sp, "selection_report": rep,
                      "sha256": {"split_passages": sha(f"{sp}/passages.jsonl"), "render_passages": sha(f"{r}/passages.jsonl"),
                                 "probes_meta": sha(pm), "selection_report": sha(rep),
                                 "probes_npy": sha(os.path.dirname(pm) + "/probes.npy")}},
           "seconds": random.random()}, open(arg("--out"), "w"))
"""


@pytest.fixture
def laptop(tmp_path):
    root, data = tmp_path / "repo", tmp_path / "data"
    for f in ("scaling/prepare.sh", "scaling/launch.sh", "scaling/pod/run.sh", "probe_eval/pod/remote.sh"):
        put(root / f, (REPO / f).read_text(), 0o755)
    put(root / "harvest/subsets.py", "# stub\n")
    put(root / "probe_eval/render.py", RENDER_STUB)
    put(root / "probe_eval/scaling.py", CONFIGS_STUB)
    put(root / "probe_eval/select_probe.py", "# stub\n")
    put(root / "probe_eval/score.py", 'print("plan: 1.0M tokens, 1.0e15 FLOPs, 0.0 h@150")\n')
    python_wrapper(root / "probe_eval/.venv/bin/python")
    put(data / "traces.jsonl.zst", "traces\n")
    put(data / "split/split.json", json.dumps({"benchmarks": {"b": {"evaluation": ["t1", "t2"]}}}))
    put(data / "split/passages.jsonl", "p\n")
    put(data / "render-v1/meta.json", "{}")
    put(data / "render-v1/passages.jsonl", "p1\n")
    put(data / "scores-v1/meta.json", "{}")
    put(data / "report.json", "{}")
    put(data / "probes/probes.npy", "npy")
    put(data / "probes/meta.json", "{}")
    env = {"TRACES": str(data / "traces.jsonl.zst"), "SPLIT_DIR": str(data / "split"),
           "RENDER_V1": str(data / "render-v1"), "SCORES_V1": str(data / "scores-v1"),
           "SELECTION_REPORT": str(data / "report.json"), "PROBES_DIR": str(data / "probes"),
           "RENDER_DIR": str(data / "render-scaling"), "PREP": str(data / "prep")}
    return root, data, env


def test_manifest_survives_the_filtered_upload(laptop, tmp_path):
    root, data, env = laptop
    r = bash(root / "scaling/prepare.sh", env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    stage = data / "prep/stage"
    # Finder and Claude sessions leave these in the data dirs and the stage; launch.sh's upload drops them
    for junk in ("split/.DS_Store", "probes/.claude/settings.json", "render-scaling/.DS_Store",
                 "render-scaling/__pycache__/x.pyc", "prep/stage/harvest/.DS_Store", "prep/stage/.DS_Store"):
        put(data / junk, "junk\n")
    r = bash(root / "scaling/prepare.sh", env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    manifest = (stage / "inputs.sha256").read_text()
    assert "split-v2/passages.jsonl" in manifest and "render-scaling/meta.json" in manifest
    assert not any(j in manifest for j in (".DS_Store", ".claude", "__pycache__"))

    pod = tmp_path / "pod"
    upload = f'''set -e
{(root / "scaling/launch.sh").read_text().split("EXCL=(", 1)[1].split(")", 1)[0].join(("EXCL=(", ")"))}
rsync -a --delete "${{EXCL[@]}}" "$1/" "$2/"
cd "$2"
if command -v sha256sum >/dev/null; then sha256sum -c --quiet inputs.sha256; else shasum -a 256 -c --quiet inputs.sha256; fi
'''
    r = bash(put(tmp_path / "upload.sh", upload), str(stage), str(pod))
    assert r.returncode == 0, r.stdout + r.stderr

    # launch.sh's local checks pass with the junk in place (and it stops at ssh)
    r = bash(root / "scaling/launch.sh", "root@127.0.0.1", "start", env={**env, "SSH_BIN": "false"})
    assert "current with the repo" in r.stdout and "ssh to" in r.stderr, r.stdout + r.stderr


def test_configs_keep_their_bytes_when_the_rules_do_not_change(laptop):
    root, data, env = laptop
    assert bash(root / "scaling/prepare.sh", env=env).returncode == 0
    configs, staged = data / "prep/configs.json", data / "prep/stage/configs.json"
    before = configs.read_bytes()
    with open(root / "probe_eval/scaling.py", "a") as f:  # an edit that does not change the rules
        f.write("# analyze-only fix\n")
    r = bash(root / "scaling/prepare.sh", env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "scaling.py or select_probe.py changed" in r.stdout and "kept" in r.stdout
    assert configs.read_bytes() == before and staged.read_bytes() == before
    assert "current" in bash(root / "scaling/prepare.sh", env=env).stdout.split("scoring rules", 1)[1].splitlines()[1]

    with open(root / "probe_eval/scaling.py", "a") as f:
        f.write("# another rule\n")
    r = bash(root / "scaling/prepare.sh", env={**env, "STUB_RULE": "r2"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "kept" not in r.stdout and json.loads(staged.read_text())["mixture_rule"] == "r2"


SUBSETS_STUB = "import hashlib, json, os, sys\nimport numpy as np\n" + SHA + """
out, cfg = arg("--out"), arg("--configs")
os.makedirs(out)
scale = float(os.environ.get("STUB_SCALE", "1"))
np.save(f"{out}/probes.npy", np.full((2, 1, 1, 4), scale, np.float32))
json.dump({"probes": ["d0", "d1"], "layers": [10], "parts": ["dir"], "rules": json.load(open(cfg))["rules"],
           "configs_sha256": sha(cfg), "reference_check": {"ok": True, "bases": [{"cos": 1 - (scale - 1) ** 2}]}},
          open(f"{out}/meta.json", "w"))
json.dump({"directions": []}, open(f"{out}/synthetic.json", "w"))
open(f"{out}/synthetic.csv", "w").write("rule\\n")
"""
SCORE_STUB = "import hashlib, json, os, sys\nimport numpy as np\n" + SHA + """
out, probes = arg("--out"), arg("--probes")
ps = sha(f"{probes}/probes.npy") + sha(f"{probes}/meta.json")
if os.path.exists(f"{out}/meta.json") and json.load(open(f"{out}/meta.json"))["probes_sha256"] != ps:
    sys.exit("refusing to resume: other probes")  # as score.py
os.makedirs(out, exist_ok=True)
np.save(f"{out}/done.npy", np.ones(3, bool))
json.dump({"ok": True}, open(f"{out}/verify.json", "w"))
json.dump({"probes_sha256": ps}, open(f"{out}/meta.json", "w"))
print("3/3 sequences, 100 tok/s")
"""
SCALING_STUB = """import json, os, sys
out = sys.argv[sys.argv.index("--out") + 1]
os.makedirs(out)
json.dump({}, open(f"{out}/report.json" if sys.argv[1] == "analyze" else f"{out}/compact.json", "w"))
"""


def test_redone_subsets_keep_the_scores_unless_the_directions_change(tmp_path):
    inp, ws, bin_ = tmp_path / "in", tmp_path / "ws", tmp_path / "bin"
    put(inp / "scaling/pod/run.sh", (REPO / "scaling/pod/run.sh").read_text(), 0o755)
    for d in ("harvest", "probe_eval"):
        python_wrapper(inp / d / ".venv/bin/python")
    put(inp / "harvest/subsets.py", SUBSETS_STUB)
    put(inp / "probe_eval/score.py", SCORE_STUB)
    put(inp / "probe_eval/scaling.py", SCALING_STUB)
    put(inp / "render-scaling/meta.json", json.dumps({"n_passages": 4, "passages_by_channel": {"b/tool_calls": 1}}))
    put(inp / "inputs.sha256", "")
    put(bin_ / "nvidia-smi", "#!/bin/sh\necho 0, stub\n", 0o755)
    configs = inp / "configs.json"
    configs.write_text(json.dumps({"rules": [{"name": "r1"}], "seconds": 815.9}))
    pl = ws / "scaling-pipeline"
    for s in ("setup", "extract"):  # no GPU here: the first two stages are taken as done
        put(pl / f"{s}.ok", f"stage={s}\n")
    (ws / "acts").mkdir()
    env = {"WS": str(ws), "PATH": f"{bin_}:{os.environ['PATH']}"}
    out = ws / "scaling-out"

    def run(**more):
        r = bash(inp / "scaling/pod/run.sh", env={**env, **more})
        assert r.returncode == 0 and (pl / "DONE").exists(), r.stdout + r.stderr + (pl / "pipeline.log").read_text()
        return r

    run()
    put(out / "scores-scaling/sentinel", "hours of A100 scoring\n")
    meta = (out / "probes-scaling/meta.json").read_bytes()

    # configs.json regenerated with the same rules (only its "seconds" differ): directions and scores stay
    configs.write_text(json.dumps({"rules": [{"name": "r1"}], "seconds": 799.0}))
    run(FROM_STAGE="subsets")
    assert (out / "scores-scaling/sentinel").exists()
    assert (out / "probes-scaling/meta.json").read_bytes() == meta
    assert "kept" in (pl / "WARNINGS").read_text()

    # the same directions up to float noise (subsets.py on CUDA): the earlier directory and scores stay
    run(FROM_STAGE="subsets", STUB_SCALE="1.000002")
    assert (out / "scores-scaling/sentinel").exists()
    assert (out / "probes-scaling/meta.json").read_bytes() == meta
    assert float(np.load(out / "probes-scaling/probes.npy").max()) == 1.0

    # other directions: the old scores go
    run(FROM_STAGE="subsets", STUB_SCALE="2")
    assert not (out / "scores-scaling/sentinel").exists()
    assert json.loads((out / "probes-scaling/meta.json").read_text())["configs_sha256"] == hashlib.sha256(
        configs.read_bytes()).hexdigest()
    assert "the directions changed" in (pl / "WARNINGS").read_text()
    assert hashlib.sha256((out / "probes-scaling/probes.npy").read_bytes()).hexdigest() in (
        out / "MANIFEST.sha256").read_text()
