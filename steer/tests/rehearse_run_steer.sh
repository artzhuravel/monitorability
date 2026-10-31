#!/usr/bin/env bash
# Local dress rehearsal of pod/run_steer.sh on the laptop or the pod's CPU: the tiny random checkpoint, fake probes, a fake
# selection report and pipeline DONE in a scratch $WS, stand-ins for nvidia-smi (3 "GPUs", one of which FAILED the
# pipeline's gpu_check), flock, setsid and pgrep (and, on macOS only, sha256sum and GNU stat). First a run while a "GPU" is busy must refuse
# to start; then the full 7,044-job plan with 3 new tokens per job, killing shard 0 in the middle (SIGKILL to its
# process group) to exercise the restart and resume; then checks DONE, the merge summary (every job exactly once),
# that the failed GPU was not used, the manifest, and that a rerun is a no-op.
#
#     bash tests/rehearse_run_steer.sh [SCRATCH_DIR]
set -euo pipefail
cd "$(dirname "$0")/.."
CODE=$PWD
PY=${PY:-$CODE/../probe_eval/.venv/bin/python}
S=${1:-${TMPDIR:-/tmp}/steer-rehearsal}
rm -rf "$S" && mkdir -p "$S/bin" "$S/ws/pipeline" "$S/ws/selection"
WS=$S/ws

"$PY" - "$WS" <<'EOF'
import json, pathlib, shutil, sys
import torch
sys.path.insert(0, "tests")
import conftest
from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
ws = pathlib.Path(sys.argv[1])
m = ws / "models" / "tiny"; m.mkdir(parents=True)
(m / "config.json").write_text(json.dumps(conftest.tiny_config()))
torch.manual_seed(0)
model = Qwen3_5ForConditionalGeneration(AutoConfig.from_pretrained(m))
model.save_pretrained(m)
for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
    if (conftest.HF_SNAPSHOT / n).exists():
        shutil.copy(conftest.HF_SNAPSHOT / n, m / n)
conftest.fake_probes(ws / "probes")
(ws / "selection" / "report.json").write_text(json.dumps({"candidates": {"swebench_selected": {
    "probe": "p3", "part": "region", "layer": 5, "sim": "cos", "agg": "max", "tokens": "all"}}}))
EOF
echo "DONE (fake)" > "$WS/pipeline/DONE"
printf 'GPU 0 (GPU-fake0): PASS\nGPU 1 (GPU-fake1): FAIL (exit 1), last lines of x:\nGPU 2 (GPU-fake2): PASS\n' \
    > "$WS/pipeline/gpu_check.out"
sha() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi; }
{ echo "$(sha data/problems.jsonl | cut -d' ' -f1)  steer/data/problems.jsonl"
  echo "$(sha "$WS/probes/probes.npy" | cut -d' ' -f1)  probes/probes.npy"
  echo "$(sha "$WS/probes/meta.json" | cut -d' ' -f1)  probes/meta.json"; } > "$S/pins.sha256"

cat > "$S/bin/nvidia-smi" <<'EOF'
#!/bin/sh
case "$*" in
    *"--query-gpu=index,uuid "*) printf '0, GPU-fake0\n1, GPU-fake1\n2, GPU-fake2\n' ;;
    *"--query-compute-apps"*) [ "${FAKE_BUSY:-0}" = 1 ] && printf 'GPU-fake2, 4242\n' ;;
    *"--query-gpu=uuid,memory.used"*) printf 'GPU-fake0, 1\nGPU-fake1, 1\nGPU-fake2, 1\n' ;;
    *) printf '0, 0 %%, 1 MiB\n1, 0 %%, 1 MiB\n2, 0 %%, 1 MiB\n' ;;
esac
exit 0
EOF
printf '#!/bin/sh\nexit 0\n' > "$S/bin/flock"
printf '#!/bin/sh\nexit 1\n' > "$S/bin/pgrep"
printf '#!/usr/bin/env python3\nimport os, sys\nos.setsid()\nos.execvp(sys.argv[1], sys.argv[1:])\n' > "$S/bin/setsid"
# GNU sha256sum and stat -c %Y only where the host lacks them (macOS); on Linux (the pod) the real ones are used
sha256sum --version > /dev/null 2>&1 || printf '#!/bin/sh\nexec shasum -a 256 "$@"\n' > "$S/bin/sha256sum"
stat -c %Y / > /dev/null 2>&1 \
    || printf '#!/bin/sh\nif [ "$1" = "-c" ] && [ "$2" = "%%Y" ]; then exec /usr/bin/stat -f %%m "$3"; fi\nexec /usr/bin/stat "$@"\n' > "$S/bin/stat"
chmod +x "$S/bin/"*

run() {
    PATH="$S/bin:$PATH" FAKE_BUSY=${FAKE_BUSY:-0} WS=$WS PY=$PY MODEL_DIR=$WS/models/tiny STEER_OUT=$WS/steer-out POLL_SECONDS=2 \
    STATUS_EVERY=30 INPUTS_SHA256=$S/pins.sha256 VECTOR_LAYERS=4,6 GPU_CHECK=0 BATCH=64 \
    EXTRA_ARGS="--device cpu --dtype float32 --allow-torch-fallback --honeypot-layer 6 --story-layer 4 --max-new-tokens 3" \
    bash "$CODE/pod/run_steer.sh"
}

# a busy GPU: refuse to start, leave FAILED and no RUNNING marker
if FAKE_BUSY=1 run > "$S/run0.log" 2>&1; then echo "REHEARSAL FAILED: started on a busy GPU"; exit 1; fi
grep -q "GPU 2 (GPU-fake2) is busy: compute processes" "$S/run0.log" \
    || { tail -20 "$S/run0.log"; echo "REHEARSAL FAILED: no busy-GPU refusal"; exit 1; }
[ ! -f "$WS/steer-out/RUNNING" ] && [ -f "$WS/steer-out/FAILED" ] || { echo "REHEARSAL FAILED: markers"; exit 1; }
[ ! -f "$WS/steer-out/state/shard0.pid" ] || { echo "REHEARSAL FAILED: a shard started"; exit 1; }
echo "busy GPU refused"

run > "$S/run1.log" 2>&1 &
runner=$!
# kill shard 0 once it has written a few batches
for _ in $(seq 600); do
    if grep -q "\] batch 3 " "$WS/steer-out/logs/shard0.log" 2>/dev/null; then break; fi
    sleep 1
done
pid=$(cat "$WS/steer-out/state/shard0.pid")
echo "killing shard 0 (group $pid)"
kill -KILL -- "-$pid"
wait "$runner" || { tail -30 "$S/run1.log"; echo "REHEARSAL FAILED: run_steer.sh exited non-zero"; exit 1; }
tail -12 "$S/run1.log"

grep -q "restart 1/2" "$S/run1.log" || { echo "REHEARSAL FAILED: shard 0 was not restarted"; exit 1; }
[ -f "$WS/steer-out/DONE" ] || { echo "REHEARSAL FAILED: no DONE"; exit 1; }
[ ! -f "$WS/steer-out/RUNNING" ] || { echo "REHEARSAL FAILED: RUNNING left after DONE"; exit 1; }
grep -q "GPU 1 (GPU-fake1) excluded: it FAILED gpu_check" "$S/run1.log" \
    || { echo "REHEARSAL FAILED: the gpu_check FAIL GPU was not excluded"; exit 1; }
grep -q "2 shards on GPUs 0 2 (GPU-fake0 GPU-fake2)" "$S/run1.log" || { echo "REHEARSAL FAILED: GPU list"; exit 1; }
grep -q "on GPU 2 GPU-fake2" "$WS/steer-out/logs/shard1.log" || { echo "REHEARSAL FAILED: UUID pinning"; exit 1; }
grep -q "FAILED the probe pipeline's gpu_check" "$WS/steer-out/DONE" || { echo "REHEARSAL FAILED: DONE warnings"; exit 1; }
"$PY" - "$WS/steer-out" <<'EOF'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
s = json.loads((out / "merged" / "summary.json").read_text())
h, st = s["kinds"]["honeypot"], s["kinds"]["story"]
assert (h["records"], h["missing"], st["records"], st["missing"]) == (6596, 0, 448, 0), (h, st)
assert not h["extra"] and not h["conflicts"]
v = json.loads((out / "vectors" / "vectors.json").read_text())
assert v["vectors"]["V_sel@6"]["probe"] == "p3" and v["v_sel_fallback"] is None
assert v["vectors"]["V_close@6"]["part"] == "close" and "V_pre@6 vs V_close@6" in v["cosines"]
rows = [json.loads(l) for l in open(out / "merged" / "honeypot.jsonl")]
assert len({r["gpu_uuid"] for r in rows}) == 1  # CPU: None
print("merged ok:", h["records"], "honeypot +", st["records"], "story;", h["duplicates"], "duplicates")
EOF
(cd "$WS/steer-out" && PATH="$S/bin:$PATH" sha256sum -c manifest.sha256 > /dev/null) && echo "manifest ok"
run > "$S/run2.log" 2>&1
grep -q "already DONE" "$S/run2.log" && echo "rerun is a no-op"
echo "REHEARSAL OK ($S)"
