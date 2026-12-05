#!/usr/bin/env bash
# Probes from contrastgen's reasoned_enacted pairs (plan-re: 120 reasoning+tool_call pairs, two spans) on one GPU.
#   sbatch harvest/slurm/re_probes.sbatch           # setup extract train, each skipped once done
# Stages leave $WORK/stages/<stage>.done; FORCE=1 reruns the STAGES given.
#   setup    uv environments of harvest/ and probe_eval/, model at the pinned revision unless present
#   extract  harvest/extract.py on plan-re (240 traces, 125,647 rows, 65 layers: 84 GB) and acts.py check
#   train    harvest/train.py over reasoned_enacted (the tool-call span) and reasoned_enacted_at_reasoning (</think>)
# Environment: WORK [$HOME/re-probes], REPO [$WORK/repo], MODEL_DIR [$WORK/models/Qwen3.8-27B]
#SBATCH --job-name=re-probes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail

WORK=${WORK:-$HOME/re-probes}
REPO=${REPO:-$WORK/repo}
INPUTS=${INPUTS:-$WORK/inputs}
MODEL_DIR=${MODEL_DIR:-$WORK/models/Qwen3.8-27B}
CHUNK=${CHUNK:-8192}
KERNELS=${KERNELS:-torch}
STAGES=${STAGES:-setup extract train}
REVISION=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0  # as harvest/pod/setup.sh
SURFACES=reasoned_enacted,reasoned_enacted_at_reasoning
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$WORK/stages"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
done_() { [ -z "${FORCE:-}" ] && [ -f "$WORK/stages/$1.done" ]; }
mark() { date -u +%FT%TZ > "$WORK/stages/$1.done"; log "stage $1 done"; }
want() { [[ " $STAGES " == *" $1 "* ]]; }

log "host $(hostname), GPUs: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | paste -sd';')"
for f in "$REPO/harvest/plan-re/meta.json"; do
    [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done

if want setup && ! done_ setup; then
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    [ "${driver%%.*}" -ge 580 ] || { echo "driver $driver: the CUDA 13.0 wheels need >= 580" >&2; exit 1; }
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
    # uv's own Python ships Python.h, which Triton needs to build its CUDA driver; with a system Python lacking the
    # headers flash-linear-attention silently falls back (scaling/pod/run.sh installs them with apt on pods; a Slurm
    # node has no root)
    export UV_PYTHON_PREFERENCE=only-managed
    for d in harvest probe_eval; do
        (cd "$REPO/$d" && uv sync --locked --extra kernels)
        "$REPO/$d/.venv/bin/python" - <<'PY'
import importlib.metadata as im, pathlib, sysconfig, torch, fla
inc = pathlib.Path(sysconfig.get_paths()["include"]) / "Python.h"
assert inc.exists(), f"no {inc}: Triton cannot build its driver"
assert torch.cuda.is_available(), "no CUDA"
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), "fla", im.version("flash-linear-attention"))
PY
    done
    if [ ! -f "$MODEL_DIR/config.json" ]; then
        (cd "$REPO/harvest" && uv run hf download Qwen/Qwen3.8-27B --revision $REVISION --local-dir "$MODEL_DIR")
    fi
    sha256sum "$MODEL_DIR/tokenizer.json"
    df -h "$WORK"
    mark setup
fi

H="$REPO/harvest/.venv/bin/python"
P="$REPO/probe_eval/.venv/bin/python"

if want extract && ! done_ extract; then
    cd "$REPO/harvest"
    $H extract.py --plan plan-re --model "$MODEL_DIR" --out "$WORK/acts-re"
    $H acts.py check --plan plan-re --acts "$WORK/acts-re"
    mark extract
fi

if want train && ! done_ train; then
    cd "$REPO/harvest"
    $H train.py --plan plan-re --acts "$WORK/acts-re" --out "$WORK/probes-re" --families "$SURFACES" --pooled re_both
    mark train
fi

log "finished: $STAGES"
