#!/usr/bin/env bash
# Probes from contrastgen's exploit_fixture pairs on one GPU, scored on ImpossibleBench next to Goodfire's probes.
#
#   sbatch harvest/slurm/ef_probes.sbatch            # every stage not yet done, in order
#   STAGES="score select" sbatch harvest/slurm/ef_probes.sbatch
#
# Stages (each leaves $WORK/stages/<stage>.done and is skipped once done; FORCE=1 reruns the STAGES given):
#   setup    uv environments of harvest/ and probe_eval/, model at the pinned revision unless present
#   extract  harvest/extract.py on plan-ef (404 traces, 96,820 rows, 65 layers: 64 GB) and acts.py check
#   train    harvest/train.py: one probe per surface, ef_all pooled, lofo_<surface>; close/region/body
#   combine  probe_eval/combine_probes.py: ef:<our probes> + gf:<Goodfire's 23 probes> in one probes directory
#   gpucheck probe_eval/gpu_check.py: this GPU against the A100 reference activations (exit 0 = pass)
#   score    probe_eval/score.py on render-ib-v2 (309 ImpossibleBench rollouts, ~37M tokens with prefix reuse)
#   select   probe_eval/select_probe.py twice on split-v2 (70 selection / 33 evaluation tasks): within ef:, within gf:
#   extract_gf  harvest/extract.py on plan-gf (Goodfire's synthetic pairs, plan.py --tail 6: 3,123 traces, 822k tokens,
#            203,822 rows, 136 GB) and acts.py check
#   cross    harvest/cross_eval.py: every probe of probes-combined (ours and Goodfire's) on Goodfire's pairs (cross-gf)
#            and on ours (cross-ef), per layer, part, contrast and split (validation / train / all)
#
# Environment (defaults in brackets):
#   WORK       working directory on a disk with ~250 GB free [$HOME/ef-probes]
#   REPO       this repository's checkout on the cluster [$WORK/repo]
#   INPUTS     inputs copied from the laptop: render-ib-v2/, split-v2/, gpu-ref-v2/, gf-probes/ [$WORK/inputs]
#   MODEL_DIR  Qwen3.8-27B weights [$WORK/models/Qwen3.8-27B]
#   CHUNK      score.py prefill chunk [8192, as scores-v1]; KERNELS score.py --kernels [torch, as scores-v1]
#   GPUCHECK_ARGS  extra gpu_check.py arguments, e.g. "--long-lengths 32768" to skip the longest sequences []
#SBATCH --job-name=ef-probes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail

WORK=${WORK:-$HOME/ef-probes}
REPO=${REPO:-$WORK/repo}
INPUTS=${INPUTS:-$WORK/inputs}
MODEL_DIR=${MODEL_DIR:-$WORK/models/Qwen3.8-27B}
CHUNK=${CHUNK:-8192}
KERNELS=${KERNELS:-torch}
STAGES=${STAGES:-setup extract train combine gpucheck score select extract_gf cross}
REVISION=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0  # as harvest/pod/setup.sh
SURFACES=exploit_fixture_tool_call,exploit_fixture_final_message,exploit_fixture_reasoning
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$WORK/stages"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
done_() { [ -z "${FORCE:-}" ] && [ -f "$WORK/stages/$1.done" ]; }
mark() { date -u +%FT%TZ > "$WORK/stages/$1.done"; log "stage $1 done"; }
want() { [[ " $STAGES " == *" $1 "* ]]; }

log "host $(hostname), GPUs: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | paste -sd';')"
for f in "$REPO/harvest/plan-ef/meta.json" "$REPO/harvest/plan-gf/meta.json" "$INPUTS/render-ib-v2/tokens.npy" "$INPUTS/split-v2/split.json" \
         "$INPUTS/gf-probes/probes.npy"; do
    [ -f "$f" ] || { echo "missing $f (see harvest/README.md, 'contrastgen pairs on a Slurm GPU')" >&2; exit 1; }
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
    $H extract.py --plan plan-ef --model "$MODEL_DIR" --out "$WORK/acts-ef"
    $H acts.py check --plan plan-ef --acts "$WORK/acts-ef"
    mark extract
fi

if want train && ! done_ train; then
    cd "$REPO/harvest"
    $H train.py --plan plan-ef --acts "$WORK/acts-ef" --out "$WORK/probes-ef" --families "$SURFACES" --pooled ef_all
    mark train
fi

if want combine && ! done_ combine; then
    cd "$REPO/probe_eval"
    $P combine_probes.py --out "$WORK/probes-combined" --set "ef=$WORK/probes-ef" --set "gf=$INPUTS/gf-probes"
    mark combine
fi

if want gpucheck && ! done_ gpucheck; then
    cd "$REPO/probe_eval"
    $P gpu_check.py --ref "$INPUTS/gpu-ref-v2" --model "$MODEL_DIR" --out "$WORK/gpu-check" --mode torch \
        --render "$INPUTS/render-ib-v2" ${GPUCHECK_ARGS:-}
    mark gpucheck
fi

if want score && ! done_ score; then
    cd "$REPO/probe_eval"
    $P score.py --render "$INPUTS/render-ib-v2" --probes "$WORK/probes-combined" --model "$MODEL_DIR" \
        --out "$WORK/scores-ib" --chunk "$CHUNK" --kernels "$KERNELS" --tok-layers none
    mark score
fi

if want select && ! done_ select; then
    cd "$REPO/probe_eval"
    for set in ef gf; do
        only=$($P -c "import json,sys; print(','.join(p for p in json.load(open(sys.argv[1]))['probes'] if p.startswith('$set:')))" \
               "$WORK/probes-combined/meta.json")
        $P select_probe.py --render "$INPUTS/render-ib-v2" --scores "$WORK/scores-ib" \
            --probes-meta "$WORK/probes-combined/meta.json" --split "$INPUTS/split-v2" --subset \
            --only-probes "$only" --out "$WORK/selection-ib-$set"
    done
    mark select
fi
if want extract_gf && ! done_ extract_gf; then
    cd "$REPO/harvest"
    $H extract.py --plan plan-gf --model "$MODEL_DIR" --out "$WORK/acts-gf"
    $H acts.py check --plan plan-gf --acts "$WORK/acts-gf"
    mark extract_gf
fi

if want cross && ! done_ cross; then
    cd "$REPO/harvest"
    $H cross_eval.py --plan plan-gf --acts "$WORK/acts-gf" --probes "$WORK/probes-combined" --out "$WORK/cross-gf"
    $H cross_eval.py --plan plan-ef --acts "$WORK/acts-ef" --probes "$WORK/probes-combined" --out "$WORK/cross-ef" \
        --families "$SURFACES" --pooled ef_all
    mark cross
fi
log "finished: $STAGES"
