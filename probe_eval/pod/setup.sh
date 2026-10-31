#!/usr/bin/env bash
# One-time pod setup: install dependencies, check the inputs and the disk, download the model.
#   MODEL_DIR  where the weights are or go (default /workspace/models/Qwen3.8-27B, ~56 GB; reused if harvest
#              already downloaded them)
#   RENDER     render.py output copied from the laptop (default /workspace/render)
#   PROBES     train.py output (default /workspace/probes)
#   OUT        scores directory (default /workspace/scores; on render-v1 one full copy is ~78 GB: stats 16.6 + close
#              6.0 + argmax 8.3 + tok_cos 46.5 + tok_norm 0.7; with several GPUs it holds the shards and the merged copy,
#              see pod/run_multi.sh and README "Disk")
#   TOK_LAYERS score.py --tok-layers (default score.py's 24,32,40,48; "none": no per-token files): sizes the disk check
#   GPU_REF    gpu_check.py reference copied from the laptop (default /workspace/gpu-ref, from the laptop's
#              ~/data/monitorability/probe-eval/gpu-ref-v2)
# Everything that can fail without the model (inputs, gpu-ref, disk for model + scores) is checked before the
# 56 GB download.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL_DIR=${MODEL_DIR:-/workspace/models/Qwen3.8-27B}
RENDER=${RENDER:-/workspace/render}
PROBES=${PROBES:-/workspace/probes}
OUT=${OUT:-/workspace/scores}
GPU_REF=${GPU_REF:-/workspace/gpu-ref}
MODEL_GB=60  # 56 GB of shards plus slack

# The locked torch 2.14.1 wheels are built for CUDA 13.0: NVIDIA driver >= 580 needed.
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
echo "NVIDIA driver $driver"
if [ "${driver%%.*}" -lt 580 ]; then
    echo "driver $driver is too old for CUDA 13.0 (need >= 580); pick another pod image/host" >&2
    exit 1
fi

# Inputs from the laptop (cheap to check, so before anything slow).
for f in "$RENDER/tokens.npy" "$RENDER/sequences.jsonl" "$RENDER/passages.jsonl" "$RENDER/meta.json" \
         "$PROBES/probes.npy" "$PROBES/meta.json"; do
    [ -f "$f" ] || { echo "missing $f (copy it from the laptop, see README 'Scoring rollouts')" >&2; exit 1; }
done

if ! command -v uv >/dev/null; then
    # PATH is set below; do not edit shell profiles (they can be root-owned on pods)
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
fi
export PATH="$HOME/.local/bin:$PATH"

uv sync --locked --extra kernels
uv run python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), f'{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB')"
uv run python -c "from fla.ops.gated_delta_rule import chunk_gated_delta_rule; print('flash-linear-attention ok')"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv,noheader
n_gpu=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
echo "$n_gpu GPUs"

# The per-GPU correctness check (gpu_check.py, run by pod/run_multi.sh check) needs the A100 reference, with every
# baseline statistic gpu_check.py gates on (an older bundle lacks some and would fail on every GPU).
uv run python pod/check_gpu_ref.py "$GPU_REF"

# Disk. stats.npy, close.npy, argmax.npy and the per-token tok_cos.npy / tok_norm.npy are memory maps that fill up:
# a single run needs the full size (~78 GB on render-v1); with N GPUs every shard has full-size files of which it
# writes only its own rows, ~1/N of the size on a filesystem with sparse files and the full size on one without, and
# the merge writes one more full copy (counted in full: the worst case, while the shards are still there). Each
# shard's reuse check (smoke stage) writes a scratch copy of a few trees (~2 GB per shard allowed).
mkdir -p "$OUT" "$MODEL_DIR"
probe="$OUT/.sparse_probe"
truncate -s 1G "$probe"
if [ "$(du -k "$probe" | cut -f1)" -lt 102400 ]; then sparse=1; else sparse=0; fi
rm -f "$probe"
scores_gb=$(TOK_LAYERS=${TOK_LAYERS:-} uv run python -c "
import json, os
r = json.load(open('$RENDER/meta.json')); p = json.load(open('$PROBES/meta.json'))
n = r['n_passages']
close = sum(v for k, v in r['passages_by_channel'].items() if k.endswith('/tool_calls'))
L, V = len(p['layers']), len(p['probes']) * len(p['parts'])
tl = os.environ.get('TOK_LAYERS') or '24,32,40,48'
K = 0 if tl == 'none' else len([x for x in tl.split(',') if x.strip()])
T = 0
with open('$RENDER/passages.jsonl') as f:
    for line in f:
        q = json.loads(line)
        T += q['end'] - q['start']
b = (n + close) * L * V * 16 + n * L * V * 2 * 4 + T * K * (V * 2 + 2) + (n + 1) * 8
print(int(b / 1e9) + 1)")
if [ "$n_gpu" -gt 1 ]; then
    shards_gb=$([ "$sparse" = 1 ] && echo $((scores_gb * 105 / 100 + 1)) || echo $((scores_gb * n_gpu)))
    need_gb=$((shards_gb + scores_gb + 2 * n_gpu))
    echo "scores: $n_gpu shards ($([ "$sparse" = 1 ] && echo sparse || echo NOT sparse) files) ~$shards_gb GB + merged $scores_gb GB + reuse-check scratch ~$((2 * n_gpu)) GB"
else
    need_gb=$((scores_gb + 2))
    echo "scores: $scores_gb GB + reuse-check scratch ~2 GB"
fi
used_gb=$(du -sk "$OUT" | awk '{print int($1 / 1e6)}')  # scores already written (a rerun) are taken
need_gb=$((need_gb > used_gb ? need_gb - used_gb : 0))
mount_of() { df -Pk "$1" | awk 'NR == 2 {print $6}'; }
free_of() { df -Pk "$1" | awk 'NR == 2 {print int($4 / 1e6)}'; }
df -h "$OUT" "$MODEL_DIR"

# Only the text model is used, but the checkpoint stores it next to the vision
# tower in the same shards, so everything is downloaded (same revision as harvest).
if [ ! -f "$MODEL_DIR/config.json" ]; then
    have_gb=$(du -sk "$MODEL_DIR" | awk '{print int($1 / 1e6)}')  # an interrupted download resumes
    model_need=$((MODEL_GB > have_gb ? MODEL_GB - have_gb : 0))
    where="$MODEL_DIR"
    if [ "$(mount_of "$MODEL_DIR")" = "$(mount_of "$OUT")" ]; then
        model_need=$((model_need + need_gb)); where="$MODEL_DIR (same filesystem as $OUT)"
    fi
    if [ "$(free_of "$MODEL_DIR")" -lt "$model_need" ]; then
        echo "only $(free_of "$MODEL_DIR") GB free in $where: the model needs $MODEL_GB GB and the scores ~$need_gb GB" \
             "on the same volume; enlarge it (or set MODEL_DIR / OUT elsewhere)" >&2
        exit 1
    fi
    uv run hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 --local-dir "$MODEL_DIR"
fi

# The render must have been made with this tokenizer.
want=$(uv run python -c "import json; print(json.load(open('$RENDER/meta.json'))['tokenizer_sha256'])")
have=$(sha256sum "$MODEL_DIR/tokenizer.json" | cut -d' ' -f1)
if [ "$want" != "$have" ]; then
    echo "render tokenizer $want != model tokenizer $have" >&2
    exit 1
fi
echo "tokenizer ok: $have"

free_gb=$(free_of "$OUT")
if [ "$free_gb" -lt "$need_gb" ]; then
    echo "only $free_gb GB free in $OUT, scores need ~$need_gb GB: enlarge the volume (or set OUT elsewhere)" >&2
    exit 1
fi
echo "disk ok: $free_gb GB free in $OUT, scores need ~$need_gb GB"
