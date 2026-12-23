#!/usr/bin/env bash
# One-time pod setup: install dependencies and download the model.
#   MODEL_DIR  where to put the weights (default /workspace/models/Qwen3.8-27B, ~56 GB)
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL_DIR=${MODEL_DIR:-/workspace/models/Qwen3.8-27B}

# The locked torch 2.14.1 wheels are built for CUDA 13.0: NVIDIA driver >= 580 needed.
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
echo "NVIDIA driver $driver"
if [ "${driver%%.*}" -lt 580 ]; then
    echo "driver $driver is too old for CUDA 13.0 (need >= 580); pick another pod image/host" >&2
    exit 1
fi

if ! command -v uv >/dev/null; then
    # PATH is set below; do not edit shell profiles (they can be root-owned on pods)
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
fi
export PATH="$HOME/.local/bin:$PATH"

uv sync --locked --extra kernels
uv run python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"

# Only the text model is used, but the checkpoint stores it next to the vision
# tower in the same shards, so everything is downloaded.
uv run hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 --local-dir "$MODEL_DIR"
sha256sum "$MODEL_DIR/tokenizer.json"
df -h "$(dirname "$MODEL_DIR")"
