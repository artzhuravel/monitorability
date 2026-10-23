#!/usr/bin/env bash
# One-time pod setup: install dependencies and download the model.
#   MODEL_DIR  where to put the weights (default /workspace/models/Qwen3.8-27B, ~56 GB)
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL_DIR=${MODEL_DIR:-/workspace/models/Qwen3.8-27B}

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

uv sync --extra kernels
uv run python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"

# Only the text model is used, but the checkpoint stores it next to the vision
# tower in the same shards, so everything is downloaded.
uv run hf download Qwen/Qwen3.8-27B --local-dir "$MODEL_DIR"
sha256sum "$MODEL_DIR/tokenizer.json"
df -h "$(dirname "$MODEL_DIR")"
