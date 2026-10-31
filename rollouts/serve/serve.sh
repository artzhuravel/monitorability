#!/usr/bin/env bash
# bf16 vLLM server for Qwen3.8-27B (text only), prefix caching on, cached-token counts in usage.
set -euo pipefail
# No nvcc on the pod: FlashInfer JIT-compiles its sampling kernels; use the PyTorch top-k/top-p sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
cd /workspace/serve
exec .venv/bin/vllm serve /workspace/models/Qwen3.8-27B \
  --served-model-name Qwen/Qwen3.8-27B \
  --dtype bfloat16 --kv-cache-dtype auto --mamba-cache-dtype float32 \
  --language-model-only \
  --enable-prefix-caching --mamba-cache-mode align \
  --enable-prompt-tokens-details \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --max-model-len 262144 --gpu-memory-utilization 0.93 --max-num-seqs 16 \
  --host 127.0.0.1 --port 8000 "$@"
