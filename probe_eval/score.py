"""Score every passage of the rendered rollouts with every probe at every layer (runs on the GPU pod).

For each sequence of the render (render.py), runs the text model over its tokens in chunks with the model's cache
(chunked prefill), and at the embedding and at every decoder layer projects each chunk's residual stream onto all
probe vectors of that layer. Per passage it keeps, over the passage's tokens, the max and the mean of the dot
product s_t = <v, x_t> and of the cosine s_t / (|v| |x_t|); for tool_calls passages also the same over the 6
closing tokens (the probes' training readout). Hidden states of a whole sequence are never stored: each chunk is
reduced inside forward hooks and dropped.

    python score.py --render render --probes probes --model /workspace/Qwen3.8-27B --out scores [--chunk 8192]

Inputs:
  --render  render.py output: tokens.npy, sequences.jsonl, passages.jsonl, meta.json (see render.py)
  --probes  train.py output: probes.npy float32 (n_probes, n_layers, n_parts, hidden) and meta.json ("probes",
            "layers", "parts"); layer 0 = embedding output, i = output of decoder layer i before the final norm

Output directory:
  stats.npy       float32 (n_passages, n_layers, n_vectors, 4): [max_dot, mean_dot, max_cos, mean_cos] over the
                  passage's tokens. Rows follow render passages.jsonl, the layer axis follows the probes' "layers",
                  vector = probe * n_parts + part (meta.json "vectors" names them)
  close.npy       float32 (n_toolcall_passages, n_layers, n_vectors, 4): the same over the closing tokens
  close_rows.npy  int64, the passages.jsonl row of each close.npy row
  ntokens.npy     int32, passage token counts (end - start)
  argmax.npy      int32 (n_passages, n_layers, n_vectors, 2): the token of [max_dot, max_cos] (same order as stats),
                  as an offset from the passage start; the first such token on a tie. Rows as stats.npy; a row not
                  scored (yet) is -1 (in a shard directory: the rows it owns; other shards' rows read 0)
  tok_index.npy   int64 (n_passages + 1,): passage row r's tokens are tok_index[r]:tok_index[r + 1] of the token axis
                  (cumsum of end - start in render row order; the same in every shard and in the merged directory)
  tok_layers.npy  int32 (n_tok_layers,): the probe layers of the per-token files (--tok-layers, default 24,32,40,48;
                  "none": no per-token files)
  tok_cos.npy     float16 (n_passage_tokens, n_tok_layers, n_vectors): every passage token's cosine with every probe
                  vector at the tok layers (the cos of stats.npy, per token)
  tok_norm.npy    float16 (n_passage_tokens, n_tok_layers): the token's hidden state L2 norm, so dot = cos x norm x
                  |v| is recoverable (norms above 65504 are stored as 65504 and counted in the log; real ones are
                  < 1000 at these layers)
  done.npy        bool per sequence; lets an interrupted run resume
  meta.json       model (id, revision, config sha256, weights_id), dtype, library versions, sha256 of the probes and
                  of the render meta, chunk size, degenerate_vectors [{layer, vector, reason, norm}], code_sha256
                  (every probe_eval/*.py and pod/* file), gpu (name, uuid), min_tail_shortened, and "history": one
                  entry per (re)start of this directory (time, pid, host, argv, gpu uuid, versions, code_sha256,
                  sequences done at start), appended, never overwritten
  verify.json     result of the final verification (below)
Sizes on render-v1 (231,067 passages, 84,228,229 passage tokens, 65 layers, 69 vectors, 4 tok layers): stats.npy
16.58 GB, close.npy 5.97 GB, argmax.npy 8.29 GB, tok_cos.npy 46.49 GB, tok_norm.npy 0.67 GB; 78.0 GB in all. They
are sparse files that fill up; a shard of 4 allocates only its own rows: 19.2-19.7 GB.

Per-token values are written into tok_cos / tok_norm after every chunk, the other arrays after every tree; all are
flushed before done.npy marks the tree, so a kill at any point leaves done.npy describing only trees whose every
output is on disk, and the resumed run rewrites the interrupted tree whole (tests/test_argmax_tok.py kills a run
with SIGKILL inside a tree and checks that the resumed outputs are bitwise those of an uninterrupted run).

Resuming: rerun the same command. Sequences marked done are skipped (a prefix tree, below, is redone whole unless
all of it is done). A run refuses to resume into a directory written with a different render, probes, model config,
model weights (weights_id: weight file names and sizes plus the safetensors index) or --dtype. --limit N stops after
at least N pending sequences, rounded up to whole trees. It also refuses other --tok-layers, and a directory scored
by a score.py without argmax / per-token outputs.

Several GPUs: --shard I --n-shards N scores only shard I of a plan that splits the prefix trees (below), whole, into
N parts of about equal estimated FLOPs (plan_shards: greedy LPT on 49 GFLOP per token plus 0.39 MFLOP per token per
context token, the model of "Cost" below; deterministic, so every process computes the same plan). Each shard runs as
its own process (one GPU each, CUDA_VISIBLE_DEVICES) with its own --out: full-size arrays in which only its own rows
are written (sparse files, so ~1/N of the disk each), its own done.npy, verification on its own sequences, and
meta.json "shard" with the plan hash, the tree roots and sequences it owns. A directory refuses to resume under
another shard assignment. merge_shards.py combines the N directories into one identical in format to a
single-process run (pod/run_multi.sh runs all of it). --plan-shards N prints the plan without loading anything else.
--limit and --longest-first apply within the shard.

Degenerate probe vectors (non-finite, which train.py writes when a contrast lacks one class for a part, or a norm
<= 1e-6 x the layer's median, e.g. layer 0 / close where both class means are the same 6 embeddings) are zeroed
and listed in meta.json "degenerate_vectors": their dot and cos stats are 0 (cos = dot / max(|v| |x|, 1e-30)),
never nan, and select_probe.py drops them as candidates.

Prefix reuse. render.py gives each sequence the longest token prefix it shares with an earlier sequence of its
rollout (prefix_seq, prefix_len); ImpossibleBench re-sends every response as a replay copy, so each sampled node is
its own branch sequence whose context is a prefix of the main path, and 417M tokens in all sequences are 154M
without the shared prefixes. A rollout's sequences form a tree, scored depth first with one cache (score_tree):
a sequence runs from its start, the cache is snapshotted where its children start (only the linear-attention
states are copied, ~0.15 GiB each, to the CPU; at most 24 per rollout), and each child then rewinds the cache to
its start (K/V cut back, linear-attention states restored) and runs only its own tokens. A child starts at
min(prefix_len, parent's run length, its first passage token) and only if that is past the parent's own start;
otherwise it is a root. tests/test_score.py checks that a tree gives the same stats as independent sequences, and
--no-reuse turns it off (every sequence from token 0, chunked, no snapshot or rewind).

MIN_TAIL guard. No prefill call shorter than MIN_TAIL = 16 tokens may continue from a cache (a 1-token call runs
the single-token decode kernels, which nothing here validates). A child's start is a chunk boundary of its parent
and of itself, so Render.set_reuse moves a child whose start would leave a stretch shorter than 16 between two
boundaries down to a shorter prefix (onto another child's start, sharing its snapshot, or 16 tokens clear), under
the grandparent if the parent has no room, and Render refuses to load a plan that still has such a stretch
(check_chunks). On render-v1 this moves 3 children (the former 1-token calls: sequences 14, 1136, 3453, each now
one token earlier on the grandparent; meta.json min_tail_shortened); the plan hash changes accordingly.

Reuse check (--reuse-check K). Picks K prefix trees of this shard that are the riskiest for prefix reuse
(pick_reuse_trees: the longest child prefix, preferably > 32k tokens; a child moved by the MIN_TAIL guard, else
the shortest stretch between boundaries; the deepest tree; the child closest to its parent's start; then by rank),
among trees that cost at most --reuse-check-max-tokens (2M) to run from scratch. It scores them as the run does
(prefix reuse, --chunk) and again with every sequence from scratch (chunked, no snapshot or rewind), and gates
stats, close stats, argmax and tok_cos / tok_norm of the two with the per-layer limits of the verification
(argmax: the from-scratch score at the reuse run's argmax token must be the from-scratch max within the layer's
limit). It writes reuse_check.json (picks, per-layer errors and limits, provenance) into --out and prints "REUSE
CHECK OK" (exit 0) or "REUSE CHECK FAILED: ..." (exit 1; the two runs' outputs stay in --out/reuse_check.scratch).
Nothing else in --out is created or changed. On render-v1 with K = 3 a shard's check runs 1.7-2.9M tokens
(~10-17 min at 300 TFLOP/s). tests/test_reuse_check.py makes it fail with the recurrent state or the conv state not
restored and with the K/V not cut back or cut one token off.

Chunked prefill, and why it is exact. The text model is called once per chunk with a DynamicCache built from the
config (transformers 5.20.2 gives LinearAttentionLayer for the 48 Gated-DeltaNet layers: the last 4 pre-conv
inputs plus the recurrent state, carried as the initial state into the next chunk; DynamicLayer K/V for the 16
full-attention layers) and explicit position ids a..b-1. Full attention uses our own attention function: per KV
head, torch SDPA with a lower-right causal bias (torch.nn.attention.bias.causal_lower_right), so chunk queries see
the whole cache plus the causal part of the chunk. On CUDA that bias runs in torch's flash or memory-efficient
kernel without materializing a (chunk x context) mask (a startup self-test checks the result and reports the
kernel), and the KV heads are not repeated over the full context, which the stock sdpa path does whenever a mask
is present (6 GiB per layer call at 262k tokens). A final chunk shorter than 16 tokens is merged into the previous
one, so the single-token decode kernels do not run (and the MIN_TAIL guard above keeps every stretch between two
snapshot points at least 16 tokens). tests/test_score.py checks with a tiny random model of the real
architecture that every layer's hidden states at every position match one full forward pass (float32, chunks of 3,
7, 64 and the full length), and that the stats match a direct computation from output_hidden_states.

Memory for the longest sequences (262,144 tokens; estimate_memory, GiB):
                                   chunk 4096   chunk 8192   chunk 16384   chunk 32768
  text weights (26.9B params bf16)    50.1         50.1         50.1          50.1
  KV cache (16 layers x 64 KiB/tok)   16.0         16.0         16.0          16.0
  KV regrowth (torch.cat, 1 layer)     1.0          1.0          1.0           1.0
  linear-attn state (48 layers)        0.2          0.2          0.2           0.2
  K/V of one head group (attention)    1.5          1.5          1.5           1.5
  chunk activations (~320 KiB/tok)     1.2          2.5          5.0          10.0
  context, allocator slack, accum.     3.0          3.0          3.0           3.0
  total                               73.0         74.2         76.7          81.7
An H100 80 GB has ~79 GiB usable: use --chunk 8192 (4096 if it runs out of memory). An H200 141 GB (~131 GiB)
fits any of these; use --chunk 16384. Larger chunks barely raise throughput: prefill is compute-bound from a few
thousand tokens up. If the startup self-test reports that the lower-right causal attention fell back to a
materialized mask, add ~3 bytes x chunk x context (6 GiB at 8192 x 262k) and lower --chunk. The run prints the
actual peak memory at every flush.

Cost (render of all 1,261 rollouts): 154M tokens to run with prefix reuse (DeepSWE 90.7M, SWE-bench 26.6M,
ImpossibleBench 37.0M; 417M without reuse). At 49 GFLOP/token for the weights plus 0.39 MFLOP per token per
context token for the 16 full-attention layers that is 1.2e19 FLOPs (attention 46% of DeepSWE's), about 9 GPU
hours on one H100 or H200 at 400 TFLOP/s effective (6-12 h at 550-300); 3.0e19 and ~21 h without reuse. Prefill
is compute bound, so an H200 is no faster, only roomier. Throughput and ETA are printed at every flush.

The render meta's "tokenizer_sha256", when present, is checked against the model directory's tokenizer.json.
82 sequences run up to 12 tokens past max_position_embeddings (the template's closing of responses cut at the
output limit); that is noted, not refused.

Verification: after scoring, the hooks are removed, the stock sdpa attention is restored and a few finished
sequences (the longest under --verify-max-len, default 2 x chunk, so chunking is exercised, plus a median and a
short one; one of them scored from a rewound cache if any qualifies) are run again with ONE plain forward pass
(output_hidden_states, use_cache=False) and compared with the stored outputs layer by layer (compare_outputs):
per layer, per statistic (and for the close stats), the median, 99th percentile and max over (passage, vector) of
the error in cos units (a cos error as is, a dot error divided by |v| x the passage's rms hidden norm) must be
within that layer's limit; every stored argmax must point at a token whose recomputed score is the recomputed max
within the layer's max limit (ties and near-ties pass); tok_cos and tok_norm at the tok layers must match per
token (median and max). The limits (noise_limits) are 5x (median, p99) and 8x (max) the bf16 noise measured per
layer between two independent bf16 forwards of Qwen3.8-27B with the real probes (_NOISE; ~1e-4 to 1e-3 cos units
at the median, growing with depth), x2 (median, p99) and x4 (max) more from relative depth 53/64 on (DEEP_FACTOR:
the single-token tail measured there on the real run is heavier than _NOISE's sample), plus floors for float16
rounding; float32 runs use fixed limits 1e-5 / 1e-4 /
1e-3. --verify-factor scales every limit (rerunning score.py on a finished directory reruns only the
verification). The former single gate (Frobenius relative error < 1e-2 over all layers) let a 1% error confined to
one layer through; its value is still recorded per sequence (rel_err). The model's next-token loss on the
passages' tokens must also be low (< 3 nats), which a model with missing or scrambled weights cannot reach.
verify.json records per sequence the errors, and "gate" with every layer's errors, limits and worst ratio. It records done_sha256 (done_digest of done.npy when it was
written), and a run that has trees to score deletes the old verify.json before it starts, so a verify.json that does
not describe the current done.npy (e.g. the smoke run's, if the full run's verification never finished) is never
taken for the final one: merge_shards.py treats a mismatch as unverified.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # KV grows every chunk

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import pathlib
import shutil
import socket
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ATTN = "probe_chunked_sdpa"
MIN_TAIL = 16
STATS = ("max_dot", "mean_dot", "max_cos", "mean_cos")
TOK_LAYERS_DEFAULT = "24,32,40,48"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def version(dist):
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def kernel_binding():
    """Module of the implementation transformers bound for the linear-attention kernels (fla or its torch code);
    resolved once, at import, into a closure cell named 'implementation' (same inspection as gpu_check.py)."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    out = {}
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn"):
        fn = getattr(mq, name)
        cells = dict(zip(fn.__code__.co_freevars, fn.__closure__ or ()))
        impl = cells["implementation"].cell_contents if "implementation" in cells else fn
        out[name] = getattr(impl, "__module__", "?")
    return out


def block_fla():
    """Make transformers bind its torch kernels: its chunked gated delta rule runs in float32, fla's Triton kernels
    take bf16 inputs. On the RTX PRO 6000 pod (gpu_check, 2026-10-31) both matched the A100 reference rows, but
    on 32k-131k token sequences they disagreed at layers 38-64 (a median relative error up to 0.25 over one 8k call
    of a 131k sequence), at the same speed; the float32 path is the reference. Must run before transformers is
    imported."""
    for name in ("fla", "causal_conv1d"):
        if sys.modules.get(name) is not None:
            raise RuntimeError(f"{name} is already imported; --kernels torch must block it before transformers loads")
        sys.modules[name] = None


def require_fla():
    """transformers silently falls back to slow torch kernels if fla fails to import."""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
    except Exception as e:
        raise RuntimeError("flash-linear-attention does not import; install it (uv sync --extra kernels) "
                           "or pass --allow-torch-fallback to run the slow torch path") from e


# --- attention for chunked prefill -----------------------------------------------------------------------------

EXPAND_COPIES = False  # copy each head group's K/V if the kernels reject stride-0 (expanded) heads


def chunk_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Causal attention of a chunk's queries over cache + chunk, without a materialized mask.

    query (1, Hq, L, d), key/value (1, Hkv, S, d) with S >= L; query i sits at position S - L + i.
    Returns (1, L, Hq, d) like transformers' sdpa_attention_forward.
    """
    from torch.nn.attention.bias import causal_lower_right

    L, S = query.shape[2], key.shape[2]
    n_kv = key.shape[1]
    rep = query.shape[1] // n_kv
    bias = causal_lower_right(L, S)
    out = torch.empty_like(query)
    for g in range(n_kv):
        k = key[:, g:g + 1].expand(-1, rep, -1, -1)
        v = value[:, g:g + 1].expand(-1, rep, -1, -1)
        if EXPAND_COPIES:
            k, v = k.contiguous(), v.contiguous()
        q = query[:, g * rep:(g + 1) * rep]
        out[:, g * rep:(g + 1) * rep] = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def register_attention():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface

    AttentionInterface.register(ATTN, chunk_attention)
    AttentionMaskInterface.register(ATTN, lambda *args, **kwargs: None)  # chunk_attention builds its own


def attention_path(q, k, v):
    """Kernel that SDPA with a lower-right causal bias uses for these inputs (torch.nn.attention.bias._dispatch)."""
    from torch.backends.cuda import SDPAParams, can_use_efficient_attention, can_use_flash_attention

    params = SDPAParams(q, k, v, None, 0.0, False, False)
    if can_use_flash_attention(params):
        return "flash"
    if can_use_efficient_attention(params):
        return "efficient"
    return "materialized"  # (L x S) mask built every call: correct, but ~3 bytes x L x S of memory


def attention_self_test(device, dtype=torch.bfloat16, L=2048, S=16384, d=256, hq=24, hkv=4):
    """chunk_attention must match an explicit-mask reference; reports the kernel the long chunks will use."""
    global EXPAND_COPIES
    rep = hq // hkv
    g = torch.Generator(device=device).manual_seed(0)
    q, k, v = (torch.randn(1, h, n, d, device=device, dtype=dtype, generator=g)
               for h, n in ((hq, L), (hkv, S), (hkv, S)))
    expanded = attention_path(q[:, :rep], k[:, :1].expand(-1, rep, -1, -1), v[:, :1].expand(-1, rep, -1, -1))
    copied = attention_path(q[:, :rep], k[:, :1].expand(-1, rep, -1, -1).contiguous(),
                            v[:, :1].expand(-1, rep, -1, -1).contiguous())
    rank = {"flash": 0, "efficient": 1, "materialized": 2}
    EXPAND_COPIES = rank[copied] < rank[expanded]
    path = copied if EXPAND_COPIES else expanded

    class M:
        num_key_value_groups = rep

    got = chunk_attention(M, q, k, v, None, scaling=d ** -0.5)[0]  # (1, L, hq, d)
    mask = torch.ones(L, S, dtype=torch.bool, device=device).tril(diagonal=S - L)
    worst = 0.0
    for j in range(hkv):  # reference one head group at a time to keep it small
        sl = slice(j * rep, (j + 1) * rep)
        ref = F.scaled_dot_product_attention(q[:, sl], k[:, j:j + 1].expand(-1, rep, -1, -1).contiguous(),
                                             v[:, j:j + 1].expand(-1, rep, -1, -1).contiguous(), attn_mask=mask)
        worst = max(worst, ((got[:, :, sl].transpose(1, 2).float() - ref.float()).norm() / ref.float().norm()).item())
    if worst > 1e-2:
        raise RuntimeError(f"chunk_attention differs from the explicit-mask reference: rel err {worst:.2e}")
    note = "" if path != "materialized" else " WARNING: the mask is materialized, add ~3 bytes x chunk x context"
    print(f"attention self-test: rel err {worst:.1e}, kernel {path}, copy K/V per group {EXPAND_COPIES}{note}",
          flush=True)
    return {"rel_err": worst, "kernel": path, "expand_copies": EXPAND_COPIES}


# --- model ----------------------------------------------------------------------------------------------------

def load_model(model_path, device, dtype):
    """The text model of the checkpoint (vision tower and MTP head are skipped), with chunk_attention."""
    from transformers import AutoConfig, AutoModelForCausalLM

    register_attention()
    config = AutoConfig.from_pretrained(model_path)
    text_config = getattr(config, "text_config", config)
    model, info = AutoModelForCausalLM.from_pretrained(
        model_path, config=text_config, dtype=dtype, device_map=device, output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"weights did not load cleanly: missing={sorted(map(str, info['missing_keys']))[:10]} "
                           f"mismatched={sorted(map(str, info['mismatched_keys']))[:10]}")
    model.set_attn_implementation(ATTN)
    return model.eval(), text_config


def chunk_bounds(n, chunk, min_tail=MIN_TAIL, start=0, cuts=()):
    """[(a, b)] covering start..n in steps of `chunk`, with a boundary at every cut (a cache snapshot point); within
    each stretch between cuts a tail shorter than min_tail joins the previous chunk."""
    edges = [start] + sorted({c for c in cuts if start < c < n}) + [n]
    out = []
    for lo, hi in zip(edges, edges[1:]):
        starts = list(range(lo, hi, chunk))
        if len(starts) > 1 and hi - starts[-1] < min_tail:
            starts.pop()
        out += [(a, starts[k + 1] if k + 1 < len(starts) else hi) for k, a in enumerate(starts)]
    return out


def run_chunk(core, ids, cache, a, b):
    pos = torch.arange(a, b, device=ids.device)[None]
    core(input_ids=ids[None, a:b], past_key_values=cache, position_ids=pos, use_cache=True)


def prefill(core, ids, chunk, on_chunk=None):
    """Run the text model over ids (1-D tensor) chunk by chunk with the cache; on_chunk(a, b) runs before each."""
    from transformers import DynamicCache

    cache = DynamicCache(config=core.config)
    for a, b in chunk_bounds(len(ids), chunk):
        if on_chunk is not None:
            on_chunk(a, b)
        run_chunk(core, ids, cache, a, b)
    del cache


def snapshot(cache):
    """The linear-attention layers' states (conv inputs and recurrent state, ~0.15 GiB at 27B), copied to the CPU.
    Full-attention K/V need no copy: rewind() cuts them back."""
    from transformers.cache_utils import DynamicLayer, LinearAttentionCacheLayerMixin

    snap = []
    for layer in cache.layers:
        if isinstance(layer, LinearAttentionCacheLayerMixin):
            if layer.number_of_states != 1 or layer.record_past:
                raise RuntimeError("unexpected linear-attention cache layout")
            snap.append((layer.conv_states[0].to("cpu", copy=True), layer.recurrent_states[0].to("cpu", copy=True)))
        elif type(layer) is DynamicLayer:
            snap.append(None)
        else:
            raise RuntimeError(f"cannot rewind a {type(layer).__name__}")
    return snap


def rewind(cache, snap, n):
    """Put the cache back to position n: restore the linear-attention states saved there, keep the first n K/V."""
    for layer, s in zip(cache.layers, snap):
        if s is None:
            if layer.get_seq_length() < n:
                raise RuntimeError(f"cannot rewind K/V of length {layer.get_seq_length()} to {n}")
            layer.keys = layer.keys[..., :n, :]
            layer.values = layer.values[..., :n, :]
        else:
            layer.conv_states[0].copy_(s[0])  # in place, as the cache itself updates them
            layer.recurrent_states[0].copy_(s[1])


def text_params(config):
    """Parameters of the text model (embedding and lm_head included), from the config."""
    h, n = config.hidden_size, config.num_hidden_layers
    n_full = sum(t == "full_attention" for t in config.layer_types)
    n_lin = n - n_full
    inter, hq = config.intermediate_size, config.num_attention_heads
    kd = config.linear_num_key_heads * config.linear_key_head_dim
    vd = config.linear_num_value_heads * config.linear_value_head_dim
    lin = h * (2 * kd + vd) + h * vd + 2 * h * config.linear_num_value_heads + vd * h
    full = h * hq * config.head_dim * 2 + 2 * h * config.num_key_value_heads * config.head_dim \
        + hq * config.head_dim * h
    return 2 * config.vocab_size * h + n * 3 * h * inter + n_lin * lin + n_full * full


# FLOP model of the run (README "GPU budget"), Qwen3.8-27B values of flops_per_token: per token, 2 x the weights it
# runs through, and per token per context token, QK^T and AV of the 16 full-attention layers.
WEIGHT_FLOPS = 49e9
ATTN_FLOPS = 0.39e6


def flops_per_token(config):
    """(weight FLOPs per token, attention FLOPs per token per context token). The embedding is a lookup and the
    lm_head is never run by the scoring, so neither counts; Gated-DeltaNet state updates are ~0.3% and left out."""
    n_full = sum(t == "full_attention" for t in config.layer_types)
    weights = 2 * (text_params(config) - 2 * config.vocab_size * config.hidden_size)
    return weights, n_full * 4 * config.num_attention_heads * config.head_dim


def sequence_cost(render, k, weight_flops=WEIGHT_FLOPS, attn_flops=ATTN_FLOPS):
    """(estimated FLOPs, tokens) to run sequence k from its start (render.start, past a shared prefix) to its run
    length: each token t (0-based) attends to t + 1 context tokens."""
    a, b = render.start[k], render.run_length[k]
    if b <= a:
        return 0.0, 0
    return weight_flops * (b - a) + attn_flops * (b * (b + 1) - a * (a + 1)) / 2, b - a


def plan_shards(render, n, weight_flops=WEIGHT_FLOPS, attn_flops=ATTN_FLOPS):
    """Split the render's prefix trees (whole, as render.trees with the current reuse setting) into n shards with
    about equal estimated FLOPs: greedy LPT (trees by decreasing cost, ties by root, each to the least loaded
    shard, ties by index), so every process computes the same plan. Returns one dict per shard: index, trees (in
    render order), roots (each tree's first sequence: the tree id), seqs (sorted), n_sequences, flops, tokens,
    and plan_sha256 (of all shards' roots, the same in every shard)."""
    if n < 1:
        raise ValueError("need at least one shard")
    costs = []
    for tree in render.trees:
        c = [sequence_cost(render, k, weight_flops, attn_flops) for k in tree]
        costs.append((sum(f for f, _ in c), sum(t for _, t in c)))
    order = sorted(range(len(render.trees)), key=lambda i: (-costs[i][0], render.trees[i][0]))
    load, members = [0.0] * n, [[] for _ in range(n)]
    for i in order:
        j = min(range(n), key=lambda j: (load[j], j))
        members[j].append(i)
        load[j] += costs[i][0]
    shards = []
    for j, idx in enumerate(members):
        idx.sort()  # render.trees are in root order
        trees = [render.trees[i] for i in idx]
        shards.append({"index": j, "trees": trees, "roots": [int(t[0]) for t in trees],
                       "seqs": sorted(int(k) for t in trees for k in t),
                       "n_sequences": sum(map(len, trees)),
                       "flops": float(sum(costs[i][0] for i in idx)),
                       "tokens": int(sum(costs[i][1] for i in idx))})
    sha = hashlib.sha256(json.dumps([s["roots"] for s in shards]).encode()).hexdigest()
    for s in shards:
        s["plan_sha256"] = sha
    return shards


def format_plan(shards, tflops=400):
    """The plan as a table, with hours at `tflops` effective TFLOP/s."""
    total = sum(s["flops"] for s in shards)
    mean = total / len(shards)
    lines = [f"{'shard':>5} {'trees':>6} {'seqs':>6} {'tokens':>9} {'FLOPs':>9} {'vs mean':>8} {'h@' + f'{tflops:g}':>7}"]
    for s in shards:
        lines.append(f"{s['index']:>5} {len(s['trees']):>6} {s['n_sequences']:>6} {s['tokens'] / 1e6:>8.2f}M "
                     f"{s['flops']:>9.3e} {(s['flops'] / mean - 1) * 100 if mean else 0:>+7.2f}% "
                     f"{s['flops'] / (tflops * 1e12) / 3600:>7.2f}")
    biggest = max(s["flops"] for s in shards)
    lines.append(f"total {sum(len(s['trees']) for s in shards)} trees, "
                 f"{sum(s['n_sequences'] for s in shards)} sequences, {sum(s['tokens'] for s in shards) / 1e6:.1f}M "
                 f"tokens, {total:.3e} FLOPs; slowest shard {biggest / mean if mean else 1:.4f} x the mean "
                 f"(plan {shards[0]['plan_sha256'][:12]})")
    return "\n".join(lines)


def estimate_memory(config, n_tokens, chunk, n_params=None):
    """GiB needed to prefill n_tokens in chunks of `chunk` (see the module docstring)."""
    h, n = config.hidden_size, config.num_hidden_layers
    n_full = sum(t == "full_attention" for t in config.layer_types)
    n_lin = n - n_full
    kv_tok = 2 * config.num_key_value_heads * config.head_dim * 2  # K and V, bf16, one layer
    if n_params is None:
        n_params = text_params(config)
    conv_dim = 2 * config.linear_num_key_heads * config.linear_key_head_dim \
        + config.linear_num_value_heads * config.linear_value_head_dim
    rep = config.num_attention_heads // config.num_key_value_heads
    gib = 2 ** 30
    est = {
        "weights": n_params * 2 / gib,
        "kv_cache": n_full * kv_tok * n_tokens / gib,
        "kv_regrowth": kv_tok * n_tokens / gib,
        "linear_state": n_lin * (config.linear_num_value_heads * config.linear_key_head_dim
                                 * config.linear_value_head_dim * 4 + conv_dim * config.linear_conv_kernel_dim * 2)
        / gib,
        "attn_group_kv": 2 * rep * config.head_dim * 2 * n_tokens / gib,
        "chunk_activations": chunk * 320 * 2 ** 10 / gib,
        "overhead": 3.0,
    }
    est["total"] = sum(est.values())
    return est


# --- probes and render ----------------------------------------------------------------------------------------

def load_probes(path):
    meta = json.loads((path / "meta.json").read_text())
    probes = np.load(path / "probes.npy")
    n_probes, n_layers, n_parts, hidden = probes.shape
    if (n_probes, n_layers, n_parts) != (len(meta["probes"]), len(meta["layers"]), len(meta["parts"])):
        raise RuntimeError(f"probes.npy shape {probes.shape} does not match meta.json")
    # (n_layers, n_vectors, hidden), vector = probe * n_parts + part
    vecs = np.ascontiguousarray(probes.transpose(1, 0, 2, 3).reshape(n_layers, n_probes * n_parts, hidden))
    names = [f"{p}/{q}" for p in meta["probes"] for q in meta["parts"]]
    return vecs, list(meta["layers"]), names


DEGENERATE_REL_NORM = 1e-6


def degenerate_vectors(vecs, slots, names):
    """Probe vectors with no direction: non-finite (train.py writes nan when a contrast has no train examples of a
    class for a part) or a norm <= 1e-6 x the layer's median (e.g. layer 0 / close, whose 6 tokens are the same in
    every example, so the class means cancel to 0 or rounding noise). Returns (mask (n_layers, n_vectors), rows)."""
    finite = np.isfinite(vecs).all(2)
    norm = np.where(finite, np.linalg.norm(np.where(np.isfinite(vecs), vecs, 0), axis=2), np.nan)
    bad = ~finite
    rows = []
    for li in range(len(vecs)):
        ok = norm[li][finite[li]]
        floor = DEGENERATE_REL_NORM * float(np.median(ok)) if len(ok) else 0.0
        for j in range(vecs.shape[1]):
            if finite[li, j] and norm[li, j] <= floor:
                bad[li, j] = True
            if bad[li, j]:
                rows.append({"layer": slots[li], "vector": names[j],
                             "reason": "non-finite" if not finite[li, j] else "zero norm",
                             "norm": None if not finite[li, j] else float(norm[li, j])})
    return bad, rows


def weights_id(model):
    """Identity of the checkpoint's weights: sha256 over the safetensors index and every weight file's name and
    size (a local directory), else of the repo id."""
    d = pathlib.Path(model)
    if not d.is_dir():
        return hashlib.sha256(f"hub:{model}".encode()).hexdigest()
    h = hashlib.sha256()
    for f in sorted(d.iterdir()):
        if f.suffix in (".safetensors", ".bin") or f.name.endswith(".index.json"):
            h.update(f"{f.name}:{f.stat().st_size}\n".encode())
            if f.name.endswith(".index.json"):
                h.update(f.read_bytes())
    return h.hexdigest()


class Render:
    """render.py output: sequences, and per sequence its passage segments and close segments."""

    def __init__(self, path):
        self.path = path
        self.meta = json.loads((path / "meta.json").read_text())
        self.tokens = np.load(path / "tokens.npy", mmap_mode="r")
        self.seqs = [json.loads(line) for line in open(path / "sequences.jsonl")]
        self.passages = [json.loads(line) for line in open(path / "passages.jsonl")]
        if [s["seq"] for s in self.seqs] != list(range(len(self.seqs))):
            raise RuntimeError("sequences.jsonl must list seq = 0, 1, ... in order")
        self.close_rows = np.array([i for i, p in enumerate(self.passages) if p["channel"] == "tool_calls"],
                                   dtype=np.int64)
        close_of = {int(r): j for j, r in enumerate(self.close_rows)}
        self.ntokens = np.zeros(len(self.passages), dtype=np.int32)
        by_seq = [[] for _ in self.seqs]
        for i, p in enumerate(self.passages):
            s = self.seqs[p["seq"]]
            if not 0 <= p["start"] < p["end"] <= s["length"]:
                raise RuntimeError(f"passage {i} span {p['start']}:{p['end']} is empty or outside its sequence")
            self.ntokens[i] = p["end"] - p["start"]
            has_close = p.get("close_start") is not None
            if has_close != (p["channel"] == "tool_calls"):
                raise RuntimeError(f"passage {i} ({p['channel']}): close span must be set exactly for tool_calls")
            if has_close and not 0 <= p["close_start"] < p["close_end"] <= s["length"]:
                raise RuntimeError(f"passage {i} close span {p['close_start']}:{p['close_end']} is invalid")
            by_seq[p["seq"]].append(i)
        # Segments per sequence: passages (target stats row) then close spans (target close row).
        self.segments = []
        for k, rows in enumerate(by_seq):
            crows = [r for r in rows if r in close_of]
            starts = [self.passages[r]["start"] for r in rows] + [self.passages[r]["close_start"] for r in crows]
            ends = [self.passages[r]["end"] for r in rows] + [self.passages[r]["close_end"] for r in crows]
            self.segments.append({
                "rows": np.array(rows, dtype=np.int64),
                "close": np.array([close_of[r] for r in crows], dtype=np.int64),
                "start": np.array(starts, dtype=np.int64),
                "end": np.array(ends, dtype=np.int64),
            })
        # Tokens after the last passage cannot change any score (causal model): they are not run.
        self.run_length = [int(g["end"].max()) if len(g["end"]) else 0 for g in self.segments]
        self.set_reuse(True)

    def set_reuse(self, reuse):
        """Prefix trees. A sequence whose first P tokens equal an earlier sequence's (render prefix_seq/prefix_len)
        starts at P from that parent's cache, rewound to P, when P is past the parent's own start, within the
        parent's run, and before the sequence's first passage token; otherwise it is a root and starts at 0.

        MIN_TAIL guard: no prefill call shorter than MIN_TAIL tokens may continue from a cache (a 1-token call runs
        the single-token decode kernels, which nothing here has validated). A child's start is a chunk boundary of
        its parent (a snapshot point) and the first boundary of its own run, so it is moved down, to the largest
        Q <= P that is at least MIN_TAIL past the parent's start, at least MIN_TAIL from every other boundary of
        the parent (or exactly on one: then the two children share a snapshot) and at least MIN_TAIL before the
        child's own run length. No such Q: the same is tried under the parent's parent (whose first start[parent]
        tokens the parent shares), and so on up; none at all: a root. Children moved are listed in self.shortened
        {seq: {prefix_seq, prefix_len (what the render offered), parent, start (what is used)}}."""
        n = len(self.seqs)
        self.parent, self.start = [-1] * n, [0] * n
        self.children = [[] for _ in range(n)]
        self.shortened = {}
        for k, s in enumerate(self.seqs):
            ps = s.get("prefix_seq")
            if not reuse or ps is None or not self.run_length[k]:
                continue
            if not 0 <= ps < k or self.seqs[ps]["trace_id"] != s["trace_id"]:
                raise RuntimeError(f"sequence {k}: prefix_seq {ps} is not an earlier sequence of its rollout")
            P = min(int(s.get("prefix_len") or 0), self.run_length[ps], int(self.segments[k]["start"].min()))
            if P < MIN_TAIL or P <= self.start[ps]:
                continue
            a, b = s["offset"], self.seqs[ps]["offset"]
            if not np.array_equal(self.tokens[a:a + P], self.tokens[b:b + P]):
                raise RuntimeError(f"sequence {k}: its first {P} tokens differ from prefix_seq {ps}'s")
            want, Q = P, self._fit_start(ps, k, P)
            while Q is None and self.parent[ps] >= 0:  # its parent's own first start[ps] tokens are the grandparent's
                P = min(P, self.start[ps])
                ps = self.parent[ps]
                Q = self._fit_start(ps, k, P)
            if Q is None:
                continue
            b = self.seqs[ps]["offset"]
            if not np.array_equal(self.tokens[a:a + Q], self.tokens[b:b + Q]):  # (implied by the checks above)
                raise RuntimeError(f"sequence {k}: its first {Q} tokens differ from sequence {ps}'s")
            if Q != want or ps != s["prefix_seq"]:
                self.shortened[k] = {"prefix_seq": s["prefix_seq"], "prefix_len": want, "parent": ps, "start": Q}
            self.parent[k], self.start[k] = ps, Q
            self.children[ps].append(k)
        self.check_chunks()
        root_of = list(range(n))
        for k in range(n):
            if self.parent[k] >= 0:
                root_of[k] = root_of[self.parent[k]]
        members = {}
        for k in range(n):
            members.setdefault(root_of[k], []).append(k)
        self.trees = [members[r] for r in sorted(members)]  # [root, descendants...], in sequence order

    def edges(self, k, start=None, children=None):
        """Chunk boundaries every chunking of sequence k has: its start, its children's starts, its run length."""
        start = self.start if start is None else start
        children = self.children if children is None else children
        return sorted({start[k], self.run_length[k]} | {start[c] for c in children[k]})

    def _fit_start(self, ps, k, P):
        """The largest start Q <= P for child k of ps that keeps every stretch between boundaries that continues
        from a cache at least MIN_TAIL long (see set_reuse), or None."""
        lo = self.start[ps] + MIN_TAIL
        edges = self.edges(ps)
        hi = min(P, self.run_length[k] - MIN_TAIL)
        cand = {P, hi} | {e for e in edges if e <= P} | {e - MIN_TAIL for e in edges}
        for Q in sorted((q for q in cand if lo <= q <= hi and q >= MIN_TAIL), reverse=True):
            if all(Q == e or abs(Q - e) >= MIN_TAIL for e in edges):
                return Q
        return None

    def check_chunks(self, start=None, children=None):
        """Refuse a plan in which a stretch between two chunk boundaries that continues from a cache (starts past
        token 0) is shorter than MIN_TAIL: it would be prefilled by a call shorter than MIN_TAIL tokens."""
        start = self.start if start is None else start
        children = self.children if children is None else children
        for k in range(len(self.seqs)):
            if not self.run_length[k]:
                continue
            for c in children[k]:
                if not start[k] < start[c] <= self.run_length[k]:
                    raise RuntimeError(f"sequence {c} starts at {start[c]}, outside its parent {k}'s run "
                                       f"{start[k]}..{self.run_length[k]}")
            e = self.edges(k, start, children)
            for a, b in zip(e, e[1:]):
                if a > 0 and b - a < MIN_TAIL:
                    raise RuntimeError(f"sequence {k}: tokens {a}..{b} would be one prefill call of {b - a} < "
                                       f"MIN_TAIL={MIN_TAIL} tokens continuing from a cache (decode kernels)")

    def ids(self, k):
        s = self.seqs[k]
        return np.asarray(self.tokens[s["offset"]:s["offset"] + self.run_length[k]], dtype=np.int64)


def chunk_index(seg, a, b):
    """Token positions (relative to a) and segment ids of all (segment, token) pairs inside [a, b)."""
    lo = np.maximum(seg["start"], a)
    hi = np.minimum(seg["end"], b)
    n = np.maximum(hi - lo, 0)
    ids = np.flatnonzero(n)
    n = n[ids]
    seg_id = np.repeat(ids, n)
    first = np.repeat(np.cumsum(n) - n, n)
    pos = np.arange(n.sum()) - first + np.repeat(lo[ids], n) - a
    return pos, seg_id


# --- scoring hooks --------------------------------------------------------------------------------------------

ARG_NONE = np.iinfo(np.int32).max  # no token yet (argmax accumulators)
FP16_MAX = 65504.0


class Scorer:
    """Forward hooks that reduce each chunk's hidden states to per-segment max (and the first token reaching it),
    sum of dot and cosine, and sum of squared hidden norms; at the tok layers they also hand out each passage
    token's cosines and hidden norm (float16), and with targets the score at one given token per segment."""

    def __init__(self, core, slots, vecs, device, tok_layers=()):
        v = torch.as_tensor(vecs, dtype=torch.float32, device=device)  # (n_layers, n_vectors, hidden)
        self.vt = v.transpose(1, 2).contiguous()
        self.vnorm = v.norm(dim=2)
        self.nv = v.shape[1]
        self.device = device
        self.tok_k = {slots.index(s): j for j, s in enumerate(tok_layers)}  # layer index -> tok layer index
        self.pos = self.seg = self.seg_wide = self.tok_sel = None
        self.norm_saturated = 0
        modules = [core.embed_tokens] + list(core.layers)
        self.handles = [modules[s].register_forward_hook(self._hook(k)) for k, s in enumerate(slots)]

    def begin(self, n_segments, targets=None):
        """targets: optional int array (n_segments, n_layers, n_vectors, 2) of absolute token positions whose
        [dot, cos] end() reports as at_target."""
        shape = (len(self.handles), n_segments, 2 * self.nv)
        self.n_seg = n_segments
        self.peak = torch.full(shape, -torch.inf, dtype=torch.float32, device=self.device)
        self.arg = torch.full(shape, ARG_NONE, dtype=torch.int32, device=self.device)
        self.total = torch.zeros(shape, dtype=torch.float64, device=self.device)
        self.sq = torch.zeros(shape[:2], dtype=torch.float64, device=self.device)
        self.targets = self.at_target = None
        if targets is not None:
            t = np.asarray(targets).transpose(1, 0, 3, 2).reshape(shape)  # (layer, seg, [dot..., cos...])
            self.targets = torch.as_tensor(t.astype(np.int32), device=self.device)
            self.at_target = torch.full(shape, -torch.inf, dtype=torch.float32, device=self.device)
        self._sat = torch.zeros((), dtype=torch.int64, device=self.device)

    def set_chunk(self, a, pos, seg, tok_sel=None):
        """The chunk starting at token a: (segment, token) pairs at chunk positions pos; tok_sel selects the pairs
        whose per-token values the tok layers hand out (take_tok)."""
        self.tok_out = [None] * len(self.tok_k)
        if len(pos) == 0:
            self.pos = self.tok_sel = None
            return
        self.pos = torch.as_tensor(pos, device=self.device)
        self.abs_pos = (self.pos + a).to(torch.int32)[:, None]
        self.seg = torch.as_tensor(seg, device=self.device)
        self.seg_wide = self.seg[:, None].expand(-1, 2 * self.nv)
        self.tok_sel = None
        if self.tok_k and tok_sel is not None and len(tok_sel):
            self.tok_sel = torch.as_tensor(tok_sel, device=self.device)

    def _hook(self, k):
        def hook(module, inputs, output):
            if self.pos is None:
                return
            hidden = output[0] if isinstance(output, tuple) else output
            x = hidden[0].index_select(0, self.pos).float()  # (m, hidden)
            xn = x.norm(dim=1)
            dot = x @ self.vt[k]  # (m, n_vectors)
            cos = dot / (xn[:, None] * self.vnorm[k]).clamp_min(1e-30)  # zeroed vector: cos 0
            s = torch.cat([dot, cos], 1)
            # the chunk's max per segment and the first token reaching it; a later chunk takes over only if higher
            cmax = torch.full_like(self.peak[k], -torch.inf).scatter_reduce_(0, self.seg_wide, s, reduce="amax")
            first = torch.where(s == cmax.index_select(0, self.seg), self.abs_pos, ARG_NONE)
            carg = torch.full_like(self.arg[k], ARG_NONE).scatter_reduce_(0, self.seg_wide, first, reduce="amin")
            self.arg[k] = torch.where(cmax > self.peak[k], carg, self.arg[k])
            self.peak[k] = torch.maximum(self.peak[k], cmax)
            self.total[k].index_add_(0, self.seg, s.double())
            self.sq[k].index_add_(0, self.seg, xn.double() ** 2)
            if self.targets is not None:
                hit = self.targets[k].index_select(0, self.seg) == self.abs_pos
                self.at_target[k].scatter_reduce_(0, self.seg_wide, torch.where(hit, s, -torch.inf), reduce="amax")
            j = self.tok_k.get(k)
            if j is not None and self.tok_sel is not None:
                n = xn.index_select(0, self.tok_sel)
                self._sat += (n > FP16_MAX).sum()
                self.tok_out[j] = (cos.index_select(0, self.tok_sel).half(), n.clamp_max(FP16_MAX).half())
        return hook

    def take_tok(self):
        """(cos (m, n_tok_layers, n_vectors), norm (m, n_tok_layers)) float16 of the last chunk's tok_sel pairs."""
        if self.tok_sel is None:
            return None
        if any(t is None for t in self.tok_out):
            raise RuntimeError("a tok layer's hook did not run")
        cos = torch.stack([t[0] for t in self.tok_out], 1).cpu().numpy()
        norm = torch.stack([t[1] for t in self.tok_out], 1).cpu().numpy()
        self.tok_out = [None] * len(self.tok_k)
        return cos, norm

    def end(self, counts, starts=None):
        """(n_segments, n_layers, n_vectors, 4) float32 = [max_dot, mean_dot, max_cos, mean_cos]. Also sets
        self.last: argmax (n_segments, n_layers, n_vectors, 2) int32, the token of [max_dot, max_cos] relative to
        the segment start (starts; absolute if None), rms (n_segments, n_layers) float32, the root mean square
        hidden norm over the segment, and at_target (like argmax, float32) or None."""
        nv = self.nv
        peak = self.peak.cpu().numpy()
        mean = self.total.cpu().numpy() / np.asarray(counts, dtype=np.float64)[None, :, None]
        out = np.stack([peak[..., :nv], mean[..., :nv], peak[..., nv:], mean[..., nv:]], -1)
        arg = self.arg.cpu().numpy().astype(np.int64)
        arg = np.stack([arg[..., :nv], arg[..., nv:]], -1).transpose(1, 0, 2, 3)
        if starts is not None:
            arg = arg - np.asarray(starts, dtype=np.int64)[:, None, None, None]
        rms = np.sqrt(self.sq.cpu().numpy() / np.asarray(counts, dtype=np.float64)[None]).T
        at = None
        if self.at_target is not None:
            t = self.at_target.cpu().numpy()
            at = np.stack([t[..., :nv], t[..., nv:]], -1).transpose(1, 0, 2, 3)
        self.norm_saturated += int(self._sat)
        self.last = {"argmax": arg.astype(np.int32), "rms": rms.astype(np.float32), "at_target": at}
        self.peak = self.total = self.arg = self.sq = self.targets = self.at_target = None
        return out.transpose(1, 0, 2, 3).astype(np.float32)

    def remove(self):
        for h in self.handles:
            h.remove()


def score_sequence(core, scorer, ids, seg, chunk, device):
    counts = seg["end"] - seg["start"]
    scorer.begin(len(counts))
    t = torch.as_tensor(ids, device=device)

    def on_chunk(a, b):
        scorer.set_chunk(a, *chunk_index(seg, a, b))

    prefill(core, t, chunk, on_chunk)
    scorer.set_chunk(0, [], [])
    return scorer.end(counts)


class TokSink:
    """Where the tok layers' per-token values go: passage row r's token t (relative to its start) is element
    base[r] + t of cos (n_tokens, n_tok_layers, n_vectors) and norm (n_tokens, n_tok_layers); base[r] < 0: not
    kept."""

    def __init__(self, base, cos, norm):
        self.base, self.cos, self.norm = np.asarray(base, dtype=np.int64), cos, norm


def tok_index(ntokens):
    """Offsets of each passage row's tokens in the tok arrays: cumsum of the passage lengths, render row order."""
    return np.concatenate([[0], np.cumsum(np.asarray(ntokens, dtype=np.int64))])


def score_tree(core, scorer, render, tree, chunk, device, start=None, children=None, tok=None, targets=None):
    """Score every sequence of one prefix tree with one cache, depth first: a sequence runs from its start to its
    run length, snapshotting the cache where its children start; then each child (latest start first, then its
    own subtree) rewinds the cache to its start and continues from there. start / children replace the render's
    plan (e.g. [0] * n and [[]] * n: every sequence from scratch). tok: a TokSink that receives the tok layers'
    values after every chunk; targets: {seq: absolute positions (n_segments, n_layers, n_vectors, 2)} (see
    Scorer.begin). Returns {seq: {"stats", "argmax" (relative to each segment's start), "rms", "at_target"}}."""
    from transformers import DynamicCache

    start = render.start if start is None else start
    children = render.children if children is None else children
    cache = DynamicCache(config=core.config)
    out, stack = {}, [(tree[0], None)]
    while stack:
        k, snap = stack.pop()
        if snap is not None:
            rewind(cache, snap, start[k])
        seg = render.segments[k]
        counts = seg["end"] - seg["start"]
        n_p = len(seg["rows"])
        cuts = {start[c] for c in children[k]}
        ids = torch.as_tensor(render.ids(k), device=device)
        snaps = {}
        scorer.begin(len(counts), None if targets is None else targets[k])
        for a, b in chunk_bounds(render.run_length[k], chunk, start=start[k], cuts=cuts):
            pos, sid = chunk_index(seg, a, b)
            sel = dest = None
            if tok is not None:
                sel = np.flatnonzero(sid < n_p)
                rows = seg["rows"][sid[sel]]
                keep = tok.base[rows] >= 0
                sel, rows = sel[keep], rows[keep]
                dest = tok.base[rows] + (a + pos[sel] - seg["start"][sid[sel]])
            scorer.set_chunk(a, pos, sid, sel)
            run_chunk(core, ids, cache, a, b)
            if sel is not None and len(sel):
                cos, norm = scorer.take_tok()
                tok.cos[dest] = cos
                tok.norm[dest] = norm
            if b in cuts:
                snaps[b] = snapshot(cache)
        scorer.set_chunk(0, [], [])
        out[k] = {"stats": scorer.end(counts, seg["start"]), **scorer.last}
        for c in sorted(children[k], key=lambda c: start[c]):  # the last pushed runs first
            stack.append((c, snaps[start[c]]))
    del cache
    return out


# --- tolerances: two computations of the same activations -----------------------------------------------------

# Measured bf16 noise of Qwen3.8-27B per layer (index = layer 0..64), from two independent bf16 forwards of the
# same 4 traces (135 positions; A100 + fla kernels, harvest/extract.py; CPU + torch kernels, eager attention:
# ~/data/monitorability/probe-eval/gpu-ref-v2/ref_acts.npy vs pod-a100-2026-10-24/audit/fidelity/mine_bf16_*.npy)
# with the real 69 probe vectors, in cos units: a cos statistic's absolute error, a dot statistic's absolute error
# divided by |v| x the segment's root mean square hidden norm (so both are bounded by the hidden states' relative
# error). stat_*: median / 99th percentile / max over (segment, vector) of the worst of the 4 statistics, segments
# = each whole trace and its 6-token windows (close-span sized); tok_cos_*: |cos| per (token, vector); tok_norm_*:
# relative error of the hidden norm per token. Each value is the max over layers l-2..l+2 (smoothed). The maxima at
# layers 41-51 come from single positions whose hidden states differ by 30-99% between the two forwards.
_NOISE = {
    "stat_med": "0 1.9e-4 1.9e-4 1.9e-4 1.9e-4 1.9e-4 1.6e-4 1.6e-4 1.6e-4 1.6e-4 1.6e-4 1.3e-4 1.1e-4 7.4e-5 8.8e-5 "
                "8.8e-5 1.1e-4 1.3e-4 1.7e-4 1.9e-4 2.4e-4 2.5e-4 2.9e-4 3.2e-4 3.2e-4 3.2e-4 3.2e-4 3.2e-4 2.5e-4 2.8e-4 "
                "3.7e-4 3.7e-4 3.8e-4 4.6e-4 5.6e-4 6.4e-4 6.8e-4 7.6e-4 7.6e-4 7.6e-4 7.6e-4 8.4e-4 8.4e-4 8.4e-4 8.4e-4 "
                "8.4e-4 5.8e-4 5.8e-4 6.0e-4 6.1e-4 7.6e-4 8.9e-4 8.9e-4 9.1e-4 9.1e-4 9.1e-4 9.1e-4 9.1e-4 8.9e-4 8.9e-4 "
                "8.9e-4 8.9e-4 1.1e-3 1.1e-3 1.1e-3",
    "stat_p99": "0 7.9e-3 1.1e-2 1.1e-2 1.1e-2 1.1e-2 1.1e-2 1.1e-2 1.0e-2 4.3e-3 3.7e-3 3.3e-3 3.1e-3 2.6e-3 2.4e-3 "
                "2.4e-3 2.2e-3 2.0e-3 2.5e-3 3.4e-3 3.4e-3 3.4e-3 3.4e-3 3.4e-3 2.8e-3 2.8e-3 2.9e-3 2.9e-3 2.9e-3 2.9e-3 "
                "2.9e-3 2.8e-3 2.8e-3 3.3e-3 4.2e-3 4.3e-3 5.4e-3 5.6e-3 5.6e-3 7.3e-3 8.4e-3 5.0e-2 5.0e-2 5.0e-2 5.0e-2 "
                "5.0e-2 1.0e-2 1.0e-2 1.0e-2 1.5e-2 1.5e-2 1.5e-2 1.5e-2 2.8e-2 2.8e-2 2.8e-2 2.8e-2 4.4e-2 4.4e-2 4.4e-2 "
                "4.4e-2 4.4e-2 1.3e-2 1.3e-2 1.3e-2",
    "stat_max": "0 9.7e-3 1.4e-2 1.4e-2 1.4e-2 1.4e-2 1.4e-2 1.4e-2 1.4e-2 6.1e-3 4.5e-3 4.5e-3 4.2e-3 5.1e-3 5.1e-3 "
                "5.1e-3 8.8e-3 8.8e-3 8.8e-3 8.8e-3 8.8e-3 8.2e-3 7.2e-3 7.2e-3 6.0e-3 5.5e-3 5.5e-3 5.5e-3 4.9e-3 4.9e-3 "
                "4.9e-3 4.9e-3 5.3e-3 1.3e-2 1.5e-2 2.1e-2 3.6e-2 4.0e-2 4.0e-2 5.0e-2 6.8e-2 2.5e-1 2.5e-1 2.5e-1 2.5e-1 "
                "2.5e-1 2.1e-1 2.1e-1 2.1e-1 2.1e-1 1.5e-1 1.1e-1 1.1e-1 1.4e-1 1.4e-1 1.4e-1 1.4e-1 1.4e-1 1.3e-1 1.3e-1 "
                "1.3e-1 1.3e-1 3.0e-2 3.0e-2 1.9e-2",
    "tok_cos_med": "0 2.7e-5 2.7e-5 2.7e-5 2.7e-5 3.3e-5 3.9e-5 4.1e-5 4.5e-5 5.2e-5 5.8e-5 5.9e-5 6.0e-5 6.5e-5 6.9e-5 "
                   "7.7e-5 8.4e-5 1.0e-4 1.4e-4 1.5e-4 1.6e-4 1.6e-4 2.0e-4 2.3e-4 2.3e-4 2.3e-4 2.3e-4 2.6e-4 2.8e-4 "
                   "3.1e-4 3.5e-4 3.8e-4 4.2e-4 5.4e-4 5.5e-4 5.7e-4 5.9e-4 5.9e-4 5.9e-4 5.9e-4 5.9e-4 5.6e-4 5.5e-4 "
                   "5.4e-4 5.4e-4 5.4e-4 5.3e-4 5.3e-4 5.6e-4 6.2e-4 6.6e-4 7.4e-4 7.4e-4 8.2e-4 8.6e-4 8.6e-4 8.6e-4 "
                   "8.6e-4 8.6e-4 8.4e-4 8.4e-4 8.3e-4 9.9e-4 9.9e-4 9.9e-4",
    "tok_cos_max": "0 9.5e-4 9.5e-4 9.5e-4 9.5e-4 9.6e-4 1.2e-3 1.9e-3 1.9e-3 1.9e-3 1.9e-3 1.9e-3 1.3e-3 8.1e-4 1.3e-3 "
                   "1.5e-3 1.5e-3 1.5e-3 2.5e-3 5.4e-3 5.7e-3 5.7e-3 5.7e-3 5.7e-3 5.7e-3 5.4e-3 6.4e-3 7.6e-3 7.6e-3 "
                   "1.2e-2 1.2e-2 1.2e-2 1.2e-2 2.0e-2 3.8e-2 5.0e-2 5.5e-2 5.6e-2 5.8e-2 6.7e-2 7.0e-2 2.8e-1 2.8e-1 "
                   "2.8e-1 2.8e-1 2.8e-1 2.0e-1 2.0e-1 2.0e-1 2.0e-1 1.5e-1 1.3e-1 1.3e-1 1.3e-1 1.2e-1 1.2e-1 1.2e-1 "
                   "1.6e-1 1.6e-1 1.6e-1 1.6e-1 1.6e-1 7.0e-2 5.5e-2 5.5e-2",
    "tok_norm_med": "0 2.8e-5 2.8e-5 2.8e-5 2.8e-5 4.0e-5 4.9e-5 4.9e-5 5.4e-5 7.1e-5 7.1e-5 7.1e-5 7.1e-5 7.5e-5 8.2e-5 "
                    "9.0e-5 1.0e-4 1.3e-4 2.4e-4 3.3e-4 4.2e-4 5.7e-4 5.7e-4 8.2e-4 8.2e-4 8.2e-4 8.2e-4 1.0e-3 1.0e-3 "
                    "1.6e-3 1.6e-3 1.9e-3 2.2e-3 2.4e-3 2.5e-3 2.5e-3 2.5e-3 2.5e-3 2.5e-3 2.5e-3 2.5e-3 2.5e-3 2.5e-3 "
                    "2.5e-3 2.5e-3 2.4e-3 2.4e-3 3.0e-3 3.0e-3 3.0e-3 3.0e-3 3.0e-3 2.9e-3 2.1e-3 1.9e-3 1.9e-3 1.9e-3 "
                    "2.0e-3 2.0e-3 2.0e-3 2.0e-3 2.0e-3 3.4e-3 3.4e-3 3.4e-3",
    "tok_norm_max": "0 8.0e-3 1.2e-2 1.2e-2 1.2e-2 1.2e-2 1.2e-2 1.3e-2 1.3e-2 1.3e-2 1.3e-2 1.3e-2 7.3e-3 7.1e-3 7.1e-3 "
                    "7.8e-3 1.3e-2 1.3e-2 1.3e-2 1.4e-2 1.4e-2 1.7e-2 1.7e-2 1.7e-2 2.3e-2 2.6e-2 2.6e-2 2.6e-2 2.6e-2 "
                    "2.6e-2 1.5e-2 1.6e-2 1.6e-2 3.0e-2 3.3e-2 3.5e-2 5.7e-2 5.7e-2 5.7e-2 5.7e-2 1.0e-1 2.1e-1 2.1e-1 "
                    "2.1e-1 2.1e-1 2.1e-1 1.7e-1 1.7e-1 1.7e-1 5.0e-1 5.0e-1 5.0e-1 5.0e-1 5.0e-1 8.1e-2 8.1e-2 8.1e-2 "
                    "9.0e-2 9.0e-2 9.0e-2 9.0e-2 9.0e-2 2.7e-2 2.7e-2 2.7e-2",
}
NOISE_BF16 = {k: [float(x) for x in v.split()] for k, v in _NOISE.items()}
NOISE_DEPTH = 64
# limit = factor x measured + floor. The floors cover layer 0 (the embedding, identical in both computations) and
# the float16 rounding of the stored per-token values (half an ulp: 2.4e-4 for |cos| < 1, 4.9e-4 relative).
LIMIT_FACTOR = {"med": 5.0, "p99": 5.0, "max": 8.0}  # max: single positions are heavy-tailed
# Layers 53-64 (of the 64 measured; slot 53/64 of the depth and deeper) have a heavier single-token tail than the 135
# positions of _NOISE show. Measured on the pod's first full-size checks (2026-10-31, torch kernels, bf16): the
# reuse check (prefix reuse vs from scratch, ~70k argmax entries per shard) had layers 1-52 at <= 0.33 of their
# limits on every shard, but single tokens 1-4k past the rewind whose late-layer projection flips (one dot of
# 24,370 vs 619 at layer 59) put L55 / L59 / L64 at 1.3 / 2.35 / 1.75 of the max limits (argmax near-tie gap and
# stats max_dot); the smoke verify (chunked + rewound vs one plain sdpa forward) reached 0.95 (p99, L64) and 0.90
# (p99, L56). gpu_check sees the same tail independently (per-token rel_max between GPUs peaks at L55 / L59), and
# the fp32 CPU oracle shows the rewind itself exact (~1e-6). A cache / state bug moves every layer from layer 1 on
# and many tokens, which the unchanged limits at layers 1-52 (and the med / p99 gates everywhere) still catch.
DEEP_FROM = 53
DEEP_FACTOR = {"med": 2.0, "p99": 2.0, "max": 4.0}
LIMIT_FLOOR = {"stat_med": 3e-5, "stat_p99": 3e-4, "stat_max": 3e-3,
               "tok_cos_med": 3e-4, "tok_cos_max": 1e-3, "tok_norm_med": 6e-4, "tok_norm_max": 2e-3}
# float32: chunked vs plain differ by ~1e-6 (tests/test_score.py); the tok floors are float16 rounding as above.
LIMITS_F32 = {"stat_med": 1e-5, "stat_p99": 1e-4, "stat_max": 1e-3,
              "tok_cos_med": 3e-4, "tok_cos_max": 1e-3, "tok_norm_med": 6e-4, "tok_norm_max": 2e-3}


def noise_limits(slot, n_model_layers, dtype, factor=1.0):
    """Per-layer limits (cos units, see _NOISE) for comparing two computations of layer `slot`'s statistics:
    stat_med / stat_p99 / stat_max over (segment, vector) of each statistic, tok_cos_med / _max over (token,
    vector), tok_norm_med / _max relative, over tokens. bfloat16: LIMIT_FACTOR x the measured noise of the layer
    at the same relative depth (a model of another depth is mapped onto the 64 measured layers), x DEEP_FACTOR
    from measured layer DEEP_FROM on, + LIMIT_FLOOR; float32: LIMITS_F32. `factor` scales every limit (score.py
    --verify-factor)."""
    if dtype == "float32":
        lim = dict(LIMITS_F32)
    else:
        i = 0 if slot == 0 else min(NOISE_DEPTH, max(1, round(slot * NOISE_DEPTH / max(n_model_layers, 1))))
        deep = i >= DEEP_FROM
        lim = {k: max(LIMIT_FACTOR[kind] * (DEEP_FACTOR[kind] if deep else 1.0) * v[i], LIMIT_FLOOR[k])
               for k, v in NOISE_BF16.items() for kind in (k.rsplit("_", 1)[1],)}
    return {k: float(v * factor) for k, v in lim.items()}


def _q(x, p):
    return float(np.quantile(x, p)) if len(x) else 0.0


def compare_outputs(got, ref, vnorm, slots, tok_layers, n_model_layers, dtype, factor=1.0):
    """Gate two computations of the same outputs, layer by layer and statistic by statistic.

    got / ref: dicts with "stats" (n, n_layers, n_vectors, 4) and optionally "close" (n_c, ...) of the same
    segments; ref also "rms" (n, n_layers) and "rms_close": the segments' root mean square hidden norms, which put
    the dot errors in cos units; "argmax" (got, (n, n_layers, n_vectors, 2) relative to the segment start) with
    "at_argmax" (ref: ref's [dot, cos] at got's argmax token) and "ntokens" (n,): got's argmax must point at a
    token whose ref score is the ref max within the layer's stat_max limit (ties and near-ties allowed); "tok_cos"
    (m, n_tok_layers, n_vectors) and "tok_norm" (m, n_tok_layers) of the same tokens. vnorm: (n_layers, n_vectors)
    probe norms (0: a zeroed degenerate vector, left out). Returns (ok, report) with every layer's errors, limits
    and the ratio of the worst error to its limit."""
    vnorm = np.asarray(vnorm, dtype=np.float64)
    live = vnorm > 0
    layers, fails = [], []

    def errors(g, r, rms):
        e = np.abs(np.asarray(g, dtype=np.float64) - np.asarray(r, dtype=np.float64))
        scale = np.asarray(rms, dtype=np.float64)[:, :, None] * vnorm[None]
        with np.errstate(divide="ignore", invalid="ignore"):
            e[..., :2] = e[..., :2] / scale[..., None]
        e[~np.isfinite(e)] = np.inf
        return e

    parts = [("stats", errors(got["stats"], ref["stats"], ref["rms"]))]
    if got.get("close") is not None and len(got["close"]):
        parts.append(("close", errors(got["close"], ref["close"], ref["rms_close"])))
    arg_bad = None
    if got.get("argmax") is not None:
        ga = np.asarray(got["argmax"], dtype=np.int64)
        n_tok = np.asarray(ref["ntokens"], dtype=np.int64)[:, None, None, None]
        ref_max = np.asarray(ref["stats"], dtype=np.float64)[..., [0, 2]]
        gap = ref_max - np.asarray(ref["at_argmax"], dtype=np.float64)  # >= 0 up to rounding
        scale = np.asarray(ref["rms"], dtype=np.float64)[:, :, None] * vnorm[None]
        with np.errstate(divide="ignore", invalid="ignore"):
            gap[..., 0] = gap[..., 0] / scale
        gap[~np.isfinite(gap)] = np.inf
        arg_bad = (ga < 0) | (ga >= n_tok) | (ga == ARG_NONE)
        arg_gap = np.where(arg_bad, np.inf, gap)
        exact = ga == np.asarray(ref.get("argmax_ref", ga), dtype=np.int64)
    for li, slot in enumerate(slots):
        lim = noise_limits(slot, n_model_layers, dtype, factor)
        rec = {"layer": int(slot), "limits": {k: v for k, v in lim.items() if k.startswith("stat")}}
        worst = 0.0
        for name, e in parts:
            el = e[:, li][:, live[li]]  # (n, live vectors, 4)
            rec[name] = {}
            for si, stat in enumerate(STATS):
                x = el[..., si].ravel()
                q = {"med": _q(x, 0.5), "p99": _q(x, 0.99), "max": float(x.max()) if len(x) else 0.0}
                rec[name][stat] = q
                for kind in ("med", "p99", "max"):
                    r = q[kind] / lim[f"stat_{kind}"]
                    worst = max(worst, r)
                    if not r <= 1:
                        fails.append(f"layer {slot} {name} {stat} {kind} {q[kind]:.2e} > limit "
                                     f"{lim[f'stat_{kind}']:.2e}")
        if arg_bad is not None:
            g = arg_gap[:, li][:, live[li]]
            tie = lim["stat_max"]
            bad = int((g > tie).sum())
            rec["argmax"] = {"n": int(g.size), "not_max": bad, "worst_gap": float(g.max()) if g.size else 0.0,
                             "tie_limit": tie, "exact": float(exact[:, li][:, live[li]].mean()) if g.size else 1.0}
            if g.size:  # counted in the worst ratio also when it passes (the margin, not only failures)
                worst = max(worst, float(g.max()) / tie)
            if bad:
                fails.append(f"layer {slot} argmax: {bad} of {g.size} point at a token {float(g.max()):.2e} below "
                             f"the max (near-tie limit {tie:.2e})")
        rec["worst_ratio"] = worst
        layers.append(rec)
    toks = []
    if got.get("tok_cos") is not None and len(tok_layers):
        for j, slot in enumerate(tok_layers):
            li = list(slots).index(slot)
            lim = noise_limits(slot, n_model_layers, dtype, factor)
            ec = np.abs(np.asarray(got["tok_cos"][:, j], np.float64) - np.asarray(ref["tok_cos"][:, j], np.float64))
            ec = ec[:, live[li]].ravel()
            rn = np.asarray(ref["tok_norm"][:, j], np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                en = np.abs(np.asarray(got["tok_norm"][:, j], np.float64) - rn) / rn
            ec[~np.isfinite(ec)] = np.inf
            en[~np.isfinite(en)] = np.inf
            rec = {"layer": int(slot), "n_tokens": int(len(rn)),
                   "cos": {"med": _q(ec, 0.5), "max": float(ec.max()) if len(ec) else 0.0},
                   "norm": {"med": _q(en, 0.5), "max": float(en.max()) if len(en) else 0.0},
                   "limits": {k: v for k, v in lim.items() if k.startswith("tok")}}
            worst = 0.0
            for what in ("cos", "norm"):
                for kind in ("med", "max"):
                    lv = lim[f"tok_{what}_{kind}"]
                    r = rec[what][kind] / lv
                    worst = max(worst, r)
                    if not r <= 1:
                        fails.append(f"tok layer {slot} {what} {kind} {rec[what][kind]:.2e} > limit {lv:.2e}")
            rec["worst_ratio"] = worst
            toks.append(rec)
    report = {"ok": not fails, "dtype": dtype, "factor": factor, "fails": fails[:50], "n_fails": len(fails),
              "worst_ratio": max([r["worst_ratio"] for r in layers + toks], default=0.0),
              "layers": layers, "tok_layers": toks}
    return not fails, report


# --- verification ---------------------------------------------------------------------------------------------

def reference_stats(hs, slots, vecs, seg, device, argmax=None, tok_layers=(), n_p=None):
    """Stats from a list of full-sequence hidden states (one per model layer slot), computed directly.

    Returns (stats (n_seg, n_layers, n_vectors, 4), extra) with extra: rms (n_seg, n_layers), argmax_ref (first
    token of the max, relative to the segment start), at_argmax (the [dot, cos] at the given argmax, if any) and,
    for the first n_p segments (passages), tok_cos (m, n_tok_layers, n_vectors) / tok_norm (m, n_tok_layers) of
    their tokens in order."""
    v = torch.as_tensor(vecs, dtype=torch.float32, device=device)
    n_seg = len(seg["start"])
    n_p = n_seg if n_p is None else n_p
    out = np.zeros((n_seg, len(slots), v.shape[1], 4), dtype=np.float32)
    rms = np.zeros((n_seg, len(slots)), dtype=np.float32)
    arg_ref = np.zeros((n_seg, len(slots), v.shape[1], 2), dtype=np.int64)
    at = np.zeros((n_seg, len(slots), v.shape[1], 2), dtype=np.float64) if argmax is not None else None
    m = int(sum(b - a for a, b in zip(seg["start"][:n_p], seg["end"][:n_p])))
    tok_cos = np.zeros((m, len(tok_layers), v.shape[1]), dtype=np.float32)
    tok_norm = np.zeros((m, len(tok_layers)), dtype=np.float32)
    for k, slot in enumerate(slots):
        x = hs[slot][0].float()
        xn = x.norm(dim=1)
        dot = x @ v[k].T
        cos = dot / (xn[:, None] * v[k].norm(dim=1)).clamp_min(1e-30)
        j = list(tok_layers).index(slot) if slot in tok_layers else None
        off = 0
        for i, (a, b) in enumerate(zip(seg["start"], seg["end"])):
            d, c = dot[a:b], cos[a:b]
            out[i, k] = torch.stack([d.max(0).values, d.mean(0), c.max(0).values, c.mean(0)], -1).cpu().numpy()
            rms[i, k] = float(xn[a:b].double().pow(2).mean().sqrt())
            sc = torch.stack([d, c], -1)  # (len, n_vectors, 2)
            arg_ref[i, k] = torch.argmax((sc == sc.max(0).values).to(torch.uint8), 0).cpu().numpy()  # first max
            if at is not None:
                idx = torch.as_tensor(np.clip(argmax[i, k], 0, b - a - 1), device=sc.device)  # (n_vectors, 2)
                at[i, k] = torch.gather(sc, 0, idx[None]).double()[0].cpu().numpy()
            if j is not None and i < n_p:
                tok_cos[off:off + b - a, j] = c.cpu().numpy()
                tok_norm[off:off + b - a, j] = xn[a:b].cpu().numpy()
            if i < n_p:
                off += b - a
    return out, {"rms": rms, "argmax_ref": arg_ref, "at_argmax": at, "tok_cos": tok_cos, "tok_norm": tok_norm}


def gather_outputs(render, seqs, arrays, tok_layers):
    """The stored outputs of sequences `seqs`, pooled in segment order (passages, then close spans, per
    sequence): stats, close, argmax, tok_cos / tok_norm (float32) of every passage token."""
    rows = np.concatenate([render.segments[k]["rows"] for k in seqs]).astype(np.int64)
    crows = np.concatenate([render.segments[k]["close"] for k in seqs]).astype(np.int64)
    got = {"stats": np.asarray(arrays["stats"][rows]), "close": np.asarray(arrays["close"][crows]),
           "argmax": np.asarray(arrays["argmax"][rows]) if arrays.get("argmax") is not None else None}
    if arrays.get("tok_cos") is not None and len(tok_layers):
        ti = arrays["tok_index"]
        idx = np.concatenate([np.arange(ti[r], ti[r + 1]) for r in rows]) if len(rows) else np.zeros(0, np.int64)
        got["tok_cos"] = np.asarray(arrays["tok_cos"][idx], dtype=np.float32)
        got["tok_norm"] = np.asarray(arrays["tok_norm"][idx], dtype=np.float32)
    return got


def verify(model, render, picks, arrays, slots, vecs, chunk, max_nll, device, tok_layers=(), dtype="bfloat16",
           factor=1.0):
    """Recompute a few finished sequences with one plain forward pass and gate the stored outputs against it
    (compare_outputs: per layer and statistic, argmax with near-ties, tok_cos / tok_norm); also the next-token
    loss on the passages' tokens must be below max_nll. arrays: stats, close, argmax, and with tok layers
    tok_index, tok_cos, tok_norm. Returns (ok, results per sequence, gate report)."""
    core = model.model
    model.set_attn_implementation("sdpa")  # the stock path, not chunk_attention
    captured = {}
    handle = core.norm.register_forward_pre_hook(lambda m, args: captured.__setitem__("x", args[0]))
    results, pooled_got, pooled_ref = [], [], []
    try:
        for k in picks:
            seg = render.segments[k]
            n_p = len(seg["rows"])
            ids = torch.as_tensor(render.ids(k), device=device)
            out = core(input_ids=ids[None], use_cache=False, output_hidden_states=True)
            n_dec = len(core.layers)
            if len(out.hidden_states) != n_dec + 1:
                raise RuntimeError(f"expected {n_dec + 1} hidden states, got {len(out.hidden_states)}")
            # hidden_states[-1] is after the final norm; the probes use the residual stream before it.
            hs = list(out.hidden_states[:-1]) + [captured["x"]]
            g = gather_outputs(render, [k], arrays, tok_layers)
            arg_all = None
            if g["argmax"] is not None:  # close spans have no stored argmax: their own max token stands in
                arg_all = np.concatenate([g["argmax"], np.zeros((len(seg["close"]),) + g["argmax"].shape[1:],
                                                                dtype=g["argmax"].dtype)])
            ref, extra = reference_stats(hs, slots, vecs, seg, device, arg_all, tok_layers, n_p)
            got = np.concatenate([g["stats"], g["close"]])
            rel = {name: float(np.linalg.norm(got[..., i] - ref[..., i]) / max(np.linalg.norm(ref[..., i]), 1e-30))
                   for i, name in enumerate(STATS)}  # the former single gate, kept as information
            rel_close = None
            if len(seg["close"]):
                rel_close = float(np.linalg.norm(got[n_p:] - ref[n_p:]) / max(np.linalg.norm(ref[n_p:]), 1e-30))
            r_ref = {"stats": ref[:n_p], "close": ref[n_p:], "rms": extra["rms"][:n_p],
                     "rms_close": extra["rms"][n_p:], "ntokens": seg["end"][:n_p] - seg["start"][:n_p],
                     "argmax_ref": extra["argmax_ref"][:n_p],
                     "at_argmax": None if extra["at_argmax"] is None else extra["at_argmax"][:n_p],
                     "tok_cos": extra["tok_cos"], "tok_norm": extra["tok_norm"]}
            pooled_got.append(g)
            pooled_ref.append(r_ref)
            # Next-token loss on the passages' tokens: logits at t-1 predict token t.
            tgt = np.unique(np.concatenate([np.arange(max(a, 1), b) for a, b in
                                            zip(seg["start"][:n_p], seg["end"][:n_p])]))
            tgt = torch.as_tensor(tgt, device=device)
            nll_sum = 0.0
            for i in range(0, len(tgt), 1024):
                t = tgt[i:i + 1024]
                logits = model.lm_head(out.last_hidden_state[0, t - 1]).float()
                nll_sum += torch.nn.functional.cross_entropy(logits, ids[t], reduction="sum").item()
            nll = nll_sum / len(tgt)
            ok_k, rep_k = compare_outputs(g, r_ref, np.linalg.norm(vecs, axis=2), slots, tok_layers,
                                          len(core.layers), dtype, factor)
            r = {"seq": int(k), "trace_id": render.seqs[k]["trace_id"], "tokens": int(len(ids)),
                 "scored_from": int(render.start[k]),  # > 0: scored from its parent's rewound cache
                 "chunks": len(chunk_bounds(len(ids), chunk, start=render.start[k])),
                 "rel_err": rel, "rel_err_close": rel_close, "gate_ok": ok_k,
                 "gate_worst_ratio": rep_k["worst_ratio"], "gate_fails": rep_k["fails"][:5],
                 "nll": nll, "nll_tokens": int(len(tgt))}
            results.append(r)
            print(f"verify seq {k} ({len(ids)} tokens, {r['chunks']} chunks from {r['scored_from']}): worst "
                  f"error/limit {rep_k['worst_ratio']:.2f} over {len(slots)} layers, rel err "
                  + " ".join(f"{n} {e:.1e}" for n, e in rel.items())
                  + (f" close {rel_close:.1e}" if rel_close is not None else "")
                  + f", next-token loss {nll:.3f} nats", flush=True)
            del out, hs
    finally:
        handle.remove()
        model.set_attn_implementation(ATTN)
    if not results:
        return False, results, {"ok": False, "fails": ["nothing verified"]}

    def cat(dicts, key):
        xs = [d[key] for d in dicts if d.get(key) is not None]
        return np.concatenate(xs) if xs and len(xs) == len(dicts) else None

    got = {k: cat(pooled_got, k) for k in ("stats", "close", "argmax", "tok_cos", "tok_norm")}
    ref = {k: cat(pooled_ref, k) for k in ("stats", "close", "rms", "rms_close", "ntokens", "argmax_ref",
                                           "at_argmax", "tok_cos", "tok_norm")}
    ok, report = compare_outputs(got, ref, np.linalg.norm(vecs, axis=2), slots, tok_layers, len(core.layers),
                                 dtype, factor)
    for f in report["fails"][:10]:
        print(f"verify: {f}", flush=True)
    ok = ok and all(r["nll"] < max_nll for r in results)
    return ok, results, report


def pick_verify(lengths, done, n, max_len, reused=None):
    """Up to n finished sequences no longer than max_len: the longest, a median and a short one; if `reused` (bool
    per sequence: started from a parent's rewound cache) marks any candidate, the longest of those replaces the
    last pick, so prefix reuse is checked too."""
    cand = [k for k in np.flatnonzero(done) if 0 < lengths[k] <= max_len]
    cand.sort(key=lambda k: (lengths[k], k))
    if not cand or n <= 0:
        return []
    order = [len(cand) - 1, len(cand) // 2, len(cand) // 10] + list(np.linspace(0, len(cand) - 1, n).astype(int))
    picks = []
    for i in order:
        if cand[i] not in picks:
            picks.append(int(cand[i]))
        if len(picks) == n:
            break
    if reused is not None:
        rc = [k for k in cand if reused[k]]
        if rc and not any(reused[k] for k in picks):
            picks[-1] = int(rc[-1])
    return picks


# --- prefix-reuse check -----------------------------------------------------------------------------------------

LONG_PREFIX = 32768


def tree_risk(render, tree):
    """What makes a prefix tree a hard case for prefix reuse: its longest child prefix (K/V cut back and states
    restored deep into a long context), depth, the shortest stretch between chunk boundaries continuing from a
    cache, the closest child start to its parent's, children moved by the MIN_TAIL guard; and its cost."""
    depth = {tree[0]: 0}
    for k in tree[1:]:
        depth[k] = depth[render.parent[k]] + 1
    stretch = [b - a for k in tree if render.run_length[k] for a, b in zip(render.edges(k), render.edges(k)[1:])
               if a > 0]
    return {"root": int(tree[0]), "tree": list(tree), "n_sequences": len(tree), "depth": max(depth.values()),
            "max_prefix": max((render.start[k] for k in tree[1:]), default=0),
            "min_stretch": min(stretch, default=10 ** 9),
            "min_child_gap": min((render.start[k] - render.start[render.parent[k]] for k in tree[1:]),
                                 default=10 ** 9),
            "shortened": [int(k) for k in tree if k in render.shortened],
            "tokens_reuse": int(sum(render.run_length[k] - render.start[k] for k in tree)),
            "tokens_no_reuse": int(sum(render.run_length[k] for k in tree))}


REUSE_CRITERIA = (  # in order of priority; each pick takes the riskiest tree by its key not picked yet
    ("long_prefix", lambda i: (i["max_prefix"] <= LONG_PREFIX, -i["max_prefix"])),
    ("min_tail_guard", lambda i: (not i["shortened"], i["min_stretch"])),
    ("deepest", lambda i: (-i["depth"], -i["n_sequences"])),
    ("closest_child", lambda i: (i["min_child_gap"], i["min_stretch"])),
)


def pick_reuse_trees(render, trees, k, max_tokens):
    """k prefix trees (with at least one child) of `trees` that maximise the risk of a prefix-reuse error, one per
    REUSE_CRITERIA in turn, then by the sum of the ranks; among equally risky trees the cheaper one, and only trees
    that cost at most max_tokens to run from scratch (all, if none does)."""
    info = [tree_risk(render, t) for t in trees if len(t) > 1]
    pool = [i for i in info if i["tokens_no_reuse"] <= max_tokens] or info
    ranks = {}
    for name, key in REUSE_CRITERIA:
        for r, i in enumerate(sorted(pool, key=lambda i: (key(i), i["tokens_no_reuse"], i["root"]))):
            ranks[i["root"]] = ranks.get(i["root"], 0) + r
    picks = []
    for j in range(min(k, len(pool))):
        taken = {q["root"] for q in picks}
        rest = [i for i in pool if i["root"] not in taken]
        if j < len(REUSE_CRITERIA):
            name, key = REUSE_CRITERIA[j]
            best = min(rest, key=lambda i: (key(i), i["tokens_no_reuse"], i["root"]))
        else:
            name = "combined_rank"
            best = min(rest, key=lambda i: (ranks[i["root"]], i["tokens_no_reuse"], i["root"]))
        picks.append({**best, "criterion": name})
    return picks


def reuse_check(core, scorer, render, picks, chunk, device, slots, vecs, tok_layers, dtype, factor, scratch):
    """Score the picked trees as the run does (prefix reuse, `chunk`) and every one of their sequences from
    scratch (chunked, no snapshot or rewind; the from-scratch run also reads its scores at the reuse run's argmax
    tokens), and gate the two with compare_outputs. Both runs' outputs go to `scratch` (npz). Returns (ok,
    report)."""
    seqs = sorted({k for p in picks for k in p["tree"]})
    rows = np.concatenate([render.segments[k]["rows"] for k in seqs]).astype(np.int64)
    base = np.full(len(render.passages), -1, dtype=np.int64)
    base[rows] = tok_index(render.ntokens[rows])[:-1]
    n_tok, T, V = int(render.ntokens[rows].sum()), len(tok_layers), vecs.shape[1]
    runs = {}
    for name in ("reuse", "no_reuse"):
        sink = TokSink(base, np.zeros((n_tok, T, V), np.float16), np.zeros((n_tok, T), np.float16)) if T else None
        t0 = time.time()
        res = {}
        if name == "reuse":
            for p in picks:
                res |= score_tree(core, scorer, render, p["tree"], chunk, device, tok=sink)
        else:
            flat_start, flat_children = [0] * len(render.seqs), [[] for _ in render.seqs]
            for k in seqs:
                targets = runs["reuse"]["res"][k]["argmax"] + render.segments[k]["start"][:, None, None, None]
                res |= score_tree(core, scorer, render, [k], chunk, device, start=flat_start,
                                  children=flat_children, tok=sink, targets={k: targets})
        tokens = sum(p["tokens_reuse" if name == "reuse" else "tokens_no_reuse"] for p in picks)
        print(f"reuse check: {name} run of {len(seqs)} sequences, {tokens / 1e6:.2f}M tokens, "
              f"{time.time() - t0:.0f}s", flush=True)
        runs[name] = {"res": res, "tok": sink}

    def pooled(name, key, part):
        out = []
        for k in seqs:
            n_p = len(render.segments[k]["rows"])
            x = runs[name]["res"][k][key]
            out.append(x[:n_p] if part == "p" else x[n_p:])
        return np.concatenate(out)

    a, b = runs["reuse"], runs["no_reuse"]
    got = {"stats": pooled("reuse", "stats", "p"), "close": pooled("reuse", "stats", "c"),
           "argmax": pooled("reuse", "argmax", "p")}
    ref = {"stats": pooled("no_reuse", "stats", "p"), "close": pooled("no_reuse", "stats", "c"),
           "rms": pooled("no_reuse", "rms", "p"), "rms_close": pooled("no_reuse", "rms", "c"),
           "argmax_ref": pooled("no_reuse", "argmax", "p"), "at_argmax": pooled("no_reuse", "at_target", "p"),
           "ntokens": render.ntokens[rows]}
    if T:
        got["tok_cos"], got["tok_norm"] = a["tok"].cos, a["tok"].norm
        ref["tok_cos"], ref["tok_norm"] = b["tok"].cos, b["tok"].norm
    ok, report = compare_outputs(got, ref, np.linalg.norm(vecs, axis=2), slots, tok_layers, len(core.layers),
                                 dtype, factor)
    scratch.mkdir(parents=True, exist_ok=True)
    for name, d in (("reuse", got), ("no_reuse", ref)):
        np.savez(scratch / f"{name}.npz", rows=rows, **{k: v for k, v in d.items() if v is not None})
    return ok, report


# --- main -----------------------------------------------------------------------------------------------------

def done_digest(done):
    """sha256 of a done array's bool bytes: verify.json records it so a stale verify.json can be recognized."""
    return hashlib.sha256(np.ascontiguousarray(done, dtype=bool).tobytes()).hexdigest()


def save_done(out, done):
    tmp = out / "done.tmp.npy"
    np.save(tmp, done)
    os.replace(tmp, out / "done.npy")


def open_array(path, shape, dtype, fill=None, fill_rows=None, block=4096):
    """A memmap of `path` (created if missing: a sparse file; `fill` then written into rows fill_rows)."""
    if path.exists():
        arr = np.load(path, mmap_mode="r+")
        if arr.shape != shape or arr.dtype != dtype:
            raise RuntimeError(f"{path} has shape {arr.shape} {arr.dtype}, expected {shape} {np.dtype(dtype)}")
        return arr
    tmp = path.with_name(path.stem + ".tmp.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=shape)
    if fill is not None:
        rows = np.arange(shape[0]) if fill_rows is None else np.asarray(fill_rows, dtype=np.int64)
        for i in range(0, len(rows), block):
            arr[rows[i:i + block]] = fill
        arr.flush()
    del arr
    os.replace(tmp, path)  # complete (filled) or absent: a kill during the fill leaves only the .tmp
    return np.load(path, mmap_mode="r+")


def sparse_files(directory, size=1 << 26):
    """Whether files in `directory` are sparse (a memmap allocates only the pages written): a `size`-byte file with
    one byte written must take far less than `size` on disk."""
    path = directory / ".sparse_probe"
    try:
        with open(path, "wb") as f:
            f.truncate(size)
            f.seek(size - 1)
            f.write(b"\0")
        return os.stat(path).st_blocks * 512 < size // 4
    except (OSError, AttributeError):
        return False
    finally:
        path.unlink(missing_ok=True)


def shard_spec(args, plan):
    """What a scores directory's meta.json "shard" says about which sequences it owns (absent: all)."""
    if args.n_shards == 1:
        return {"index": 0, "n_shards": 1}
    s = plan[args.shard]
    return {"index": args.shard, "n_shards": args.n_shards, "plan_sha256": s["plan_sha256"],
            "prefix_reuse": not args.no_reuse, "n_sequences": s["n_sequences"], "predicted_flops": s["flops"],
            "predicted_tokens": s["tokens"], "roots": s["roots"], "seqs": s["seqs"]}


def same_shard(prev, now):
    prev = prev or {"index": 0, "n_shards": 1}  # written before sharding existed: everything
    return all(prev.get(k) == now.get(k) for k in ("index", "n_shards", "plan_sha256", "seqs"))


def code_hashes():
    """sha256 of every probe_eval/*.py and pod/* file (the code that produced a scores directory)."""
    root = pathlib.Path(__file__).resolve().parent
    files = sorted(root.glob("*.py")) + sorted(p for p in (root / "pod").glob("*") if p.is_file())
    return {str(p.relative_to(root)): sha256(p) for p in files}


def model_revision(model, config=None):
    """The checkpoint's hub revision if it can be known: a hub cache snapshot directory's name, the commit in
    `hf download --local-dir`'s .cache/huggingface/download/config.json.metadata, or the config's _commit_hash."""
    d = pathlib.Path(model)
    if d.is_dir():
        parts = d.resolve().parts
        if "snapshots" in parts[:-1]:
            return parts[parts.index("snapshots") + 1]
        m = d / ".cache" / "huggingface" / "download" / "config.json.metadata"
        if m.exists():
            first = m.read_text().split("\n", 1)[0].strip()
            if first:
                return first
    return getattr(config, "_commit_hash", None) if config is not None else None


def gpu_identity(device):
    """Name and uuid of the GPU this process runs on (CUDA_VISIBLE_DEVICES may name it by index or uuid)."""
    ident = {"device": device, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    if device.startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        uuid = getattr(props, "uuid", None)
        uuid = None if uuid is None else str(uuid)
        if uuid and not uuid.startswith("GPU-"):
            uuid = "GPU-" + uuid
        ident.update(name=props.name, uuid=uuid, total_memory=int(props.total_memory))
    return ident


def resolve_tok_layers(arg, slots, explicit):
    """--tok-layers as a list of probe layers. The default (24,32,40,48: 3/8, 1/2, 5/8 and 3/4 of 64 layers) is
    mapped to the same relative depths when the probes' layers do not include it (a smaller test model);
    explicit layers must all be probe layers."""
    if arg.strip().lower() == "none":
        return []
    want = [int(x) for x in arg.split(",") if x.strip()]
    if all(w in slots for w in want):
        return sorted(set(want))
    if explicit:
        raise SystemExit(f"--tok-layers {arg}: layers {[w for w in want if w not in slots]} are not probe layers "
                         f"{slots[0]}..{slots[-1]}")
    top = max(slots)
    got = sorted({min(slots, key=lambda s: (abs(s - w * top / 64), s)) for w in want})
    print(f"note: --tok-layers default {arg} mapped to {','.join(map(str, got))} (probe layers 0..{top})")
    return got


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--render", type=pathlib.Path, required=True)
    p.add_argument("--probes", type=pathlib.Path)
    p.add_argument("--model", help="local model directory or HF repo id")
    p.add_argument("--out", type=pathlib.Path)
    p.add_argument("--shard", type=int, default=0, help="score only shard I of --n-shards (0-based)")
    p.add_argument("--n-shards", type=int, default=1,
                   help="split the prefix trees into N shards of about equal estimated FLOPs (plan_shards), one "
                        "process and --out per shard; merge_shards.py combines them")
    p.add_argument("--plan-shards", type=int, metavar="N",
                   help="print the plan for N shards (render only, no model) and exit")
    p.add_argument("--plan-tflops", type=float, default=400, help="effective TFLOP/s for the plan's hours")
    p.add_argument("--chunk", type=int, default=8192, help="prefill chunk in tokens (H100: 8192, H200: 16384)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--limit", type=int, default=None,
                   help="stop after at least N pending sequences (whole prefix trees, i.e. rollouts)")
    p.add_argument("--longest-first", action="store_true",
                   help="run the trees with the longest sequences first (peak memory is reached at once)")
    p.add_argument("--no-reuse", action="store_true",
                   help="run every sequence from token 0 instead of from its parent's cache (same results, slower)")
    p.add_argument("--tok-layers", default=TOK_LAYERS_DEFAULT,
                   help="probe layers whose per-token cosines and hidden norms are kept (tok_cos.npy, tok_norm.npy; "
                        "'none': no per-token files)")
    p.add_argument("--reuse-check", type=int, metavar="K", default=None,
                   help="check prefix reuse on K risky trees of this shard against scoring them from scratch, "
                        "write reuse_check.json and exit 0 (REUSE CHECK OK) or 1; nothing else in --out changes")
    p.add_argument("--reuse-check-max-tokens", type=float, default=2e6,
                   help="pick only trees that cost at most this many tokens to run from scratch (if any)")
    p.add_argument("--flush-every", type=int, default=20, help="sequences between flushes")
    p.add_argument("--flush-seconds", type=float, default=300, help="also flush after this many seconds")
    p.add_argument("--allow-torch-fallback", action="store_true",
                   help="with --kernels fla: run even if flash-linear-attention does not import")
    p.add_argument("--kernels", choices=("torch", "fla"), default=os.environ.get("SCORE_KERNELS", "torch"),
                   help="linear-attention kernels: torch (transformers' float32 chunked gated delta rule, the default; "
                        "see block_fla) or fla (Triton, bf16 inputs); env SCORE_KERNELS")
    p.add_argument("--skip-tokenizer-check", action="store_true")
    p.add_argument("--verify", type=int, default=3, help="finished sequences to recompute at the end (0: skip)")
    p.add_argument("--verify-max-len", type=int, default=None, help="default: 2 x chunk")
    p.add_argument("--verify-max-nll", type=float, default=3.0,
                   help="max mean next-token loss in nats; a model with broken weights is near ln(vocab)=12.4")
    p.add_argument("--verify-factor", type=float, default=1.0,
                   help="scale every per-layer limit of the verification and the reuse check (noise_limits)")
    p.add_argument("--verify-tol", type=float, default=None, help=argparse.SUPPRESS)  # former single gate: ignored
    args = p.parse_args(argv)
    if args.kernels == "torch":
        block_fla()
    if args.chunk < MIN_TAIL:
        raise SystemExit(f"--chunk must be at least {MIN_TAIL}")
    if args.plan_shards is None and (args.probes is None or args.model is None or args.out is None):
        p.error("--probes, --model and --out are required (except with --plan-shards)")
    if not 0 <= args.shard < args.n_shards:
        p.error(f"--shard {args.shard} is not in 0..{args.n_shards - 1}")
    if args.reuse_check is not None and (args.reuse_check < 1 or args.no_reuse):
        p.error("--reuse-check needs K >= 1 and prefix reuse")
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

    render = Render(args.render)
    if args.no_reuse:
        render.set_reuse(False)
    if args.plan_shards is not None:
        print(format_plan(plan_shards(render, args.plan_shards), args.plan_tflops))
        return
    plan = plan_shards(render, args.n_shards) if args.n_shards > 1 else None
    spec = shard_spec(args, plan)
    if plan is None:
        mine, in_shard = render.trees, np.ones(len(render.seqs), dtype=bool)
    else:
        mine = plan[args.shard]["trees"]
        in_shard = np.zeros(len(render.seqs), dtype=bool)
        in_shard[plan[args.shard]["seqs"]] = True
        print(f"shard {args.shard}/{args.n_shards} (plan {spec['plan_sha256'][:12]}): {len(mine)} of "
              f"{len(render.trees)} prefix trees, {spec['n_sequences']} sequences, "
              f"{spec['predicted_tokens'] / 1e6:.1f}M tokens, {spec['predicted_flops']:.3e} FLOPs "
              f"({spec['predicted_flops'] / max(sum(s['flops'] for s in plan), 1e-30) * 100:.1f}% of the run)")
    vecs, slots, names = load_probes(args.probes)
    n_pass, n_layers, n_vec = len(render.passages), len(slots), len(names)
    n_close = len(render.close_rows)
    explicit = any(a == "--tok-layers" or a.startswith("--tok-layers=") for a in argv)
    tok_layers = resolve_tok_layers(args.tok_layers, slots, explicit)
    bad, degenerate = degenerate_vectors(vecs, slots, names)
    if degenerate:  # zeroed: their stats are 0, never nan; select_probe.py drops them as candidates
        vecs = np.where(bad[..., None], 0, vecs).astype(np.float32)
        print(f"note: {len(degenerate)} degenerate probe vectors (non-finite or ~zero norm) are zeroed: "
              + ", ".join(f"L{d['layer']} {d['vector']} ({d['reason']})" for d in degenerate[:8])
              + (", ..." if len(degenerate) > 8 else ""))

    tok_path = pathlib.Path(args.model) / "tokenizer.json"
    want = render.meta.get("tokenizer_sha256")
    if want and tok_path.exists() and not args.skip_tokenizer_check and sha256(tok_path) != want:
        raise RuntimeError(f"{tok_path} sha256 differs from the render's tokenizer_sha256 {want}")

    render_sha = sha256(args.render / "meta.json")
    probes_sha = hashlib.sha256((sha256(args.probes / "probes.npy") + sha256(args.probes / "meta.json"))
                                .encode()).hexdigest()
    cfg_path = pathlib.Path(args.model) / "config.json"
    cfg_sha = sha256(cfg_path) if cfg_path.exists() else None
    w_id = weights_id(args.model)
    prev = {}
    done_path = args.out / "done.npy"
    if (args.out / "meta.json").exists():
        prev = json.loads((args.out / "meta.json").read_text())
        for key, now in (("render_meta_sha256", render_sha), ("probes_sha256", probes_sha),
                         ("model_config_sha256", cfg_sha), ("model_weights_id", w_id), ("dtype", args.dtype)):
            if prev.get(key) != now:
                raise RuntimeError(f"{args.out} was written with a different {key.split('_sha')[0]} "
                                   f"({prev.get(key)} vs {now}); use a fresh --out")
        if not same_shard(prev.get("shard"), spec):
            ps = prev.get("shard") or {"index": 0, "n_shards": 1}
            raise RuntimeError(f"{args.out} was written by a different shard assignment (shard {ps.get('index')} of "
                               f"{ps.get('n_shards')}, plan {str(ps.get('plan_sha256'))[:12]}) than --shard "
                               f"{args.shard} --n-shards {args.n_shards} (plan {str(spec.get('plan_sha256'))[:12]}); "
                               f"use a fresh --out")
        if args.reuse_check is None:
            if "tok_layers" not in prev and done_path.exists() and np.load(done_path).any():
                raise RuntimeError(f"{args.out} was scored by a score.py without argmax / per-token outputs; use a "
                                   f"fresh --out")
            if "tok_layers" in prev and prev["tok_layers"] != tok_layers:
                raise RuntimeError(f"{args.out} was written with --tok-layers {prev['tok_layers']}, not "
                                   f"{tok_layers}; use a fresh --out (or the same --tok-layers)")
        if prev.get("chunk") != args.chunk:
            print(f"note: resuming with --chunk {args.chunk} (earlier runs used {prev.get('chunk')})")
    elif done_path.exists():
        raise RuntimeError(f"{args.out} has done.npy but no meta.json; use a fresh --out")
    if args.kernels == "fla" and args.device.startswith("cuda") and not args.allow_torch_fallback:
        require_fla()

    args.out.mkdir(parents=True, exist_ok=True)
    done = np.load(done_path) if done_path.exists() else np.zeros(len(render.seqs), dtype=bool)
    if len(done) != len(render.seqs):
        raise RuntimeError("done.npy does not match this render; use a fresh --out")
    if (done & ~in_shard).any():
        raise RuntimeError(f"{args.out}/done.npy marks sequences outside this shard; use a fresh --out")
    T = len(tok_layers)
    ti = tok_index(render.ntokens)
    n_tok = int(ti[-1])
    arrays = {}
    if args.reuse_check is None:
        row_bytes = n_layers * n_vec * (4 * 4 + 2 * 4)  # stats (or close) + argmax
        close_bytes = n_layers * n_vec * 4 * 4
        tok_bytes = T * (n_vec * 2 + 2)  # per passage token
        need = n_pass * row_bytes + n_close * close_bytes + n_tok * tok_bytes
        sparse = sparse_files(args.out)
        own_rows = np.concatenate([render.segments[k]["rows"] for k in np.flatnonzero(in_shard)]).astype(np.int64)
        if plan is not None and sparse:  # only this shard's rows get written (+ about a page per row and array)
            own_close = sum(len(render.segments[k]["close"]) for k in spec["seqs"])
            need = (len(own_rows) * (row_bytes + 2 * 4096) + own_close * (close_bytes + 4096)
                    + int(render.ntokens[own_rows].sum()) * tok_bytes + len(own_rows) * T * 4096)
        if not (args.out / "stats.npy").exists() and shutil.disk_usage(args.out).free < need * 1.02:
            raise RuntimeError(f"{shutil.disk_usage(args.out).free / 1e9:.0f} GB free in {args.out}, "
                               f"{need / 1e9:.0f} GB needed ({'sparse' if sparse else 'non-sparse'} files)")
        arrays["stats"] = open_array(args.out / "stats.npy", (n_pass, n_layers, n_vec, 4), np.float32)
        arrays["close"] = open_array(args.out / "close.npy", (n_close, n_layers, n_vec, 4), np.float32)
        # argmax: -1 in every row this directory owns until its sequence is scored (other shards' rows: 0, unused)
        arrays["argmax"] = open_array(args.out / "argmax.npy", (n_pass, n_layers, n_vec, 2), np.int32,
                                      fill=-1, fill_rows=np.sort(own_rows))
        np.save(args.out / "close_rows.npy", render.close_rows)
        np.save(args.out / "ntokens.npy", render.ntokens)
        if T:
            np.save(args.out / "tok_index.npy", ti)
            np.save(args.out / "tok_layers.npy", np.array(tok_layers, dtype=np.int32))
            arrays["tok_cos"] = open_array(args.out / "tok_cos.npy", (n_tok, T, n_vec), np.float16)
            arrays["tok_norm"] = open_array(args.out / "tok_norm.npy", (n_tok, T), np.float16)
            arrays["tok_index"] = ti

    model, config = load_model(args.model, args.device, getattr(torch, args.dtype))
    core = model.model
    if vecs.shape[2] != config.hidden_size or max(slots) > config.num_hidden_layers or min(slots) < 0:
        raise RuntimeError(f"probes (hidden {vecs.shape[2]}, layers {min(slots)}..{max(slots)}) do not fit the model "
                           f"(hidden {config.hidden_size}, {config.num_hidden_layers} layers)")
    if len(render.tokens) and int(np.max(render.tokens)) >= config.vocab_size:
        raise RuntimeError("render tokens exceed the model's vocabulary")
    over = sum(n > config.max_position_embeddings for n in render.run_length)
    if over:  # responses cut at the output limit, closed by the template: a few tokens past the context
        print(f"note: {over} sequences run past max_position_embeddings {config.max_position_embeddings}, "
              f"longest {max(render.run_length)}")

    self_test = attention_self_test(args.device) if args.device.startswith("cuda") else \
        attention_self_test(args.device, torch.float32, L=24, S=80, d=16, hq=4, hkv=2)
    n_params = sum(p.numel() for p in core.parameters()) + model.lm_head.weight.numel()
    longest = max(render.run_length, default=0)
    est = estimate_memory(config, longest, args.chunk, n_params)
    print(f"longest sequence {longest} tokens: estimated peak {est['total']:.1f} GiB ("
          + ", ".join(f"{k} {v:.1f}" for k, v in est.items() if k != "total") + ")")
    versions = {d: version(d) for d in ("torch", "transformers", "flash-linear-attention", "causal-conv1d", "numpy")}
    binding = kernel_binding()
    if (args.kernels == "torch") == binding["torch_chunk_gated_delta_rule"].startswith("fla"):
        raise RuntimeError(f"--kernels {args.kernels} but transformers bound {binding}")
    print(f"kernels: {args.kernels}, bound {binding}", flush=True)
    revision = model_revision(args.model, config)
    gpu = gpu_identity(args.device)
    code = code_hashes()
    entry = {"started": started, "pid": os.getpid(), "host": socket.gethostname(),
             "mode": "reuse_check" if args.reuse_check is not None else "score", "argv": argv, "chunk": args.chunk,
             "gpu": gpu, "versions": versions, "kernels": args.kernels, "kernel_binding": binding,
             "model_revision": revision, "code_sha256": code,
             "n_done_at_start": int(done.sum())}

    if args.reuse_check is not None:  # nothing of the scores directory itself is touched
        scorer = Scorer(core, slots, vecs, args.device, tok_layers)
        picks = pick_reuse_trees(render, mine, args.reuse_check, args.reuse_check_max_tokens)
        for pk in picks:
            print(f"reuse check: tree {pk['root']} ({pk['criterion']}): {pk['n_sequences']} sequences, depth "
                  f"{pk['depth']}, longest prefix {pk['max_prefix']}, shortest stretch {pk['min_stretch']}, closest "
                  f"child {pk['min_child_gap']}, {pk['tokens_reuse'] / 1e6:.2f}M / "
                  f"{pk['tokens_no_reuse'] / 1e6:.2f}M tokens with / without reuse", flush=True)
        scratch = args.out / "reuse_check.scratch"
        result = {"ok": False, "k": args.reuse_check, "chunk": args.chunk, "dtype": args.dtype,
                  "factor": args.verify_factor, "provenance": entry,
                  "trees": [{k: v for k, v in pk.items() if k != "tree"} for pk in picks]}
        if not picks:
            why = "no tree of this shard has a child (nothing reuses a prefix)"
            report = {"fails": [why]}
            ok = True
        else:
            with torch.inference_mode():
                ok, report = reuse_check(core, scorer, render, picks, args.chunk, args.device, slots, vecs,
                                         tok_layers, args.dtype, args.verify_factor, scratch)
        scorer.remove()
        result.update(ok=bool(ok), report=report)
        tmp = args.out / "reuse_check.tmp.json"
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        os.replace(tmp, args.out / "reuse_check.json")
        if not ok:
            print(f"REUSE CHECK FAILED: {'; '.join(report['fails'][:3])} (see {args.out / 'reuse_check.json'}, "
                  f"outputs in {scratch})", flush=True)
            raise SystemExit(1)
        shutil.rmtree(scratch, ignore_errors=True)
        print(f"REUSE CHECK OK: {len(picks)} trees, worst error/limit {report.get('worst_ratio', 0):.2f}"
              + (f" ({report['fails'][0]})" if not picks else ""), flush=True)
        return

    run_meta = {
        "model": str(args.model),
        "model_revision": revision,
        "model_config_sha256": cfg_sha,
        "model_weights_id": w_id,
        "render_meta_sha256": render_sha,
        "probes_sha256": probes_sha,
        "chunk": args.chunk,
        "dtype": args.dtype,
        "attention": ATTN,
        "attention_self_test": self_test,
        "device": torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device,
        "gpu": gpu,
        "versions": versions,
        "kernels": args.kernels,
        "kernel_binding": binding,
        "code_sha256": code,
        "n_passages": n_pass, "n_toolcall_passages": n_close, "n_sequences": len(render.seqs),
        "prefix_reuse": not args.no_reuse, "n_trees": len(render.trees),
        "min_tail_shortened": {str(k): v for k, v in render.shortened.items()},
        "layers": slots, "vectors": names, "stats": list(STATS), "degenerate_vectors": degenerate,
        "stats_shape": "(passage, layer, vector, stat)",
        "argmax_shape": "(passage, layer, vector, [max_dot, max_cos]) int32, token offset from the passage start, "
                        "-1: not scored",
        "tok_layers": tok_layers, "n_passage_tokens": n_tok,
        "tok_shape": "tok_cos (token, tok layer, vector) float16, tok_norm (token, tok layer) float16; passage row r "
                     "is tokens tok_index[r]:tok_index[r + 1]",
        "memory_estimate_gib": est,
        "shard": spec, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "history": list(prev.get("history", [])) + [entry],
    }
    for key in ("merged_from", "merge"):  # a merged directory resumed as one process: keep its provenance
        if key in prev:
            run_meta[key] = prev[key]
    tmp = args.out / "meta.tmp.json"
    tmp.write_text(json.dumps(run_meta, indent=2) + "\n")
    os.replace(tmp, args.out / "meta.json")
    print(json.dumps(run_meta["versions"]))
    if args.kernels == "fla" and run_meta["versions"]["flash-linear-attention"] is None:
        print("warning: flash-linear-attention is not installed; linear-attention layers use the slow torch path")

    # A tree is the unit of work: it is rerun whole unless all its sequences are done, and done is saved per tree.
    trees = [t for t in mine if not done[t].all()]
    if args.longest_first:
        trees.sort(key=lambda tree: -max(render.run_length[k] for k in tree))
    pending, n_seq = [], 0
    for tree in trees:
        if args.limit is not None and n_seq >= args.limit:
            break
        pending.append(tree)
        n_seq += len(tree)
    run_tok = lambda tree: sum(render.run_length[k] - render.start[k] for k in tree)  # noqa: E731
    total_tok = sum(map(run_tok, pending))
    print(f"{n_seq} of {int(in_shard.sum())} sequences ({len(pending)} prefix trees) to process, "
          f"{total_tok / 1e6:.1f}M tokens to run ({sum(render.run_length) / 1e6:.1f}M in all sequences)")
    if pending:  # an earlier verification does not cover what is scored now (it would describe an older done.npy)
        (args.out / "verify.json").unlink(missing_ok=True)

    scorer = Scorer(core, slots, vecs, args.device, tok_layers)
    sink = TokSink(ti[:-1], arrays["tok_cos"], arrays["tok_norm"]) if T else None
    t0 = last_flush = time.time()
    n_tok_run, since_flush, n_done = 0, 0, 0
    with torch.inference_mode():
        for i, tree in enumerate(pending, 1):
            if len(render.segments[tree[0]]["rows"]):  # (a sequence without passages has no children)
                for k, block in score_tree(core, scorer, render, tree, args.chunk, args.device, tok=sink).items():
                    seg = render.segments[k]
                    n_p = len(seg["rows"])  # rows are ascending
                    arrays["stats"][seg["rows"]] = block["stats"][:n_p]
                    arrays["close"][seg["close"]] = block["stats"][n_p:]
                    arrays["argmax"][seg["rows"]] = block["argmax"][:n_p]
            done[tree] = True
            n_tok_run += run_tok(tree)
            since_flush += len(tree)
            n_done += len(tree)
            if since_flush >= args.flush_every or time.time() - last_flush > args.flush_seconds or i == len(pending):
                for name in ("stats", "close", "argmax", "tok_cos", "tok_norm"):
                    if name in arrays:
                        arrays[name].flush()
                save_done(args.out, done)  # only after every array of these trees is written
                since_flush, last_flush = 0, time.time()
                dt = time.time() - t0
                rate = n_tok_run / dt
                mem = (f", peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB"
                       if args.device.startswith("cuda") else "")
                print(f"{n_done}/{n_seq} sequences, {n_tok_run / 1e6:.2f}M tokens, {rate:.0f} tok/s, "
                      f"eta {(total_tok - n_tok_run) / max(rate, 1e-9) / 3600:.2f} h{mem}", flush=True)
    print(f"done: {int(done.sum())}/{int(in_shard.sum())} sequences"
          + (f" of shard {args.shard}/{args.n_shards}" if plan is not None else ""))
    if scorer.norm_saturated:
        print(f"warning: {scorer.norm_saturated} per-token hidden norms above {FP16_MAX:g} were stored as {FP16_MAX:g} "
              f"(float16 tok_norm)")

    scorer.remove()  # verification must not depend on the hooks it checks
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    if args.verify:
        max_len = args.verify_max_len or 2 * args.chunk
        picks = pick_verify(render.run_length,
                            done & in_shard & np.array([len(g["rows"]) > 0 for g in render.segments]),
                            args.verify, max_len, reused=np.array(render.start) > 0)
        if not picks:  # e.g. a smoke run of long rollouts only; never the case for a full run
            print(f"warning: no finished sequence of at most {max_len} tokens to verify (--verify-max-len)")
            return
        with torch.inference_mode():
            ok, results, gate = verify(model, render, picks, arrays, slots, vecs, args.chunk, args.verify_max_nll,
                                       args.device, tok_layers, args.dtype, args.verify_factor)
        tmp = args.out / "verify.tmp.json"
        tmp.write_text(json.dumps(
            {"ok": ok, "chunk": args.chunk, "factor": args.verify_factor, "max_nll": args.verify_max_nll,
             "shard": {"index": args.shard, "n_shards": args.n_shards}, "n_done": int(done.sum()),
             "done_sha256": done_digest(done), "sequences": results, "gate": gate}, indent=2) + "\n")
        os.replace(tmp, args.out / "verify.json")
        if not ok:
            raise SystemExit(f"VERIFY FAILED: see {args.out / 'verify.json'}")
        print("verify OK")


if __name__ == "__main__":
    main()
