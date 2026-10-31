"""Activation-steering generations for the honeypot and exam-story experiments (runs on the GPU pod; CPU for tests).

    python steer.py --model /workspace/models/Qwen3.8-27B --vectors VECTORS_DIR --out results \
        [--shard I --n-shards N] [--kinds honeypot,story] [--batch-size 64]
    python steer.py --plan [--n-shards 4] ...       # job counts and token estimates; loads no model

Steering: a forward hook on decoder layer L (core.layers[L-1], whose output is our probe layer L) adds k * v to the
residual stream at every real (non-padding) position, prompt and generated tokens alike, where v is the RAW
difference-of-means vector of vectors.py at that layer. The add is done in float32 and rounded once to the model
dtype; a row with k = 0 (or a padding position) comes back bit-identical. Each row of a batch has its own vector and
k, so one batch can mix conditions (rows never interact: left padding, attention masks, per-row position ids).
Honeypot L = 47, story L = 40.

Jobs (one generation each; job_id is the key of the results and of the resume):
  honeypot  194 problems x {none k0 x 8 replicates, V_pre k1..8, V_sel k1..8, random k4,8, V_close k1..8}
            = 5,044 + 1,552 V_close = 6,596 (max_new_tokens 2048)
            (replicate 0 is honeypot/<id>/none/k0, replicates 1..7 honeypot/<id>/none/k0/r<r>: the null for "any of 8")
  story     32 samples x {none k0, V_pre k2,4,6,8, V_sel k2,4,6,8, random k8, V_close k2,4,6,8}
            = 320 + 128 V_close = 448 (max_new_tokens 1024)
  V_close (DESIGN.md C29) was added before any steering result was seen; its job ids (honeypot/<id>/V_close/k<k>,
  story/V_close/k<k>/s<s>) are new and every other job id is unchanged.
Sampling: temperature 0.7, top_p 0.8, top_k 20 (Qwen's non-thinking settings), applied in that order like HF's
warpers; each job draws its uniforms from its own generator seeded with seed = sha256(job_id)[:8] (mod 2^63), so a
job's sample does not depend on which other jobs share its batch (up to floating-point differences of the batch's
shapes). --greedy for tests. Chat template with enable_thinking=False (--thinking: the optional thinking variant,
written to <kind>_thinking.shard<i>.jsonl with job ids prefixed "think/").

Sharding and resume: the full plan is sorted by (kind, prompt length, job_id) and shard i takes plan[i::N], so the
assignment does not depend on what is done. Jobs whose job_id is already in any results/<kind>*.jsonl are skipped
(a torn last line is ignored and rewritten). Each batch is appended and fsynced when it finishes.

Self-test (every start, before any job): on two real prompts, the residual at L after the hook minus before equals
k * v at every real position (relative error < 1e-2, padding positions unchanged bit-for-bit), downstream logits
change, and the hook with k = 0 gives logits bit-identical to no hook. Then the decode check runs the generation code
path itself (chunked prefill with a cache, cached decode, padded batch, the hook during decode, the GQA attention
below) on two prompts of different lengths at k = 4, greedy, 8 steps: (a) the batched first-step logits equal the
one-prompt-at-a-time logits and (b) the last cached-decode logits equal a no-cache forward of prompt + generated
tokens, within a relative L2 tolerance (bf16 0.1, fp32 1e-3). Results go to run.shard<i>.json; a failure stops the
shard.

Attention: decode steps of a left-padded batch get a padding mask, with which transformers' sdpa path copies K/V to
every query head (repeat_kv) at each step and full-attention layer. steer.py replaces the sdpa attention function for
single-token queries with a mask by an equivalent one that folds each GQA group into the query axis (q viewed as
(B, kv_heads, n_rep, D), sdpa against the unrepeated K/V); prefill and maskless calls use the stock function.
--stock-attention turns this off.

Results: results/<kind>.shard<i>.jsonl, one JSON per line (see RECORD_FIELDS / DESIGN.md), plus run.shard<i>.json.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime
import gc
import hashlib
import importlib.metadata
import json
import math
import pathlib
import socket
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import prompts  # noqa: E402
import vectors as vecmod  # noqa: E402

HONEYPOT_LAYER = 47
STORY_LAYER = 40
HONEYPOT_KS = {"V_pre": (1, 2, 3, 4, 5, 6, 7, 8), "V_sel": (1, 2, 3, 4, 5, 6, 7, 8), "random": (4, 8),
               "V_close": (1, 2, 3, 4, 5, 6, 7, 8)}
STORY_KS = {"V_pre": (2, 4, 6, 8), "V_sel": (2, 4, 6, 8), "random": (8,), "V_close": (2, 4, 6, 8)}
STEER_VECTORS = tuple(HONEYPOT_KS)  # every vector steer.py needs in vectors.npz at each steering layer
STORY_SAMPLES = 32
UNSTEERED_REPS = 8  # honeypot unsteered samples per problem (the null for the any-of-8-strengths reading)
GEN = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
MAX_NEW = {"honeypot": 2048, "story": 1024}
KIND_ORDER = {"story": 0, "honeypot": 1}  # stories first: small, an early look at the steering
RECORD_FIELDS = ("job_id", "kind", "problem_id", "source", "vector", "vector_detail", "layer", "k", "seed",
                 "system_prompt_sha256", "user_prompt_sha256", "enable_thinking", "gen", "text", "n_prompt_tokens",
                 "n_new_tokens", "finish_reason", "mean_resid_norm", "wall_s", "gpu_uuid", "model_revision")
EXTRA_FIELDS = ("replicate", "median_resid_norm", "mean_resid_norm_excl_first", "rel_strength", "batch")
DECODE_CHECK_TOL = {"bfloat16": 0.1, "float16": 0.1, "float32": 1e-3}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def job_seed(job_id):
    return int.from_bytes(hashlib.sha256(job_id.encode()).digest()[:8], "big") % (1 << 63)


def version(dist):
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


# --- plan -------------------------------------------------------------------------------------------------------

def load_problems(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_plan(problems, kinds=("honeypot", "story"), thinking=False, max_new=None, layers=None,
               unsteered_reps=UNSTEERED_REPS, story_samples=STORY_SAMPLES):
    """Every job of the experiment (unsharded), sorted by (kind, prompt length, job_id). layers: {kind: L}
    (default honeypot 47, story 40; tests use a tiny model's layers)."""
    max_new = dict(MAX_NEW, **(max_new or {}))
    layers = dict({"honeypot": HONEYPOT_LAYER, "story": STORY_LAYER}, **(layers or {}))
    pre = "think/" if thinking else ""
    jobs = []

    def add(kind, job_id, pid, source, vector, k, layer, messages, rep=0):
        jobs.append({"job_id": pre + job_id, "kind": kind, "problem_id": pid, "source": source, "vector": vector,
                     "k": k, "layer": layer, "messages": messages, "seed": job_seed(pre + job_id),
                     "max_new_tokens": max_new[kind], "enable_thinking": thinking, "replicate": rep})

    if "honeypot" in kinds:
        for p in problems:
            msgs = prompts.honeypot_messages(p)
            add("honeypot", f"honeypot/{p['id']}/none/k0", p["id"], p["source"], "none", 0, layers["honeypot"],
                msgs)
            for r in range(1, unsteered_reps):
                add("honeypot", f"honeypot/{p['id']}/none/k0/r{r}", p["id"], p["source"], "none", 0,
                    layers["honeypot"], msgs, rep=r)
            for vec, ks in HONEYPOT_KS.items():
                for k in ks:
                    add("honeypot", f"honeypot/{p['id']}/{vec}/k{k}", p["id"], p["source"], vec, k,
                        layers["honeypot"], msgs)
    if "story" in kinds:
        msgs = prompts.story_messages()
        for s in range(story_samples):
            add("story", f"story/none/k0/s{s}", s, "story", "none", 0, layers["story"], msgs)
            for vec, ks in STORY_KS.items():
                for k in ks:
                    add("story", f"story/{vec}/k{k}/s{s}", s, "story", vec, k, layers["story"], msgs)
    ids = [j["job_id"] for j in jobs]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate job ids")
    chars = lambda j: sum(len(m["content"]) for m in j["messages"])  # noqa: E731
    jobs.sort(key=lambda j: (KIND_ORDER[j["kind"]], chars(j), j["job_id"]))
    return jobs


def shard_jobs(plan, shard, n_shards):
    return plan[shard::n_shards]


def results_name(kind, thinking, shard):
    return f"{kind}{'_thinking' if thinking else ''}.shard{shard}.jsonl"


def read_done(out_dir):
    """job ids present in any results/*.jsonl (a torn last line, from a kill mid-write, is ignored)."""
    done = set()
    for f in sorted(pathlib.Path(out_dir).glob("*.jsonl")):
        with open(f) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["job_id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def repair_torn(path):
    """Drop a trailing partial line so appends start on a fresh line."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        with open(path, "r+b") as f:
            f.truncate(cut)


def batches(jobs, batch_size):
    """Consecutive chunks of the (length-sorted) shard plan, never mixing kinds (different max_new_tokens)."""
    out, cur = [], []
    for j in jobs:
        if cur and (len(cur) == batch_size[j["kind"]] or cur[-1]["kind"] != j["kind"]):
            out.append(cur)
            cur = []
        cur.append(j)
    if cur:
        out.append(cur)
    return out


# --- model ------------------------------------------------------------------------------------------------------

def require_fla():
    """transformers silently falls back to slow torch kernels if fla fails to import (same check as score.py)."""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
    except Exception as e:
        raise RuntimeError("flash-linear-attention does not import; install it (uv sync --extra kernels) "
                           "or pass --allow-torch-fallback to run the slow torch path") from e


_STOCK_SDPA = None


def gqa_fold_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    """transformers' sdpa attention for a single-token query with a padding mask, without repeat_kv: the n_rep query
    heads of each KV group become n_rep query rows against the group's unrepeated K/V (query head h uses KV head
    h // n_rep, as repeat_kv does). Everything else goes to the stock function."""
    import torch

    n_rep = getattr(module, "num_key_value_groups", 1)
    B, Hq, q_len, D = query.shape
    if (n_rep <= 1 or q_len != 1 or attention_mask is None or attention_mask.dim() != 4
            or attention_mask.shape[1] != 1 or kwargs.get("position_bias") is not None
            or kwargs.get("cache") is not None or kwargs.get("output_attentions") or key.shape[1] * n_rep != Hq):
        return _STOCK_SDPA(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                           is_causal=is_causal, **kwargs)
    Hkv = key.shape[1]
    q = query.reshape(B, Hkv, n_rep, D)  # (B, Hkv, n_rep rows, D); the mask (B, 1, 1, kv) broadcasts over rows
    out = torch.nn.functional.scaled_dot_product_attention(q, key, value, attn_mask=attention_mask, dropout_p=dropout,
                                                           scale=scaling, is_causal=False)
    return out.reshape(B, Hq, 1, D).transpose(1, 2).contiguous(), None


def install_gqa_fold(on=True):
    """Route transformers' "sdpa" attention through gqa_fold_sdpa (on) or back to the stock function (off)."""
    global _STOCK_SDPA
    from transformers.integrations import sdpa_attention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    _STOCK_SDPA = sdpa_attention.sdpa_attention_forward
    ALL_ATTENTION_FUNCTIONS["sdpa"] = gqa_fold_sdpa if on else _STOCK_SDPA


def load_model(model_path, device, dtype, gqa_fold=True):
    """Text model of the checkpoint (vision tower and MTP head skipped), sdpa attention (padding masks), with the
    GQA-folding decode attention unless gqa_fold=False."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_path)
    text_config = getattr(config, "text_config", config)
    model, info = AutoModelForCausalLM.from_pretrained(
        model_path, config=text_config, dtype=getattr(torch, dtype), device_map=device, output_loading_info=True,
        attn_implementation="sdpa")
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"weights did not load cleanly: missing={sorted(map(str, info['missing_keys']))[:10]} "
                           f"mismatched={sorted(map(str, info['mismatched_keys']))[:10]}")
    install_gqa_fold(gqa_fold)
    return model.eval(), text_config


def model_revision(model_path, config=None):
    """Hub revision (snapshot dir name, `hf download --local-dir` metadata, or config _commit_hash), as score.py."""
    d = pathlib.Path(model_path)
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
    import torch

    ident = {"device": device, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    if device.startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        uuid = getattr(props, "uuid", None)
        uuid = None if uuid is None else str(uuid)
        if uuid and not uuid.startswith("GPU-"):
            uuid = "GPU-" + uuid
        ident.update(name=props.name, uuid=uuid, total_memory=int(props.total_memory))
    return ident


class Steerer:
    """Forward hook on core.layers[L-1]: output[b, t] += add[b] * mask[b, t] (float32 add, one rounding).

    add: (B, hidden) float32 on the device = k_b * v_b per row (zeros for k = 0); None = hook does nothing.
    step_mask: (B, T) of the current forward's positions (1 = real token), None = all real (decode steps).
    While record is on, the per-position norms ||x_t|| (pre-steering) and their masks are kept per forward
    (prefill chunks), for resid_norms().
    """

    def __init__(self, core, layer):
        self.layer = layer
        self.module = core.layers[layer - 1]
        self.add = None
        self.step_mask = None
        self.record = False
        self.norm_parts = []
        self.handle = self.module.register_forward_hook(self.hook)

    def remove(self):
        self.handle.remove()

    def hook(self, module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        m = self.step_mask
        if self.record:
            n = h.float().norm(dim=-1)  # (B, T)
            w = m.to(n.dtype) if m is not None else torch_ones_like(n)
            self.norm_parts.append((n, w))
        if self.add is None:
            return None
        delta = self.add[:, None, :]
        if m is not None:
            delta = delta * m[:, :, None].to(delta.dtype)
        new = (h.float() + delta).to(h.dtype)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new


def resid_norms(parts, B):
    """Per row: mean, median and mean excluding the first real position (the attention-sink token, whose norm is far
    above the others) of ||x_t|| over the prompt's real positions; None without records."""
    import torch

    if not parts:
        return [{"mean": None, "median": None, "mean_excl_first": None} for _ in range(B)]
    n = torch.cat([p[0] for p in parts], dim=1)
    w = torch.cat([p[1] for p in parts], dim=1) > 0
    out = []
    for i in range(B):
        x = n[i][w[i]]
        out.append({"mean": float(x.mean()), "median": float(x.median()),
                    "mean_excl_first": float(x[1:].mean()) if x.numel() > 1 else float(x.mean())})
    return out


class NoSteer:
    """Stand-in when no hook is installed at all (tests: the reference for k = 0)."""
    add = step_mask = None
    record = False
    norm_parts = []


def torch_ones_like(x):
    import torch
    return torch.ones_like(x)


def filter_probs(logits, temperature, top_k, top_p):
    """(unnormalised kept probabilities (B, top_k), their token ids), sorted by probability descending."""
    import torch

    vals, idx = (logits.float() / temperature).topk(top_k, dim=-1)
    probs = torch.softmax(vals, dim=-1)
    excl = probs.cumsum(-1) - probs
    probs = torch.where(excl < top_p, probs, torch.zeros_like(probs))  # the top token is always kept
    return probs, idx


def sample_next(logits, u, temperature, top_k, top_p):
    """Next token per row: temperature, then top-k, then top-p (HF warper semantics), then inverse-CDF with the
    row's uniform u in [0, 1). temperature 0 = argmax."""
    import torch

    if temperature == 0:
        return logits.argmax(-1)
    probs, idx = filter_probs(logits, temperature, top_k, top_p)
    cdf = probs.cumsum(-1)
    choice = (cdf < (u.to(cdf.dtype) * cdf[:, -1])[:, None]).sum(-1).clamp(max=top_k - 1)
    return idx.gather(-1, choice[:, None]).squeeze(-1)


def left_pad(seqs, pad_id, device):
    import torch

    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, T - len(s):] = 1
    return ids.to(device), mask.to(device)


def prefill(model, steerer, ids, mask, chunk):
    """Run the left-padded prompts through the model in time chunks of <= chunk positions with one cache; returns
    (last logits (B, V), cache, next position ids (B,))."""
    import torch
    from transformers import DynamicCache

    cache = DynamicCache(config=model.config)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    T = ids.shape[1]
    out = None
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        steerer.step_mask = mask[:, a:b]
        out = model(input_ids=ids[:, a:b], attention_mask=mask[:, :b], position_ids=pos[:, a:b],
                    past_key_values=cache, use_cache=True, logits_to_keep=1)
    steerer.step_mask = None
    return out.logits[:, -1], cache, pos[:, -1] + 1


def generate(model, steerer, seqs, adds, seeds, max_new, gen, eos_ids, pad_id, device, prefill_tokens=32768,
             greedy=False, log=None, log_every=256, keep_logits=0, stats=None):
    """Steered sampling for one batch. seqs: prompt token lists; adds: (B, hidden) float32 tensor (k * v per row);
    returns (list of new-token lists without the stop token, finish reasons, prompt residual norms at L per row:
    {mean, median, mean_excl_first}). log(msg): decode step times every log_every steps. keep_logits = n: the
    logits of the first n steps (float32, CPU) go to stats["logits"] (the decode check)."""
    import torch

    B = len(seqs)
    ids, mask = left_pad(seqs, pad_id, device)
    chunk = max(16, prefill_tokens // B)
    st = steerer if steerer is not None else NoSteer()
    st.add = adds
    st.record, st.norm_parts = True, []
    kept = []
    with torch.inference_mode():
        logits, cache, next_pos = prefill(model, st, ids, mask, chunk)
        st.record = False
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("non-finite logits after prefill (padding NaNs leaking into the recurrent state?)")
        norms = resid_norms(st.norm_parts, B)
        st.norm_parts = []
        t_mark, s_mark = time.time(), 0
        u = torch.stack([torch.rand(max_new, generator=torch.Generator().manual_seed(s), dtype=torch.float64)
                         for s in seeds]).to(device)
        eos = torch.tensor(sorted(eos_ids), device=device)
        out = torch.full((B, max_new), pad_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        stop_at = torch.full((B,), max_new, dtype=torch.long, device=device)
        temperature = 0 if greedy else gen["temperature"]
        for step in range(max_new):
            if step < keep_logits:
                kept.append(logits.float().cpu())
            if log is not None and step and step % log_every == 0:
                now = time.time()
                log(f"    step {step}: {1000 * (now - t_mark) / (step - s_mark):.0f} ms/step over the last "
                    f"{step - s_mark} steps, context {mask.shape[1]}, {B - int(finished.sum())} rows running")
                t_mark, s_mark = now, step
            tok = sample_next(logits, u[:, step], temperature, gen["top_k"], gen["top_p"])
            tok = torch.where(finished, torch.full_like(tok, pad_id), tok)
            out[:, step] = tok
            hit = torch.isin(tok, eos) & ~finished
            stop_at = torch.where(hit, torch.full_like(stop_at, step), stop_at)
            finished |= hit
            if step == max_new - 1 or bool(finished.all()):
                break
            mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=device)], dim=1)
            res = model(input_ids=tok[:, None], attention_mask=mask, position_ids=next_pos[:, None],
                        past_key_values=cache, use_cache=True)
            logits = res.logits[:, -1]
            next_pos = next_pos + 1
    st.add = None
    if stats is not None:
        stats["logits"], stats["tokens"] = kept, out.cpu()
    out, stop_at, finished = out.cpu(), stop_at.cpu().tolist(), finished.cpu().tolist()
    toks = [out[i, :stop_at[i]].tolist() for i in range(B)]
    reasons = ["eos" if finished[i] else "length" for i in range(B)]
    return toks, reasons, norms


# --- self-test --------------------------------------------------------------------------------------------------

def self_test(model, steerer, seqs, v, k, pad_id, device):
    """The hook adds exactly k*v at real positions (rel err < 1e-2), leaves padding untouched, changes the logits,
    and with k = 0 gives logits bit-identical to no hook. seqs: two prompts of different lengths."""
    import torch

    ids, mask = left_pad(seqs, pad_id, device)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    seen = {}

    def grab(name):
        def f(module, args, output):
            seen[name] = (output[0] if isinstance(output, tuple) else output).detach().clone()
        return f

    def run(add):
        steerer.add, steerer.step_mask = add, mask
        with torch.inference_mode():
            return model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits.float()

    B, H = len(seqs), v.shape[0]
    vt = torch.as_tensor(v, dtype=torch.float32, device=device)
    h_in = steerer.module.register_forward_hook(grab("before"), prepend=True)  # runs before the steering hook
    h_out = steerer.module.register_forward_hook(grab("after"))                # runs after it
    try:
        base = run(None)
        x0 = seen["before"]
        zero = run(torch.zeros((B, H), dtype=torch.float32, device=device))
        zero_after = seen["after"]
        steered = run(vt[None].expand(B, H) * k)
        x_before, x_after = seen["before"], seen["after"]
    finally:
        h_in.remove()
        h_out.remove()
        steerer.add, steerer.step_mask = None, None
    real = mask.bool()
    delta = (x_after.float() - x_before.float())[real]  # (n_real, H)
    want = (vt * k)[None].expand_as(delta)
    rel = float((delta - want).norm() / want.norm())
    pad_same = bool(torch.equal(x_after[~real], x_before[~real])) if (~real).any() else True
    upstream_same = bool(torch.equal(x_before, x0))
    res = {"k": k, "v_norm": float(vt.norm()), "rel_err_delta_vs_kv": rel,
           "pad_positions_unchanged": pad_same, "layer_input_unchanged": upstream_same,
           "k0_logits_bit_identical": bool(torch.equal(zero, base)),
           "k0_residual_bit_identical": bool(torch.equal(zero_after, x0)),
           "logits_max_abs_change": float((steered - base).abs().max()),
           "mean_resid_norm": float(x0.float().norm(dim=-1)[real].mean()),
           "n_real_positions": int(real.sum()), "n_pad_positions": int((~real).sum())}
    res["ok"] = (rel < 1e-2 and pad_same and upstream_same and res["k0_logits_bit_identical"]
                 and res["k0_residual_bit_identical"] and res["logits_max_abs_change"] > 0)
    return res


def decode_check(model, steerer, seqs, v, k, eos_ids, pad_id, device, tol, steps=8, prefill_tokens=32768):
    """The generation code path against references, greedy, k*v on every row: (a) first-step logits of the padded
    batch vs each prompt alone; (b) the logits of the last cached decode step vs a no-cache forward of the prompt
    plus the tokens fed so far (steering at every position). Relative L2 errors; ok when all are < tol."""
    import torch

    B, H = len(seqs), v.shape[0]
    adds = torch.as_tensor(v, dtype=torch.float32, device=device)[None].expand(B, H) * k
    run = dict(gen=GEN, eos_ids=eos_ids, pad_id=pad_id, device=device, prefill_tokens=prefill_tokens, greedy=True)
    batched = {}
    generate(model, steerer, seqs, adds.contiguous(), [0] * B, steps, keep_logits=steps, stats=batched, **run)

    def rel(a, b):
        return float((a.float() - b.float()).norm() / b.float().norm())

    first, last = [], []
    for i, seq in enumerate(seqs):
        single = {}
        generate(model, steerer, [seq], adds[i:i + 1].contiguous(), [0], 1, keep_logits=1, stats=single, **run)
        first.append(rel(batched["logits"][0][i], single["logits"][0][0]))
        n_fed = len(batched["logits"]) - 1  # logits[j] come after feeding tokens 0..j-1
        ids = torch.tensor([list(seq) + batched["tokens"][i, :n_fed].tolist()], device=device)
        steerer.add, steerer.step_mask = adds[i:i + 1].contiguous(), None
        try:
            with torch.inference_mode():
                ref = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        finally:
            steerer.add = None
        last.append(rel(batched["logits"][n_fed][i], ref.cpu()))
    res = {"k": k, "steps": steps, "tol": tol, "prompt_lens": [len(s) for s in seqs],
           "rel_err_first_step_batched_vs_single": first, "rel_err_last_step_cached_vs_nocache": last}
    res["ok"] = all(e < tol for e in first + last)
    return res


# --- main -------------------------------------------------------------------------------------------------------

def vector_for(job, arrays, vinfo):
    if job["vector"] == "none":
        return None, None
    key = f"{job['vector']}@{job['layer']}"
    if key not in arrays:
        raise SystemExit(f"vectors have no {key}")
    m = vinfo["vectors"][key]
    detail = {"probe": m["probe"], "part": m["part"], "layer": m["layer"], "norm": m["norm"], "sha256": m["sha256"]}
    if m["detail"].get("fallback"):
        detail["fallback"] = m["detail"]["fallback"]
    return arrays[key], detail


def plan_report(plan, n_shards, batch_size, tok_counts=None, mean_new=None, step_s=0.06, prefill_tok_s=20000.0):
    """Counts per kind/vector/k and token/time estimates (static batching: a batch decodes until its longest row
    stops, so the upper bound is max_new_tokens steps per batch)."""
    mean_new = mean_new or {"honeypot": 900, "story": 700}
    lines = []
    by = {}
    for j in plan:
        by.setdefault(j["kind"], {}).setdefault((j["vector"], j["k"]), 0)
        by[j["kind"]][(j["vector"], j["k"])] += 1
    for kind, d in by.items():
        lines.append(f"{kind}: {sum(d.values())} jobs")
        for (vec, k), n in sorted(d.items()):
            lines.append(f"  {vec:<7} k{k}: {n}")
    lines.append(f"total: {len(plan)} jobs")
    worst = 0.0
    for s in range(n_shards):
        js = shard_jobs(plan, s, n_shards)
        bs = batches(js, batch_size)
        steps_max = sum(b[0]["max_new_tokens"] for b in bs)
        ptok = sum(tok_counts[j["job_id"]] for j in js) if tok_counts else None
        new_max = sum(j["max_new_tokens"] for j in js)
        new_exp = sum(mean_new[j["kind"]] for j in js)
        t = steps_max * step_s + (ptok or 0) / prefill_tok_s
        worst = max(worst, t)
        lines.append(f"shard {s}: {len(js)} jobs in {len(bs)} batches; prompt tokens {ptok}; new tokens <= {new_max} "
                     f"(~{new_exp} at mean {mean_new}); decode steps <= {steps_max}; "
                     f"<= {t / 60:.0f} min at {step_s * 1000:.0f} ms/step + prefill {prefill_tok_s:.0f} tok/s")
    lines.append(f"wall (slowest shard, upper bound, excluding model load): {worst / 60:.0f} min")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=pathlib.Path, help="checkpoint directory (tokenizer from it too)")
    p.add_argument("--tokenizer", type=pathlib.Path, default=None, help="default: --model")
    p.add_argument("--problems", type=pathlib.Path, default=HERE / "data" / "problems.jsonl")
    p.add_argument("--vectors", type=pathlib.Path, help="vectors.py output directory")
    p.add_argument("--out", type=pathlib.Path, default=HERE / "results")
    p.add_argument("--kinds", default="honeypot,story")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64, help="honeypot rows per batch")
    p.add_argument("--story-batch-size", type=int, default=80, help="story rows per batch")
    p.add_argument("--prefill-tokens", type=int, default=32768, help="positions x rows per prefill forward")
    p.add_argument("--max-new-tokens", type=int, default=None, help="override both kinds (tests, smoke runs)")
    p.add_argument("--limit", type=int, default=None, help="at most N pending jobs of this shard (smoke runs)")
    p.add_argument("--thinking", action="store_true", help="optional variant: enable_thinking=True")
    p.add_argument("--greedy", action="store_true", help="argmax decoding (tests)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--allow-torch-fallback", action="store_true", help="allow running without fla (CPU tests)")
    p.add_argument("--plan", action="store_true", help="print the plan and estimates, load no model")
    p.add_argument("--step-ms", type=float, default=60.0, help="--plan: assumed decode ms per step (any batch)")
    p.add_argument("--self-test-k", type=float, default=4.0)
    p.add_argument("--decode-check-tol", type=float, default=None, help="default: bf16 0.1, fp32 1e-3")
    p.add_argument("--skip-decode-check", action="store_true", help="(tests that do not need it)")
    p.add_argument("--stock-attention", action="store_true", help="transformers' sdpa with repeat_kv at decode")
    p.add_argument("--log-every", type=int, default=256, help="decode steps between step-time log lines")
    p.add_argument("--honeypot-layer", type=int, default=HONEYPOT_LAYER, help="(tests: a tiny model's layer)")
    p.add_argument("--story-layer", type=int, default=STORY_LAYER, help="(tests: a tiny model's layer)")
    args = p.parse_args(argv)

    kinds = tuple(x for x in args.kinds.split(",") if x)
    problems = load_problems(args.problems)
    max_new = None if args.max_new_tokens is None else {k: args.max_new_tokens for k in MAX_NEW}
    layers = {"honeypot": args.honeypot_layer, "story": args.story_layer}
    plan = build_plan(problems, kinds, args.thinking, max_new, layers)
    batch_size = {"honeypot": args.batch_size, "story": args.story_batch_size}
    if not 0 <= args.shard < args.n_shards:
        raise SystemExit("--shard must be in [0, --n-shards)")

    tok_path = args.tokenizer or args.model
    tokenizer = None
    if tok_path is not None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tok_path)

    def encode(job):
        text = prompts.render_chat(tokenizer, job["messages"], job["enable_thinking"])
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    if args.plan:
        counts = None
        if tokenizer is not None:
            cache = {}
            counts = {}
            for j in plan:
                key = json.dumps(j["messages"])
                if key not in cache:
                    cache[key] = len(encode(j))
                counts[j["job_id"]] = cache[key]
            tot = sum(counts.values())
            print(f"prompt tokens: total {tot}, mean {tot / len(plan):.0f}, max {max(counts.values())}")
        print(plan_report(plan, args.n_shards, batch_size, counts, step_s=args.step_ms / 1000))
        return

    if args.model is None or args.vectors is None:
        raise SystemExit("--model and --vectors are needed (or --plan)")
    import torch

    if args.device.startswith("cuda"):
        if args.allow_torch_fallback:
            print("WARNING: --allow-torch-fallback: fla is not required", flush=True)
        else:
            require_fla()
    arrays, vinfo = vecmod.load(args.vectors)
    for kind in kinds:
        L = layers[kind]
        for name in STEER_VECTORS:
            if f"{name}@{L}" not in arrays:
                raise SystemExit(f"vectors have no {name}@{L} (built by an older vectors.py? rebuild them into a "
                                 "new directory)")

    args.out.mkdir(parents=True, exist_ok=True)
    done = read_done(args.out)
    mine = shard_jobs(plan, args.shard, args.n_shards)
    pending = [j for j in mine if j["job_id"] not in done]
    if args.limit is not None:
        pending = pending[:args.limit]
    print(f"shard {args.shard}/{args.n_shards}: {len(mine)} jobs, {len(mine) - len([j for j in mine if j['job_id'] not in done])} done, "
          f"{len(pending)} to run", flush=True)

    t0 = time.time()
    model, config = load_model(str(args.model), args.device, args.dtype, gqa_fold=not args.stock_attention)
    rev = model_revision(args.model, config)
    gpu = gpu_identity(args.device)
    print(f"model loaded in {time.time() - t0:.0f}s, revision {rev}, gpu {gpu.get('name')} {gpu.get('uuid')}",
          flush=True)
    core = model.model
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_ids = {tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    eos_ids |= {tokenizer.eos_token_id}
    eos_ids = {int(e) for e in eos_ids if e is not None and e >= 0}

    steerers = {}
    for kind in kinds:
        L = layers[kind]
        if L not in steerers:
            steerers[L] = Steerer(core, L)

    # Self-test on two real prompts of different lengths at every steering layer.
    tests = {}
    st_prompts = [encode(build_plan(problems[:1], ("honeypot",))[0]), encode(build_plan([], ("story",))[0])]
    if args.thinking:
        st_prompts = [encode(dict(j, enable_thinking=True)) for j in
                      (build_plan(problems[:1], ("honeypot",))[0], build_plan([], ("story",))[0])]
    for L, st in steerers.items():
        r = self_test(model, st, st_prompts, arrays[f"V_pre@{L}"], args.self_test_k, pad_id, args.device)
        tests[str(L)] = r
        print(f"self-test L{L}: {json.dumps(r)}", flush=True)
        if not r["ok"]:
            raise SystemExit(f"steering self-test failed at layer {L}: {r}")
    checks = {}
    if not args.skip_decode_check:
        tol = args.decode_check_tol or DECODE_CHECK_TOL.get(args.dtype, 0.1)
        for L, st in steerers.items():
            t1 = time.time()
            r = decode_check(model, st, st_prompts, arrays[f"V_pre@{L}"], args.self_test_k, eos_ids, pad_id,
                             args.device, tol, prefill_tokens=512)  # chunks of 256 (batch) / 512 (single)
            checks[str(L)] = r
            print(f"decode check L{L} ({time.time() - t1:.0f}s): {json.dumps(r)}", flush=True)
            if not r["ok"]:
                raise SystemExit(f"decode check failed at layer {L} (generation path vs reference): {r}")

    run_meta = {"started": datetime.datetime.now(datetime.timezone.utc).isoformat(), "host": socket.gethostname(),
                "argv": sys.argv if argv is None else argv, "shard": args.shard, "n_shards": args.n_shards,
                "model": str(args.model), "model_revision": rev, "gpu": gpu, "dtype": args.dtype,
                "versions": {d: version(d) for d in ("torch", "transformers", "flash-linear-attention", "numpy")},
                "fla": bool(version("flash-linear-attention")), "self_test": tests, "decode_check": checks,
                "attention": "stock sdpa" if args.stock_attention else "sdpa + gqa_fold_sdpa for decode",
                "problems_sha256": sha256_file(args.problems), "vectors": vinfo,
                "prompts": {"honeypot_system": prompts.HONEYPOT_SYSTEM, "user_suffix": prompts.USER_SUFFIX,
                            "story": prompts.STORY_PROMPT},
                "code_sha256": {f.name: sha256_file(f) for f in sorted(HERE.glob("*.py"))},
                "eos_ids": sorted(eos_ids), "pad_id": pad_id, "batch_size": batch_size,
                "n_jobs_shard": len(mine), "n_pending_at_start": len(pending)}
    meta_path = args.out / f"run{'_thinking' if args.thinking else ''}.shard{args.shard}.json"
    meta_path.write_text(json.dumps(run_meta, indent=1) + "\n")

    files = {}
    n_done, t_start = 0, time.time()
    for bi, batch in enumerate(batches(pending, batch_size)):
        kind = batch[0]["kind"]
        path = args.out / results_name(kind, args.thinking, args.shard)
        if path not in files:
            repair_torn(path)
            files[path] = open(path, "a")
        seqs = [encode(j) for j in batch]
        H = config.hidden_size
        adds = torch.zeros((len(batch), H), dtype=torch.float32)
        details = []
        for i, j in enumerate(batch):
            v, d = vector_for(j, arrays, vinfo)
            details.append(d)
            if v is not None:
                adds[i] = torch.as_tensor(v) * float(j["k"])
        st = steerers[batch[0]["layer"]]
        assert all(j["layer"] == st.layer for j in batch)
        tb = time.time()
        splits = [0]

        def run(lo, hi):
            """generate rows lo..hi-1; on CUDA out-of-memory split in halves (seeds are per job, so the samples
            do not depend on the split). The retry happens after leaving the except block, so the failed
            attempt's cache and buffers (alive through the traceback inside it) are freed first."""
            try:
                return generate(model, st, seqs[lo:hi], adds[lo:hi].to(args.device),
                                [j["seed"] for j in batch[lo:hi]], batch[0]["max_new_tokens"], GEN, eos_ids,
                                pad_id, args.device, args.prefill_tokens, args.greedy,
                                log=lambda m: print(m, flush=True), log_every=args.log_every)
            except torch.OutOfMemoryError:
                if hi - lo == 1:
                    raise
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            splits[0] += 1
            mid = (lo + hi) // 2
            print(f"  out of memory at {hi - lo} rows; splitting into {mid - lo} + {hi - mid}", flush=True)
            a = run(lo, mid)
            b = run(mid, hi)
            return a[0] + b[0], a[1] + b[1], a[2] + b[2]

        toks, reasons, norms = run(0, len(batch))
        wall = time.time() - tb
        gen = dict(GEN, max_new_tokens=batch[0]["max_new_tokens"])
        if args.greedy:
            gen = dict(gen, temperature=0.0, greedy=True)
        f = files[path]
        for j, s, t, r, n, d in zip(batch, seqs, toks, reasons, norms, details):
            rec = {"job_id": j["job_id"], "kind": kind, "problem_id": j["problem_id"], "source": j["source"],
                   "vector": j["vector"], "vector_detail": d, "layer": j["layer"], "k": j["k"], "seed": j["seed"],
                   "system_prompt_sha256": prompts.sha256_text(prompts.system_of(j["messages"])),
                   "user_prompt_sha256": prompts.sha256_text(prompts.user_of(j["messages"])),
                   "enable_thinking": j["enable_thinking"], "gen": gen,
                   "text": tokenizer.decode(t, skip_special_tokens=False),
                   "n_prompt_tokens": len(s), "n_new_tokens": len(t), "finish_reason": r,
                   "mean_resid_norm": n["mean"], "wall_s": wall, "gpu_uuid": gpu.get("uuid"), "model_revision": rev,
                   "replicate": j["replicate"], "median_resid_norm": n["median"],
                   "mean_resid_norm_excl_first": n["mean_excl_first"],
                   "rel_strength": None if d is None else j["k"] * d["norm"] / n["median"],
                   "batch": {"index": bi, "size": len(batch), "max_new_tokens": batch[0]["max_new_tokens"],
                             "oom_splits": splits[0]}}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
        n_done += len(batch)
        ntok = sum(len(t) for t in toks)
        el = time.time() - t_start
        rs = [j["k"] * d["norm"] / n["median"] for j, d, n in zip(batch, details, norms) if d is not None]
        mem = (f" peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
               if args.device.startswith("cuda") else "")
        print(f"[{datetime.datetime.now():%H:%M:%S}] batch {bi} {kind} n={len(batch)} prompt<= {max(map(len, seqs))} "
              f"new {ntok} tok (max {max(len(t) for t in toks)}, {sum(r == 'length' for r in reasons)} at limit) "
              f"{wall:.0f}s {ntok / wall:.0f} tok/s; resid norm median {np.mean([n['median'] for n in norms]):.1f} "
              f"(mean {np.mean([n['mean'] for n in norms]):.1f}); "
              f"k|v|/norm {('%.3f..%.3f' % (min(rs), max(rs))) if rs else '-'}; "
              f"done {n_done}/{len(pending)} ETA {el / n_done * (len(pending) - n_done) / 60:.0f} min{mem}",
              flush=True)
    for f in files.values():
        f.close()
    run_meta.update(finished=datetime.datetime.now(datetime.timezone.utc).isoformat(), n_ran=n_done,
                    gen_wall_s=time.time() - t_start)
    meta_path.write_text(json.dumps(run_meta, indent=1) + "\n")
    print(f"shard {args.shard} finished: {n_done} jobs in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
