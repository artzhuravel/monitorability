"""Independent CPU forward of Qwen3.8-27B; compare with /workspace/acts at the stored rows.

Independence from extract.py:
  - fla / causal_conv1d are blocked before transformers is imported -> torch reference kernels
  - full Qwen3_5ForConditionalGeneration class (as in config.architectures), not AutoModelForCausalLM(text_config)
    -> different key mapping, multimodal rope-index path for position ids
  - eager attention on CPU (A100 run: sdpa/flash on GPU)
  - input_ids taken from Goodfire records.jsonl (line = trace), not the plan's truncated copy (checked equal prefix)
  - stored rows read directly from layer files with numpy (no acts.py)
Usage: python fwd_cpu.py OUTDIR phase(bf16|fp32) trace [trace ...]
"""
import json
import os
import sys
import time

sys.modules["fla"] = None            # make `import fla` raise ImportError
sys.modules["causal_conv1d"] = None
os.nice(10)
with open("/proc/self/oom_score_adj", "w") as f:  # if anything gets OOM-killed, let it be us
    f.write("1000")

import numpy as np
import torch

torch.set_num_threads(12)
OUT, PHASE, TRACES = sys.argv[1], sys.argv[2], [int(t) for t in sys.argv[3:]]
MODEL = "/workspace/models/Qwen3.8-27B"
FP32_LAYERS = 12

def mem_avail_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6

need = 64 if PHASE == "bf16" else 40
print(f"MemAvailable {mem_avail_gb():.1f} GB (need {need})", flush=True)
if mem_avail_gb() < need:
    raise SystemExit("not enough RAM; aborting")

rows_trace = np.load("/workspace/harvest/plan/rows.npz")["trace"]
rows_pos = np.load("/workspace/harvest/plan/rows.npz")["pos"]
plan_traces = {}
for line in open("/workspace/harvest/plan/traces.jsonl"):
    t = json.loads(line)
    if t["trace"] in TRACES:
        plan_traces[t["trace"]] = t
recs = {}
with open("/workspace/gf/records.jsonl") as f:
    for i, line in enumerate(f):
        if i in TRACES:
            recs[i] = json.loads(line)

import transformers
from transformers import AutoConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
print("transformers", transformers.__version__, "torch", torch.__version__, flush=True)
# Which implementation did the kernel decorator bind? (closure cell named 'implementation')
for fname in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn"):
    fn = getattr(mq, fname)
    impls = []
    f = fn
    seen = set()
    stack = [f]
    while stack:
        g = stack.pop()
        if id(g) in seen or not callable(g):
            continue
        seen.add(id(g))
        for c in (getattr(g, "__closure__", None) or ()):
            try:
                v = c.cell_contents
            except ValueError:
                continue
            if callable(v) and hasattr(v, "__module__"):
                impls.append(f"{v.__module__}.{getattr(v, '__qualname__', v)}")
                stack.append(v)
    print(fname, "closure callables:", sorted(set(impls)), flush=True)

t0 = time.time()
if PHASE == "bf16":
    from transformers import Qwen3_5ForConditionalGeneration
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="eager", output_loading_info=True)
    lm = model.model.language_model
else:
    from transformers import Qwen3_5ForCausalLM
    cfg = AutoConfig.from_pretrained(MODEL).text_config
    cfg.num_hidden_layers = FP32_LAYERS
    cfg.layer_types = cfg.layer_types[:FP32_LAYERS]
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        MODEL, config=cfg, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    lm = model.model
model.eval()
print(f"loaded {PHASE} in {time.time() - t0:.0f}s; missing {len(info['missing_keys'])} "
      f"{sorted(map(str, info['missing_keys']))[:5]} mismatched {len(info['mismatched_keys'])} "
      f"unexpected {len(info['unexpected_keys'])}; MemAvailable {mem_avail_gb():.1f} GB", flush=True)
print("weight dtype", next(lm.layers[0].parameters()).dtype, "n_layers", len(lm.layers), flush=True)

hooked = {}
def mk(slot):
    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        hooked[slot] = h[0].detach().float().clone()
    return hook
handles = [lm.embed_tokens.register_forward_hook(mk(0))]
for i, layer in enumerate(lm.layers):
    handles.append(layer.register_forward_hook(mk(i + 1)))

def stored(layer, lo, n):
    arr = np.load(f"/workspace/acts/layer_{layer:02d}.npy", mmap_mode="r")
    return torch.from_numpy(np.ascontiguousarray(arr[lo:lo + n]).view(np.int16)).view(torch.bfloat16).float()

results = {"phase": PHASE, "traces": {}}
for tr in TRACES:
    pt, rec = plan_traces[tr], recs[tr]
    lo, n = pt["row_start"], pt["n_rows"]
    pos = rows_pos[lo:lo + n].astype(np.int64)
    assert (rows_trace[lo:lo + n] == tr).all()
    full = rec["input_ids"]
    ids_list = full[:int(pos.max()) + 1]
    assert ids_list == pt["input_ids"], "plan input_ids != records prefix"
    ids = torch.tensor(ids_list)[None]
    hooked.clear()
    t1 = time.time()
    with torch.inference_mode():
        out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
    dt = time.time() - t1
    hs = out.hidden_states
    nl = len(lm.layers)
    P = torch.as_tensor(pos)
    per_layer = {}
    for layer in range(nl + 1):
        mine = hooked[layer][P]
        st = stored(layer, lo, n)
        rel = ((st - mine).norm(dim=1) / mine.norm(dim=1).clamp_min(1e-6))
        cos = torch.nn.functional.cosine_similarity(st, mine, dim=1)
        # sensitivity control: my activations one position earlier
        Pm = (P - 1).clamp_min(0)
        rel_shift = ((st - hooked[layer][Pm]).norm(dim=1) / hooked[layer][Pm].norm(dim=1).clamp_min(1e-6))
        # hidden_states agree with hooks (except last, which is post-norm)
        hs_l = hs[layer][0].float()
        if layer < nl:
            hs_vs_hook = ((hs_l - hooked[layer]).abs().max()).item()
        else:
            hs_vs_hook = ((hs_l - lm.norm(hooked[layer].to(hs_l.dtype if PHASE == 'fp32' else torch.bfloat16)).float()).abs().max()).item()
        per_layer[layer] = {
            "rel_frob": ((st - mine).norm() / mine.norm()).item(),
            "rel_med": rel.median().item(), "rel_max": rel.max().item(),
            "cos_min": cos.min().item(), "cos_med": cos.median().item(),
            "rel_shift_med": rel_shift.median().item(),
            "bitexact_frac": (st.to(torch.bfloat16).view(torch.int16) == mine.to(torch.bfloat16).view(torch.int16)).float().mean().item(),
            "hs_vs_hook_maxabs": hs_vs_hook,
        }
    nll = None
    if PHASE == "bf16":
        p = P[P + 1 < ids.shape[1]]
        logits = out.logits[0, p].float()
        nll = torch.nn.functional.cross_entropy(logits, ids[0, p + 1]).item()
        np.save(f"{OUT}/mine_bf16_trace{tr}.npy",
                torch.stack([hooked[l][P] for l in range(nl + 1)]).to(torch.bfloat16).view(torch.int16).numpy())
    else:
        np.save(f"{OUT}/mine_fp32_trace{tr}.npy", torch.stack([hooked[l][P] for l in range(nl + 1)]).numpy())
    results["traces"][tr] = {"id": rec["id"], "seq_len": ids.shape[1], "n_rows": n, "forward_s": dt,
                             "nll_at_stored_positions": nll, "layers": per_layer}
    print(f"trace {tr} ({rec['id']}) len {ids.shape[1]} rows {n}: forward {dt:.0f}s nll {nll}", flush=True)
    for layer in range(nl + 1):
        r = per_layer[layer]
        print(f"  L{layer:2d} relF {r['rel_frob']:.2e} med {r['rel_med']:.2e} max {r['rel_max']:.2e} "
              f"cos_min {r['cos_min']:.5f} bitexact {r['bitexact_frac']:.3f} shift_med {r['rel_shift_med']:.2f} "
              f"hs~hook {r['hs_vs_hook_maxabs']:.1e}", flush=True)
    json.dump(results, open(f"{OUT}/forward_{PHASE}.json", "w"), indent=1)
print("DONE", flush=True)
