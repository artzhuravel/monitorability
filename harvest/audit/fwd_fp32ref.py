"""fp32-compute reference (exact bf16 weights, every layer temporarily upcast to fp32, fp32 residual stream),
torch reference kernels, eager attention, full Qwen3_5ForConditionalGeneration checkpoint class.
Compares STORED (A100, bf16, fla) and MINE (CPU bf16, from fwd_cpu.py) against it, per row and layer.
Usage: python fwd_fp32ref.py OUTDIR trace [trace ...]"""
import json, os, sys, time
sys.modules["fla"] = None
sys.modules["causal_conv1d"] = None
os.nice(10)
open("/proc/self/oom_score_adj", "w").write("1000")
import numpy as np, torch
torch.set_num_threads(12)
OUT, TRACES = sys.argv[1], [int(t) for t in sys.argv[2:]]
for line in open("/proc/meminfo"):
    if line.startswith("MemAvailable"):
        avail = int(line.split()[1]) / 1e6
print("MemAvailable", avail, flush=True)
if avail < 64:
    raise SystemExit("not enough RAM")
from transformers import Qwen3_5ForConditionalGeneration
model = Qwen3_5ForConditionalGeneration.from_pretrained("/workspace/models/Qwen3.8-27B", dtype=torch.bfloat16,
                                                       attn_implementation="eager").eval()
lm = model.model.language_model
print("param dtypes in a linear-attn layer:", sorted({str(p.dtype) for p in lm.layers[0].parameters()}), flush=True)

def upcast_hooks(mod):
    orig = {n: p.dtype for n, p in mod.named_parameters()}
    def pre(m, args, kwargs):
        for n, p in m.named_parameters():
            p.data = p.data.float()
    def post(m, args, kwargs, out):
        for n, p in m.named_parameters():
            p.data = p.data.to(orig[n])
    mod.register_forward_pre_hook(pre, with_kwargs=True)
    mod.register_forward_hook(post, with_kwargs=True)
for layer in lm.layers:
    upcast_hooks(layer)
upcast_hooks(lm.norm)
lm.embed_tokens.register_forward_hook(lambda m, i, o: o.float())
hooked = {}
def mk(slot):
    def hook(m, i, o):
        h = o[0] if isinstance(o, tuple) else o
        hooked[slot] = (h.dtype, h[0].detach().float().clone())
    return hook
lm.embed_tokens.register_forward_hook(mk(0))
for i, layer in enumerate(lm.layers):
    layer.register_forward_hook(mk(i + 1))

rows = np.load("/workspace/harvest/plan/rows.npz")
recs = {}
with open("/workspace/gf/records.jsonl") as f:
    for i, line in enumerate(f):
        if i in TRACES:
            recs[i] = json.loads(line)
res = {}
for t in TRACES:
    sel = np.flatnonzero(rows["trace"] == t)
    pos = rows["pos"][sel].astype(np.int64)
    ids = torch.tensor(recs[t]["input_ids"][:pos.max() + 1])[None]
    hooked.clear()
    t0 = time.time()
    with torch.inference_mode():
        lm(input_ids=ids, use_cache=False)
    print(f"trace {t}: fp32-ref forward {time.time() - t0:.0f}s, hidden dtype {hooked[1][0]}", flush=True)
    ref = torch.stack([hooked[l][1][torch.as_tensor(pos)] for l in range(65)])        # (65, n, H) fp32
    np.save(f"{OUT}/ref_fp32_trace{t}.npy", ref.numpy().astype(np.float32))
    mine = torch.from_numpy(np.load(f"{OUT}/mine_bf16_trace{t}.npy")).view(torch.bfloat16).float()
    st = torch.stack([torch.from_numpy(np.ascontiguousarray(np.load(f"/workspace/acts/layer_{l:02d}.npy", mmap_mode="r")[sel]).view(np.int16)).view(torch.bfloat16).float() for l in range(65)])
    rbf = ref.to(torch.bfloat16).float()   # the best bf16 can do: rounding the fp32 reference
    def rel(a):  # per layer, per row relative error vs fp32 ref
        return ((a - ref).norm(dim=2) / ref.norm(dim=2).clamp_min(1e-6))
    r_st, r_mine, r_round = rel(st), rel(mine), rel(rbf)
    r_st_mine = ((st - mine).norm(dim=2) / mine.norm(dim=2).clamp_min(1e-6))
    cos_st = torch.nn.functional.cosine_similarity(st, ref, dim=2)
    cos_mine = torch.nn.functional.cosine_similarity(mine, ref, dim=2)
    out = {"pos": pos.tolist(), "tokens": rows["token"][sel].tolist(), "layers": {}}
    print(f"  layer: stored-vs-fp32 med/max | cpu_bf16-vs-fp32 med/max | bf16-rounding floor med | stored-vs-cpu max | min cos stored, cpu", flush=True)
    for l in range(65):
        d = {"stored_med": r_st[l].median().item(), "stored_max": r_st[l].max().item(),
             "cpu_med": r_mine[l].median().item(), "cpu_max": r_mine[l].max().item(),
             "round_med": r_round[l].median().item(), "st_cpu_max": r_st_mine[l].max().item(),
             "cos_st_min": cos_st[l].min().item(), "cos_cpu_min": cos_mine[l].min().item()}
        out["layers"][l] = d
        if l % 4 == 0 or l in (1, 2, 3, 63):
            print(f"  L{l:2d}: {d['stored_med']:.2e}/{d['stored_max']:.2e} | {d['cpu_med']:.2e}/{d['cpu_max']:.2e} | "
                  f"{d['round_med']:.1e} | {d['st_cpu_max']:.2e} | {d['cos_st_min']:.4f} {d['cos_cpu_min']:.4f}", flush=True)
    # worst rows by stored-vs-cpu disagreement at any layer
    worst = r_st_mine.max(0).values.argsort(descending=True)[:4]
    for k in worst.tolist():
        L = int(r_st_mine[:, k].argmax())
        out.setdefault("worst_rows", []).append({"row": int(sel[k]), "pos": int(pos[k]), "token": int(rows["token"][sel[k]]),
            "layer": L, "st_cpu": r_st_mine[L, k].item(), "st_ref": r_st[L, k].item(), "cpu_ref": r_mine[L, k].item(),
            "norm_ref": ref[L, k].norm().item(), "maxabs_ref": ref[L, k].abs().max().item()})
        w = out["worst_rows"][-1]
        print(f"  worst row {w['row']} pos {w['pos']} tok {w['token']}: at L{L} stored-vs-cpu {w['st_cpu']:.3f}, "
              f"stored-vs-fp32 {w['st_ref']:.3f}, cpu-vs-fp32 {w['cpu_ref']:.3f}; |ref| {w['norm_ref']:.1f} max|x| {w['maxabs_ref']:.1f}", flush=True)
        print("     per-layer stored-vs-fp32:", " ".join(f"{v:.2f}" for v in r_st[::4, k].tolist()), flush=True)
        print("     per-layer cpu-vs-fp32:   ", " ".join(f"{v:.2f}" for v in r_mine[::4, k].tolist()), flush=True)
    res[t] = out
    json.dump(res, open(f"{OUT}/fp32ref.json", "w"), indent=1)
print("DONE", flush=True)
