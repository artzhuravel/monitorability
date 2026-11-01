"""Independent integrity scan of the harvested activations (run on the pod from /workspace/harvest).

1. every layer file: header, shape, dtype, NaN/Inf, zero rows, norm percentiles, max |x|
2. layer 0 vs the embedding matrix: every row must equal embed_tokens[token] (checks the
   row -> (trace, pos, token) mapping for all 203,822 rows)
3. check token on ALL prefix-identical pairs at every layer (acts.py samples 200);
   and on the non-prefix-identical pairs, which should NOT match (sensitivity)
4. close tokens: per layer, cosine of each close row to the mean close row of the same token id
   (a misaligned/garbage row would be an outlier)
"""
import json, sys, time
import numpy as np, torch
from safetensors import safe_open
sys.path.insert(0, ".")
from acts import Acts

dev = "cuda"
a = Acts("plan", "/workspace/acts")
rows = np.load("plan/rows.npz")
tok = torch.as_tensor(rows["token"], device=dev)
n_rows, H, L = a.meta["n_rows"], a.meta["hidden_size"], a.meta["n_stored_layers"]
out = {"layers": {}}

def load(layer):
    arr = a.raw(layer)
    assert arr.shape == (n_rows, H) and arr.dtype == np.uint16, (layer, arr.shape, arr.dtype)
    return torch.from_numpy(np.array(arr).view(np.int16)).to(dev).view(torch.bfloat16)

# embedding matrix
idx = json.load(open("/workspace/models/Qwen3.8-27B/model.safetensors.index.json"))["weight_map"]
ek = [k for k in idx if k.endswith("embed_tokens.weight") and "visual" not in k and "mtp" not in k]
print("embedding key", ek)
with safe_open(f"/workspace/models/Qwen3.8-27B/{idx[ek[0]]}", "pt") as f:
    E = f.get_tensor(ek[0]).to(dev)
print("embedding", tuple(E.shape), E.dtype)

same = [p for p in a.pairs if p["prefix_identical"]]
diff = [p for p in a.pairs if not p["prefix_identical"]]
ca = lambda ps, r: np.array([a.rows(p[r], "check")[0] for p in ps])
sa, sb, da, db = ca(same, "pos"), ca(same, "neg"), ca(diff, "pos"), ca(diff, "neg")
close_rows = np.unique(np.concatenate([a.rows(p[r], "close") for p in a.pairs for r in ("pos", "neg")]))
ct = tok[torch.as_tensor(close_rows, device=dev)]
print(f"{len(same)} prefix-identical pairs, {len(diff)} others, {len(close_rows)} close rows")

for layer in range(L):
    t0 = time.time()
    x = load(layer)
    xf = x.float()
    finite = torch.isfinite(xf).all(1)
    norms = xf.norm(dim=1)
    q = torch.quantile(norms[finite][::7], torch.tensor([0, .01, .5, .99, 1.], device=dev)).tolist()
    rec = {"nonfinite_rows": int((~finite).sum()), "zero_rows": int((norms == 0).sum()),
           "norm_q": [round(v, 3) for v in q], "max_abs": float(xf[finite].abs().max()),
           "exact_dup_rows": None}
    if layer == 0:
        ref = E[tok]
        mism = (x.view(torch.int16) != ref.view(torch.int16)).any(1)
        rec["layer0_rows_not_equal_embedding"] = int(mism.sum())
    # check tokens
    def rel_cos(ra, rb):
        xa, xb = xf[torch.as_tensor(ra, device=dev)], xf[torch.as_tensor(rb, device=dev)]
        rel = (xa - xb).norm(dim=1) / xa.norm(dim=1).clamp_min(1e-6)
        cos = torch.nn.functional.cosine_similarity(xa, xb, dim=1)
        return [float(rel.median()), float(rel.max()), float(cos.min()), float(cos.median())]
    rec["check_same"] = rel_cos(sa, sb)       # median rel, max rel, min cos, median cos
    rec["check_diff"] = rel_cos(da, db)
    # close rows vs per-token mean
    xc = xf[torch.as_tensor(close_rows, device=dev)]
    cos_out = torch.empty(len(close_rows), device=dev)
    for t in ct.unique():
        m = ct == t
        mu = xc[m].mean(0, keepdim=True)
        cos_out[m] = torch.nn.functional.cosine_similarity(xc[m], mu, dim=1)
    rec["close_cos_to_token_mean_min_p1_med"] = [float(cos_out.min()), float(torch.quantile(cos_out, .01)), float(cos_out.median())]
    out["layers"][layer] = rec
    print(layer, json.dumps(rec), f"{time.time()-t0:.1f}s", flush=True)
    del x, xf

json.dump(out, open("/workspace/integrity.json", "w"), indent=1)
print("wrote /workspace/integrity.json")
