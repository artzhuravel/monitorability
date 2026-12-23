"""NLL at stored positions computed from the STORED (A100) layer-64 rows: final norm + lm_head from safetensors."""
import json, sys, os
sys.modules["fla"] = None
os.nice(10)
import numpy as np, torch
from safetensors import safe_open
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
torch.set_num_threads(2)
M = "/workspace/models/Qwen3.8-27B"
idx = json.load(open(f"{M}/model.safetensors.index.json"))["weight_map"]
def get(k):
    with safe_open(f"{M}/{idx[k]}", "pt") as f:
        return f.get_tensor(k)
norm = mq.Qwen3_5RMSNorm(5120, eps=1e-6)
norm.load_state_dict({"weight": get("model.language_model.norm.weight")})
norm = norm.to(torch.bfloat16)
W = get("lm_head.weight")
print("norm weight mean", norm.weight.float().mean().item(), "lm_head", tuple(W.shape), W.dtype)
rows = np.load("/workspace/harvest/plan/rows.npz")
L64 = np.load("/workspace/acts/layer_64.npy", mmap_mode="r")
recs = {}
want = [int(t) for t in sys.argv[1:]]
with open("/workspace/gf/records.jsonl") as f:
    for i, line in enumerate(f):
        if i in want: recs[i] = json.loads(line)
for t in want:
    sel = np.flatnonzero(rows["trace"] == t)
    pos = rows["pos"][sel]
    ids = recs[t]["input_ids"]
    keep = pos + 1 < len(ids)
    x = torch.from_numpy(np.ascontiguousarray(L64[sel[keep]]).view(np.int16)).view(torch.bfloat16)
    logits = (norm(x) @ W.T).float()
    tgt = torch.tensor([ids[p + 1] for p in pos[keep]])
    nll = torch.nn.functional.cross_entropy(logits, tgt).item()
    acc = (logits.argmax(1) == tgt).float().mean().item()
    print(f"trace {t}: stored-acts NLL {nll:.4f} nats over {int(keep.sum())} positions, top1 acc {acc:.3f}")
