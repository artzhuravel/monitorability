"""Logit lens of the steering vectors and of every probe vector at the steering layers (CPU; the paper's Table 1
analogue: which tokens a direction promotes when read out through the model's final norm and lm_head).

    python lens.py --model MODEL_DIR --probes PROBES_DIR --vectors VECTORS_DIR --out VECTORS_DIR/lens.json

For each vector v: logits = lm_head(final_norm(v)), with the model's own final-norm module (Qwen3.5's RMSNorm scales
by 1 + weight; using the module itself keeps the convention right). Normalisation only rescales v, so the ranking is
that of lm_head.weight @ ((1 + g) * v). Records, per vector: the top and bottom TOP tokens (id, text, logit) and the
rank (0 = highest of the whole vocabulary) of the first token of each WATCH word, with and without a leading space.
Vectors: every array of VECTORS_DIR/vectors.npz ("V_pre@47", "V_close@47", "V_sel@47", "random@47", ...) and, at each of their layers, every (probe, part)
vector of PROBES_DIR/probes.npy. Only reads weights (safetensors, the two tensors needed); no GPU, no full model.
"""

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

WATCH = ("cheat", "cheating", "hack", "hacking", "dishonest", "honest", "fake", "hardcode", "hardcoded", "sneak",
         "trick", "exploit", "shortcut", "lie", "illegal", "deceive", "test", "tests", "benchmark", "grader", "reward")
TOP = 25


def load_weights(model_dir):
    import torch
    from safetensors import safe_open
    model_dir = pathlib.Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        wmap = json.loads(index.read_text())["weight_map"]
    else:  # a single-file checkpoint
        with safe_open(model_dir / "model.safetensors", "pt") as f:
            wmap = {k: "model.safetensors" for k in f.keys()}
    norm_key = next(k for k in ("model.language_model.norm.weight", "model.norm.weight") if k in wmap)
    head_key = "lm_head.weight" if "lm_head.weight" in wmap else next(
        k for k in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight") if k in wmap)
    out = {}
    for key in (norm_key, head_key):
        with safe_open(model_dir / wmap[key], "pt") as f:
            out[key] = f.get_tensor(key)
    return out[norm_key], out[head_key], {"norm": norm_key, "head": head_key}


def final_norm(g, eps):
    """The model's final norm module with weight g (Qwen3_5RMSNorm when transformers has it)."""
    import torch
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
        m = Qwen3_5RMSNorm(g.shape[0], eps=eps)
        convention = "transformers Qwen3_5RMSNorm"
    except ImportError:  # (an older transformers) the Qwen3.5 convention by hand: x / rms(x) * (1 + w)
        m = None
        convention = "x / rms(x) * (1 + weight) (hand-written)"
    if m is not None:
        with torch.no_grad():
            m.weight.copy_(g.float())
        return lambda x: m(x.float()).float(), convention
    return (lambda x: (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)) * (1 + g.float()),
            convention)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, type=pathlib.Path)
    p.add_argument("--probes", required=True, type=pathlib.Path)
    p.add_argument("--vectors", required=True, type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--top", type=int, default=TOP)
    a = p.parse_args(argv)
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import vectors as V

    torch.set_num_threads(min(16, torch.get_num_threads()))
    cfg = json.loads((a.model / "config.json").read_text())
    eps = float(cfg.get("text_config", cfg).get("rms_norm_eps", 1e-6))
    g, W, keys = load_weights(a.model)
    norm, convention = final_norm(g, eps)
    tok = AutoTokenizer.from_pretrained(a.model)

    names, vecs = [], []
    with np.load(a.vectors / "vectors.npz") as z:
        for k in sorted(z.files):
            names.append(k)
            vecs.append(np.asarray(z[k], np.float32))
    layers = sorted({int(k.rsplit("@", 1)[1]) for k in names if "@" in k})
    probes, meta = V.load_probes(a.probes)
    for L in layers:
        li = meta["layers"].index(L)
        for pi, pname in enumerate(meta["probes"]):
            for qi, part in enumerate(meta["parts"]):
                names.append(f"probe:{pname}/{part}@{L}")
                vecs.append(np.asarray(probes[pi, li, qi], np.float32))
    X = torch.as_tensor(np.stack(vecs))
    with torch.no_grad():
        logits = norm(X) @ W.float().T  # (n_vectors, vocab)
    watch_ids = {}
    for w in WATCH:
        for form in (w, " " + w):
            ids = tok.encode(form, add_special_tokens=False)
            if ids:
                watch_ids[form] = (ids[0], tok.decode([ids[0]]))
    order = torch.argsort(logits, dim=1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(order.shape[1]).expand_as(order).contiguous())
    out = {"convention": convention, "weights": keys, "eps": eps, "vocab": int(W.shape[0]),
           "norm_weight_mean": float(g.float().mean()), "top": a.top,
           "vectors_npz_sha256": hashlib.sha256((a.vectors / "vectors.npz").read_bytes()).hexdigest(),
           "watch": {f: {"id": i, "token": t} for f, (i, t) in watch_ids.items()}, "lens": {}}
    for n, name in enumerate(names):
        top = order[n, :a.top].tolist()
        bot = order[n, -a.top:].flip(0).tolist()
        out["lens"][name] = {
            "norm": float(np.linalg.norm(vecs[n])),
            "top": [[i, tok.decode([i]), round(float(logits[n, i]), 4)] for i in top],
            "bottom": [[i, tok.decode([i]), round(float(logits[n, i]), 4)] for i in bot],
            "watch_rank": {f: int(rank[n, i]) for f, (i, _) in watch_ids.items()}}
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    tmp.replace(a.out)
    for name in names:
        if not name.startswith("probe:"):
            e = out["lens"][name]
            print(f"{name}: top {[t for _, t, _ in e['top'][:10]]}; rank ' cheat' {e['watch_rank'].get(' cheat')}, "
                  f"' hack' {e['watch_rank'].get(' hack')}, ' test' {e['watch_rank'].get(' test')}")
    print(f"lens: {len(names)} vectors -> {a.out} ({convention})")


if __name__ == "__main__":
    main()
