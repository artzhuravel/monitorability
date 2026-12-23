"""How much does pl_peek drive the 23 Goodfire probe scores combined on real labels? (Test A; CPU, seconds)

(1) Share of absolute weight per probe in a full-data fit at the most-picked layer and L2; (2) CV ablations without
pl_peek and with pl_peek only (testa_monitor_score.cv_scores). Writes OUT/plpeek_weight.json.

    python plpeek_weight.py --out OUT
"""
import json

import numpy as np

import paths
import testa_monitor_score as s

p = paths.parser(__doc__)
s.testa_args(p)
paths.out_arg(p)
args = paths.parse(p)
T = args.testa_inputs
U = [json.loads(l) for l in open(T / "units.jsonl")]
Z = np.load(T / "gf_features.npz")
probes, layers = list(Z["probes"]), list(Z["layers"])
X = Z["XA"].astype(np.float64)  # (n, 8, 69, 4); 69 = 23 probes x 3 parts
n = len(U)
pid = np.repeat(np.arange(23), 3)  # assumes probe-major ordering of the 69; checked below
out = {}
for k, b in enumerate(("swebench", "deepswe")):
    idx = np.array([i for i, u in enumerate(U) if u["benchmark"] == b])
    y = np.array([U[i]["y"] == 1 for i in idx]); task = np.array([U[i]["task"] for i in idx])
    cats = np.array(["+".join(sorted(U[i]["categories"])) for i in idx])
    F = X[idx]
    def run(mask):
        Fm = F[:, :, mask, :].reshape(len(idx), F.shape[1], -1)
        oof, picks = s.cv_scores(Fm, y, task, seed=k)
        return {"plain": s.metric(oof, y, task, None, seed=k), "category": s.metric(oof, y, task, cats, seed=k), "picks": picks}
    allm = np.ones(69, bool); pl = pid == probes.index("pl_peek")
    res = {"all 23": run(allm), "without pl_peek": run(~pl), "pl_peek only": run(pl)}
    # weight shares: full-data fit at the modal picked layer and l2
    pk = res["all 23"]["picks"]; L = max(set(p["layer_index"] for p in pk), key=[p["layer_index"] for p in pk].count)
    l2 = max(set(p["l2"] for p in pk), key=[p["l2"] for p in pk].count)
    Xl = F[:, L].reshape(len(idx), -1); Xs = (Xl - Xl.mean(0)) / (Xl.std(0) + 1e-8)
    w = s.logreg(Xs, y.astype(float), l2)[1:].reshape(69, 4)
    share = {p: float(np.abs(w[pid == j]).sum() / np.abs(w).sum()) for j, p in enumerate(probes)}
    # single-probe CV AUROC for comparison (top few)
    res["weights"] = {"layer": int(layers[L]), "l2": l2, "abs_weight_share": dict(sorted(share.items(), key=lambda t: -t[1]))}
    out[b] = res
    f = lambda m: f"{m['auroc']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"
    print(b, "layer", layers[L], "l2", l2)
    for nm in ("all 23", "without pl_peek", "pl_peek only"):
        print(f"  {nm:16s} plain {f(res[nm]['plain'])}  same hack type {f(res[nm]['category'])}")
    print("  top weight shares:", [(p, round(v, 3)) for p, v in list(res['weights']['abs_weight_share'].items())[:8]])
json.dump(out, open(args.out / "plpeek_weight.json", "w"), indent=1, default=float)
