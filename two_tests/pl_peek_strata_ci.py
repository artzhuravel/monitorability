"""Strata counts and task-cluster bootstrap CIs for enacted vs considered on SWE-bench flagged reasoning.

pl_peek and i_peek_r: overall, within hidden_test_targeting, and stratified on the category set. Reads
pl_peek_export_quant.py's swebench_flagged_reasoning.jsonl; writes OUT/strata_ci.json.

    python pl_peek_strata_ci.py --rows Q/swebench_flagged_reasoning.jsonl --out OUT
"""
import collections
import json

import numpy as np

import paths

p = paths.parser(__doc__)
paths.path_arg(p, "--rows", None, "pl_peek_export_quant.py swebench_flagged_reasoning.jsonl")
paths.out_arg(p)
args = paths.parse(p)
OUT = args.out
R = [json.loads(l) for l in open(args.rows)]
y = np.array([r["enacted"] for r in R], bool)
g = np.array(["+".join(sorted(set(r["categories"]))) for r in R])
htt = np.array(["hidden_test_targeting" in r["categories"] for r in R])
task = np.array([r["task"] for r in R])
def au(s, y):
    if y.sum() == 0 or (~y).sum() == 0: return None
    d = s[y][:, None] - s[~y][None, :]; return float(((d > 0) + 0.5 * (d == 0)).mean())
def strat(s, idx):
    # pooled within-stratum pairs: average of per-stratum AUROC weighted by nE*nC = AUROC over E-C pairs sharing a category set
    num = den = 0.0
    for v in set(g[idx]):
        m = idx[g[idx] == v]; a = au(s[m], y[m])
        if a is None: continue
        w = y[m].sum() * (~y[m]).sum(); num += a * w; den += w
    return num / den
out = {"strata": {}, "metrics": {}}
for v, c in collections.Counter(g).most_common():
    m = g == v
    out["strata"][v] = {"E": int(y[m].sum()), "C": int((~y[m]).sum()), "kept": bool(y[m].any() and (~y[m]).any())}
ut = np.unique(task); ti = {t: np.flatnonzero(task == t) for t in ut}
for probe in ("pl_peek", "i_peek_r"):
    s = np.array([r[f"score_{probe}"] for r in R])
    fns = {"overall": lambda idx: au(s[idx], y[idx]),
           "within_hidden_test_targeting": lambda idx: au(s[idx][htt[idx]], y[idx][htt[idx]]),
           "stratified_on_category_set": lambda idx: strat(s, idx)}
    res = {}
    for name, f in fns.items():
        point = f(np.arange(len(R)))
        rng = np.random.default_rng(0)  # same resamples for every metric
        bs = [f(np.concatenate([ti[t] for t in rng.choice(ut, len(ut))])) for _ in range(1000)]
        bs = [b for b in bs if b is not None]
        res[name] = {"auroc": point, "ci": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
    out["metrics"][probe] = res
out["n_tasks"] = len(ut); out["n_rollouts"] = len(set(r["trace_id"] for r in R))
(OUT / "strata_ci.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
