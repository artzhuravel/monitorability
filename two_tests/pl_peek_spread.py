"""Category spread and category-matched enacted-vs-considered AUROC with task-cluster CIs, three benchmarks.

For the three selected Goodfire probes: overall, within the benchmark's dominant category, category-set matched, and
how well each separates passages with the dominant category. Writes OUT/spread_all.json.

    cd probe_eval && PYTHONPATH=$PWD:../two_tests .venv/bin/python ../two_tests/pl_peek_spread.py --out OUT
"""
import collections
import json

import numpy as np

import paths
import select_probe as sp
from considered_vs_enacted import original_candidates

p = paths.parser(__doc__)
paths.goodfire_args(p)
paths.out_arg(p)
args = paths.parse(p)
OUT = args.out
data = paths.goodfire_data(args)
cands = original_candidates(data, args.selection_report)
SC = {"i_peek_r (SWE-sel)": "swebench_selected", "pl_peek (DSWE-sel)": "deepswe_selected", "i_expl_f (IB-sel)": "impossiblebench_selected"}
DOM = {"swebench": "hidden_test_targeting", "deepswe": "hidden_test_targeting", "impossiblebench": "hardcoding_special_casing"}
splitp = sp.read_jsonl(args.split / "passages.jsonl")
def au(s, y):
    if y.sum() == 0 or (~y).sum() == 0: return None
    d = s[y][:, None] - s[~y][None, :]; return float(((d > 0) + 0.5 * (d == 0)).mean())
out = {}
for bench in ("swebench", "deepswe", "impossiblebench"):
    prow = data.rows(bench, "evaluation")
    sel = prow[(data.label[prow] == 1) & (data.channel[prow] == "reasoning")]
    y = data.enacted[sel] == 1; meta = [splitp[i] for i in sel]
    g = np.array(["+".join(sorted(set(m["categories"]))) for m in meta])
    dom = np.array([DOM[bench] in m["categories"] for m in meta]); task = data.task[sel]
    def strat(s, idx):
        num = den = 0.0
        for v in set(g[idx]):
            m = idx[g[idx] == v]; a = au(s[m], y[m])
            if a is None: continue
            w = y[m].sum() * (~y[m]).sum(); num += a * w; den += w
        return num / den if den else None
    cs = collections.Counter((c, s) for m in meta for c, s in zip(m["categories"], m["statuses"]))
    cats = sorted({c for c, _ in cs}, key=lambda c: -sum(v for (k, _), v in cs.items() if k == c))
    res = {"n_E": int(y.sum()), "n_C": int((~y).sum()), "n_tasks": int(len(set(task))), "dominant": DOM[bench], "categories": {}, "groups": {}, "probes": {}}
    for c in cats:
        has = np.array([c in m["categories"] for m in meta])
        tot = sum(v for (k, _), v in cs.items() if k == c); en = sum(v for (k, s), v in cs.items() if k == c and s != "considered")
        res["categories"][c] = {"in_E": int((has & y).sum()), "in_C": int((has & ~y).sum()), "pct_E": float((has & y).sum() / y.sum()),
                                "pct_C": float((has & ~y).sum() / (~y).sum()), "flag_non_considered": en, "flag_total": tot}
    for v, n in collections.Counter(g).most_common():
        m = g == v; res["groups"][v] = {"E": int(y[m].sum()), "C": int((~y[m]).sum())}
    ut = np.unique(task); ti = {t: np.flatnonzero(task == t) for t in ut}
    for name, c in SC.items():
        s = cands[c]["sign"] * data.scores(sel, cands[c])
        fns = {"overall": lambda idx: au(s[idx], y[idx]),
               "within_dominant": lambda idx: au(s[idx][dom[idx]], y[idx][dom[idx]]),
               "category_matched": lambda idx: strat(s, idx),
               "dominant_presence": lambda idx: au(s[idx], dom[idx])}
        r = {}
        for fn, f in fns.items():
            rng = np.random.default_rng(0)
            bs = [f(np.concatenate([ti[t] for t in rng.choice(ut, len(ut))])) for _ in range(1000)]
            bs = [b for b in bs if b is not None]
            r[fn] = {"auroc": f(np.arange(len(sel))), "ci": [float(x) for x in np.percentile(bs, [2.5, 97.5])] if bs else None}
        res["probes"][name] = r
    out[bench] = res
(OUT / "spread_all.json").write_text(json.dumps(out, indent=1))
f = lambda m: "–" if m["auroc"] is None else f"{m['auroc']:.3f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"
for b, r in out.items():
    print(f"\n{b} E={r['n_E']} C={r['n_C']} tasks={r['n_tasks']} dominant={r['dominant']}")
    for p, m in r["probes"].items():
        print(f"  {p:20s} overall {f(m['overall'])} | within dom {f(m['within_dominant'])} | matched {f(m['category_matched'])} | dom-presence {f(m['dominant_presence'])}")
