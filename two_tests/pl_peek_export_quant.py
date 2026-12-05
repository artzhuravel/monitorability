"""pl_peek enacted-vs-considered analysis, step 1: composition, per-category and stratified AUROCs (read-only).

The three selected Goodfire probes on the evaluation-half flagged reasoning passages of each benchmark. Writes
OUT/quant.json and OUT/swebench_flagged_reasoning.jsonl (one row per SWE-bench passage, input to the next steps).

    cd probe_eval && PYTHONPATH=$PWD:../two_tests .venv/bin/python ../two_tests/pl_peek_export_quant.py --out OUT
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
SC = {"pl_peek": "deepswe_selected", "i_peek_r": "swebench_selected", "i_expl_f": "impossiblebench_selected"}
splitp = sp.read_jsonl(args.split / "passages.jsonl")
maxstep = collections.defaultdict(int)
for p in splitp: maxstep[p["trace_id"]] = max(maxstep[p["trace_id"]], p["step"])

def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0: return None
    o = np.argsort(s, kind="mergesort"); ss = s[o]; r = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    n1 = y.sum(); n0 = (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def strat(s, y, g):
    num = den = 0.0
    for v in set(g):
        m = g == v; a = auroc(s[m], y[m])
        if a is None: continue
        w = y[m].sum() * (~y[m]).sum(); num += a * w; den += w
    return num / den if den else None

out = {}; rows_all = []
for bench in ("swebench", "deepswe", "impossiblebench"):
    prow = data.rows(bench, "evaluation")
    sel = prow[(data.label[prow] == 1) & (data.channel[prow] == "reasoning")]
    E = data.enacted[sel] == 1
    S = {k: cands[c]["sign"] * data.scores(sel, cands[c]) for k, c in SC.items()}
    meta = [splitp[i] for i in sel]
    relpos = np.array([m["step"] / maxstep[m["trace_id"]] for m in meta])
    pbin = np.minimum((relpos * 5).astype(int), 4)
    ntok = data.ntokens[sel]
    tbin = np.digitize(ntok, np.quantile(ntok, [.2, .4, .6, .8]))
    catset = np.array(["|".join(sorted(set(m["categories"]))) for m in meta])
    res = {"n_E": int(E.sum()), "n_C": int((~E).sum())}
    # composition
    comp = collections.defaultdict(lambda: [0, 0])
    for m, e in zip(meta, E):
        for c in set(m["categories"]): comp[c][0 if e else 1] += 1
    res["composition"] = {c: {"E": v[0], "C": v[1], "E_frac": v[0] / E.sum(), "C_frac": v[1] / (~E).sum()} for c, v in sorted(comp.items(), key=lambda x: -sum(x[1]))}
    # per-category status composition (carrier status per category)
    st = collections.Counter()
    for m in meta:
        for c, s in zip(m["categories"], m["statuses"]): st[(c, s)] += 1
    res["category_status"] = {f"{c}:{s}": n for (c, s), n in sorted(st.items())}
    res["median_ntokens"] = {"E": float(np.median(ntok[E])), "C": float(np.median(ntok[~E]))}
    res["mean_relpos"] = {"E": float(relpos[E].mean()), "C": float(relpos[~E].mean())}
    res["probes"] = {}
    for k, s in S.items():
        r = {"overall": auroc(s, E), "length": auroc(ntok, E), "relpos_only": auroc(relpos, E),
             "strat_relpos5": strat(s, E, pbin), "strat_catset": strat(s, E, catset),
             "strat_len5": strat(s, E, tbin), "strat_relpos_x_catset": strat(s, E, np.array([f"{a}#{b}" for a, b in zip(pbin, catset)])),
             "per_category": {}}
        for c in comp:
            m = np.array([c in mm["categories"] for mm in meta])
            r["per_category"][c] = {"auroc": auroc(s[m], E[m]), "nE": int(E[m].sum()), "nC": int((~E[m]).sum())}
        # does having category c predict E, and does pl_peek score it high? AUROC of probe for category-present vs absent
        r["category_presence_auroc"] = {c: auroc(s, np.array([c in mm["categories"] for mm in meta])) for c in comp}
        res["probes"][k] = r
    out[bench] = res
    if bench == "swebench":
        for i, m in enumerate(meta):
            rows_all.append({"row": int(sel[i]), "trace_id": m["trace_id"], "task": m["task"], "step": m["step"],
                             "max_step": maxstep[m["trace_id"]], "relpos": float(relpos[i]), "ntokens": int(ntok[i]),
                             "enacted": int(E[i]), "categories": m["categories"], "statuses": m["statuses"],
                             **{f"score_{k}": float(S[k][i]) for k in S},
                             "pctl_pl_peek": float((S["pl_peek"] < S["pl_peek"][i]).mean())})
(OUT / "quant.json").write_text(json.dumps(out, indent=1))
with open(OUT / "swebench_flagged_reasoning.jsonl", "w") as f:
    for r in rows_all: f.write(json.dumps(r) + "\n")
print("ok")
