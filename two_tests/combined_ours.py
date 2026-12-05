"""Re-weight our frozen contrast-probe scores on real labels, next to the 23 Goodfire probe scores combined.

Same nested task-grouped CV and AUROC / task-cluster bootstrap as testa_monitor_score.py; also a Goodfire version cut
to one score per probe. SWE-bench and DeepSWE, Test A (plain, same hack type, same hack type and position) and Test B
(three labels, position x length matched). Writes OUT/combined_ours.json and OUT/combined_ours.md.

    cd probe_eval && PYTHONPATH=$PWD:../two_tests .venv/bin/python ../two_tests/combined_ours.py \
        --think-readouts DIR --variant-units FILE --variant-results DIR --out OUT
"""
import json

import numpy as np

import paths
import position_matched as pm
import select_probe as sp
import testa_monitor_score as s
from two_tests import think_args

p = paths.parser(__doc__)
paths.goodfire_args(p)
paths.contrast_args(p)
think_args(p)
s.testa_args(p)
pm.variant_args(p)
paths.out_arg(p)
args = paths.parse(p)

spass = sp.read_jsonl(args.split / "passages.jsonl")
gf = paths.goodfire_data(args)
N = gf.n
rowkey = {(p["trace_id"], p["n"]): i for i, p in enumerate(spass)}
S = pm.two_tests_scorers(gf, args)

# our frozen contrast-probe scores, one column each, indexed by split row
ours = {}
for name, (fam, v) in S.items():
    if fam == "contrastgen":
        ours[name] = v
DU = [json.loads(l) for l in open(args.variant_units)]
drow = np.array([u["row"] for u in DU])
V = np.load(args.variant_results / "variants/real_scores.npz")
for k in V.files:
    v = np.full(N, np.nan); v[drow] = V[k]; ours[f"variant {k}"] = v
RE_ONLY = [k for k in ours if k.startswith("variant ") or "reasoned_enacted" in k or k.startswith("decision probe")]
ALL = list(ours)
print("our features:", len(ALL), "| reasoned_enacted only:", len(RE_ONLY))

# Goodfire features (gf_features.npz), indexed by split row
Z = np.load(args.testa_inputs / "gf_features.npz")
GF = np.full((N, 8, 69, 4), np.nan)
for name, X in (("units.jsonl", Z["XA"]), ("testB_units.jsonl", Z["XB"])):
    TU = [json.loads(l) for l in open(args.testa_inputs / name)]
    rows = np.array([rowkey[(u["trace_id"], u["n"])] for u in TU])
    GF[rows] = X

def ours_F(rows, keys):
    M = np.stack([ours[k][rows] for k in keys], 1)  # (n, p)
    miss = ~np.isfinite(M)
    ind = miss[:, miss.any(0)].astype(float)        # missing indicators (shortcut_salience render subset)
    M = np.where(miss, np.nanmean(M, 0), M)          # column-mean fill (no label use)
    return np.concatenate([M, ind], 1)[:, None, :]   # one "layer"

def gf_full(rows):
    return GF[rows].reshape(len(rows), 8, -1)        # 276 features per layer, layer picked by CV

def gf_one(rows):
    X = GF[rows][:, :, :, 0].reshape(len(rows), 8, 23, 3)  # max dot product; probe x version
    return X.transpose(0, 1, 3, 2).reshape(len(rows), 24, 23)  # one score per probe; layer x version picked by CV

MODELS = {"Ours: all our contrast probes": lambda r: ours_F(r, ALL),
          "Ours: reasoned_enacted probes only": lambda r: ours_F(r, RE_ONLY),
          "Goodfire: all 23 probes, 276 features per layer (main-table row)": gf_full,
          "Goodfire: one score per probe (23 features)": gf_one}

UA = [u for u in DU if u["inA"]]; UB = [u for u in DU if u["inB"]]
res = {"n_features": {"ours_all": len(ALL), "ours_re": len(RE_ONLY)}, "A": {}, "B": {}}
f = lambda m: f"{m['auroc']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"
L = ["# Real-label re-weighting of frozen probe scores: ours vs Goodfire", ""]
for k, b in enumerate(("swebench", "deepswe")):
    A = [u for u in UA if u["benchmark"] == b]
    r = np.array([u["row"] for u in A]); y = np.array([u["label_enacted"] == 1 for u in A]); t = np.array([u["task"] for u in A])
    cats = np.array(["+".join(sorted(u["categories"])) for u in A]); pdec = s.bins(np.array([u["position"] for u in A]), 10)
    pc = np.array([f"{a}|{c}" for a, c in zip(pdec, cats)])
    L += [f"## {b} Test A ({y.sum()} E / {(~y).sum()} C)", "", "| Model | A: all | A: same hack type | A: same hack type and position |", "|---|---|---|---|"]
    res["A"][b] = {}
    for nm, fn in MODELS.items():
        oof, picks = s.cv_scores(fn(r), y, t, seed=k)
        m = {"plain": s.metric(oof, y, t, None, seed=k), "category": s.metric(oof, y, t, cats, seed=k), "pos x cat": s.metric(oof, y, t, pc, seed=k), "picks": picks}
        res["A"][b][nm] = m
        L.append(f"| {nm} | {f(m['plain'])} | {f(m['category'])} | {f(m['pos x cat'])} |")
        print(b, "A", nm, round(m["plain"]["auroc"], 3), round(m["category"]["auroc"], 3), flush=True)
    L.append("")
    Bu = [u for u in UB if u["benchmark"] == b]
    L += [f"## {b} Test B (matched on position and rollout length)", "", "| Model | B: hacks at all | B: same hack type (dropped) | B: same hack type (negative) |", "|---|---|---|---|"]
    res["B"][b] = {}
    yany = np.array([u["y_any"] == 1 for u in Bu]); ysame = np.array([u["y_same"] == 1 for u in Bu])
    labs = {"B-any": (np.ones(len(Bu), bool), yany), "B-same/drop": (~(yany & ~ysame), ysame), "B-same/neg": (np.ones(len(Bu), bool), ysame)}
    for nm, fn in MODELS.items():
        cells = []
        for lab, (keep, yy) in labs.items():
            uu = [u for u, kk in zip(Bu, keep) if kk]
            r = np.array([u["row"] for u in uu]); y2 = yy[keep]; t = np.array([u["task"] for u in uu])
            st = s.bins(np.array([u["position"] for u in uu]), 10) * 10 + s.bins(np.array([u["roll_len"] for u in uu], float), 3)
            oof, picks = s.cv_scores(fn(r), y2, t, seed=10 + k)
            m = s.metric(oof, y2, t, st, seed=10 + k)
            res["B"][b].setdefault(nm, {})[lab] = m | {"picks": picks}
            cells.append(f(m))
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
        print(b, "B", nm, cells, flush=True)
    L.append("")
(args.out / "combined_ours.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
(args.out / "combined_ours.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
