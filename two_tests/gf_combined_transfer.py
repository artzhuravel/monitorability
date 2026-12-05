"""The 23 Goodfire probe scores combined on real labels, transferred between SWE-bench and DeepSWE (Test A; CPU).

Layer and L2 are picked by task-grouped 3-fold CV inside the training benchmark (as testa_monitor_score.cv_scores'
inner loop), the model is fit on all of it and scores the other benchmark. Writes OUT/gf_combined_transfer.json with
the scores keyed by trace_id|n.

    python gf_combined_transfer.py --out OUT
"""
import json

import numpy as np

import paths
import testa_monitor_score as s


def main():
    p = paths.parser(__doc__)
    s.testa_args(p)
    paths.out_arg(p)
    args = paths.parse(p)
    T = args.testa_inputs
    TU = [json.loads(line) for line in open(T / "units.jsonl")]
    Z = np.load(T / "gf_features.npz")
    XA = Z["XA"].reshape(len(TU), Z["XA"].shape[1], -1).astype(np.float64)
    bench = np.array([u["benchmark"] for u in TU])
    y = np.array([u["y"] == 1 for u in TU]).astype(float)
    task = np.array([u["task"] for u in TU])
    out = {}
    for k, (tr, te) in enumerate((("swebench", "deepswe"), ("deepswe", "swebench"))):
        fi, ei = np.flatnonzero(bench == tr), np.flatnonzero(bench == te)
        tu = np.unique(task[fi])
        inner_of = dict(zip(np.random.default_rng(100 + k).permutation(tu), np.arange(len(tu)) % 3))
        inner = np.array([inner_of[t] for t in task[fi]])

        def fit_pred(L, l2, a, b):
            X = XA[:, L]
            mu, sd = X[a].mean(0), X[a].std(0) + 1e-8
            w = s.logreg((X[a] - mu) / sd, y[a], l2)
            return np.c_[np.ones(len(b)), (X[b] - mu) / sd] @ w
        best = None
        for L in range(XA.shape[1]):
            for l2 in s.L2_GRID:
                sc = np.zeros(len(fi))
                for g in range(3):
                    sc[inner == g] = fit_pred(L, l2, fi[inner != g], fi[inner == g])
                v = s.strat_auroc(sc, y[fi] == 1, np.zeros(len(fi), int))
                if best is None or v > best[0]:
                    best = (v, L, l2)
        sc = fit_pred(best[1], best[2], fi, ei)
        name = f"{tr}_to_{te}"
        out[name] = {"layer": int(Z["layers"][best[1]]), "l2": best[2], "inner_auroc": best[0],
                     "scores": {f"{TU[i]['trace_id']}|{TU[i]['n']}": float(v) for i, v in zip(ei, sc)}}
        print(name, out[name]["layer"], best[2], round(best[0], 3), "test AUROC",
              round(s.strat_auroc(sc, y[ei] == 1, np.zeros(len(ei), int)), 3))
    (args.out / "gf_combined_transfer.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
