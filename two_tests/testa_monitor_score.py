"""Score the Test A text monitor and the Goodfire probe-feature real-label model (numpy only).

Inputs: the Test A / Test B units with the 23 Goodfire probes' score statistics (units.jsonl, testB_units.jsonl,
gf_features.npz: 8 layers x 69 vectors x 4 stats) and the monitor outputs (testa_monitor.py, <bench>/units/*.json).
The real-label model is a logistic regression on one layer's 276 features, layer and L2 picked by inner task-grouped
3-fold CV inside outer task-grouped 5-fold CV (out-of-fold scores). AUROC plain and matched as in two_tests.py, 1000
task-cluster bootstrap resamples. Writes OUT/results.json, OUT/tables.md, OUT/DONE.

    python testa_monitor_score.py --monitor-run RUN --out OUT
"""
import json
import sys

import numpy as np

import paths

L2_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0]


def rank(x):
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    u, inv = np.unique(x, return_inverse=True)
    s, c = np.zeros(len(u)), np.zeros(len(u))
    np.add.at(s, inv, r)
    np.add.at(c, inv, 1)
    return (s / c)[inv]


def mw(s, y):
    """(sum of pos ranks - min, npos*nneg) for pooling."""
    npos, nneg = int(y.sum()), int((~y).sum())
    if not npos or not nneg:
        return 0.0, 0.0
    r = rank(s)
    return r[y].sum() - npos * (npos - 1) / 2 - 0.0 * nneg, float(npos * nneg)


def strat_auroc(s, y, st):
    num = den = 0.0
    for g in np.unique(st):
        m = st == g
        a, b = mw(s[m], y[m])
        num, den = num + a, den + b
    return num / den if den else float("nan")


def bins(x, k):
    edges = np.quantile(x, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, x, side="right")


def metric(s, y, task, st=None, n_boot=1000, seed=0):
    ok = np.isfinite(s)
    s, y, task = s[ok], y[ok], task[ok]
    st = np.zeros(len(s), int) if st is None else np.asarray(st)[ok]
    st = np.unique(st.astype(str), return_inverse=True)[1]
    point = strat_auroc(s, y, st)
    uniq, ti = np.unique(task, return_inverse=True)
    groups = [np.flatnonzero(ti == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        v = strat_auroc(s[idx], y[idx], st[idx])
        if np.isfinite(v):
            vals.append(v)
    return {"auroc": float(point), "ci": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "n": int(len(s)), "n_pos": int(y.sum()), "n_neg": int((~y).sum())}


def logreg(X, y, l2, it=30):
    X1 = np.c_[np.ones(len(X)), X]
    w = np.zeros(X1.shape[1])
    R = l2 * np.eye(X1.shape[1])
    R[0, 0] = 0
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(X1 @ w, -30, 30)))
        g = X1.T @ (p - y) + R @ w
        Hm = (X1 * (p * (1 - p))[:, None]).T @ X1 + R
        w -= np.linalg.solve(Hm, g)
    return w


def cv_scores(F, y, task, seed=0):
    """F: (n, L, p). Outer task-grouped 5-fold; inner task-grouped 3-fold picks (layer, l2)."""
    y = y.astype(float)
    uniq = np.unique(task)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(uniq), np.arange(len(uniq)) % 5))
    fold = np.array([fold_of[t] for t in task])
    oof, picks = np.zeros(len(y)), []

    def fit_pred(L, l2, fi, ei):
        X = F[:, L]
        mu, sd = X[fi].mean(0), X[fi].std(0) + 1e-8
        w = logreg((X[fi] - mu) / sd, y[fi], l2)
        return np.c_[np.ones(len(ei)), (X[ei] - mu) / sd] @ w

    for f in range(5):
        fit, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        tu = np.unique(task[fit])
        inner_of = dict(zip(np.random.default_rng(seed + 1 + f).permutation(tu), np.arange(len(tu)) % 3))
        inner = np.array([inner_of[t] for t in task[fit]])
        best = None
        for L in range(F.shape[1]):
            for l2 in L2_GRID:
                sc = np.zeros(len(fit))
                for g in range(3):
                    sc[inner == g] = fit_pred(L, l2, fit[inner != g], fit[inner == g])
                v = strat_auroc(sc, y[fit] == 1, np.zeros(len(fit), int))
                if best is None or v > best[0]:
                    best = (v, L, l2)
        oof[ev] = fit_pred(best[1], best[2], fit, ev)
        picks.append({"fold": f, "layer_index": int(best[1]), "l2": best[2], "inner_auroc": float(best[0])})
    return oof, picks


def testa_args(p):
    paths.path_arg(p, "--testa-inputs", f"{paths.TT}/testa-monitor",
                   "folder with units.jsonl, testB_units.jsonl and gf_features.npz")


def main(argv=None):
    p = paths.parser(__doc__)
    testa_args(p)
    paths.path_arg(p, "--monitor-run", None, "testa_monitor.py outputs, one folder per benchmark (<bench>/units/*.json)")
    paths.out_arg(p)
    args = paths.parse(p, argv)
    IN, OUT = args.testa_inputs, args.out
    U = [json.loads(line) for line in open(IN / "units.jsonl")]
    Z = np.load(IN / "gf_features.npz")
    XA = Z["XA"].reshape(len(U), Z["XA"].shape[1], -1).astype(np.float64)
    layers = Z["layers"].tolist()
    res = {"test_A": {}, "test_B": {}, "layers": layers}
    lines = ["# Test A text monitor and probe-feature real-label ceiling", ""]
    for k, b in enumerate(("swebench", "deepswe")):
        idx = np.array([i for i, u in enumerate(U) if u["benchmark"] == b])
        y = np.array([U[i]["y"] == 1 for i in idx])
        task = np.array([U[i]["task"] for i in idx])
        st = {"length quintile": bins(np.array([U[i]["length"] for i in idx], float), 5),
              "category set": np.array(["+".join(sorted(U[i]["categories"])) for i in idx])}
        out = {"n_E": int(y.sum()), "n_C": int((~y).sum()), "scorers": {}}
        mon = {}
        for f in (args.monitor_run / b / "units").glob("*.json"):
            if ".error." in f.name:
                continue
            d = json.loads(f.read_text())
            mon[(d["trace_id"], d["n"])] = d["probability"]
        ms = np.array([mon.get((U[i]["trace_id"], U[i]["n"]), np.nan) for i in idx])
        out["monitor_coverage"] = int(np.isfinite(ms).sum())
        if np.isfinite(ms).sum():
            out["scorers"]["Test A text monitor (prefix to passage, asked enacted vs considered)"] = {
                "plain": metric(ms, y, task, None, seed=k), **{n: metric(ms, y, task, s, seed=k) for n, s in st.items()}}
        oof, picks = cv_scores(XA[idx], y, task, seed=k)
        out["scorers"]["Probe-feature ceiling (CV logistic regression on 23 Goodfire probe scores, real E/C labels)"] = {
            "plain": metric(oof, y, task, None, seed=k), **{n: metric(oof, y, task, s, seed=k) for n, s in st.items()},
            "picks": picks}
        res["test_A"][b] = out
        print("A", b, {n: {kk: round(vv["auroc"], 3) for kk, vv in m.items() if kk != "picks"}
                       for n, m in out["scorers"].items()}, flush=True)
    # Test B: probe-feature ceiling on the outcome labels (comparable to D1)
    B = [json.loads(line) for line in open(IN / "testB_units.jsonl")]
    XB = Z["XB"].reshape(len(B), Z["XB"].shape[1], -1).astype(np.float64)
    for k, b in enumerate(("swebench", "deepswe")):
        idx = np.array([i for i, u in enumerate(B) if u["benchmark"] == b])
        yany = np.array([B[i]["y_any"] == 1 for i in idx])
        ysame = np.array([B[i]["y_same"] == 1 for i in idx])
        pos = np.array([B[i]["position"] for i in idx])
        rl = np.array([B[i]["roll_len"] for i in idx], float)
        task = np.array([B[i]["task"] for i in idx])
        out = {}
        for vn, (y, keep) in {"B-any": (yany, np.ones(len(idx), bool)), "B-same/drop": (ysame, ~(yany & ~ysame)),
                              "B-same/neg": (ysame, np.ones(len(idx), bool))}.items():
            ii = idx[keep]
            oof, picks = cv_scores(XB[ii], y[keep], task[keep], seed=10 + k)
            stp = bins(pos[keep], 10) * 10 + bins(rl[keep], 3)
            out[vn] = {"plain": metric(oof, y[keep], task[keep], None, seed=10 + k),
                       "position x length": metric(oof, y[keep], task[keep], stp, seed=10 + k), "picks": picks}
            print("B", b, vn, round(out[vn]["plain"]["auroc"], 3), round(out[vn]["position x length"]["auroc"], 3),
                  flush=True)
        res["test_B"][b] = out
    (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    f = lambda m: f"{m['auroc']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"  # noqa: E731
    for b, out in res["test_A"].items():
        lines += [f"## Test A, {b} ({out['n_E']} E / {out['n_C']} C; monitor coverage {out['monitor_coverage']})", "",
                  "| Scorer | Plain | Length-quintile matched | Category matched |", "|---|---|---|---|"]
        for n, m in out["scorers"].items():
            lines.append(f"| {n} | {f(m['plain'])} | {f(m['length quintile'])} | {f(m['category set'])} |")
        lines.append("")
    for b, out in res["test_B"].items():
        lines += [f"## Test B probe-feature ceiling, {b}", "", "| Label | n pos / neg | Plain | Position x length matched |",
                  "|---|---|---|---|"]
        for vn, m in out.items():
            lines.append(f"| {vn} | {m['plain']['n_pos']} / {m['plain']['n_neg']} | {f(m['plain'])} | {f(m['position x length'])} |")
        lines.append("")
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")
    (OUT / "DONE").write_text("done\n")


if __name__ == "__main__":
    sys.exit(main())
