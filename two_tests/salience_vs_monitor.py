"""Agreement and complementarity of the text monitor and the shortcut_salience probe on the 753 Test B units.

Reads the outcome-monitor unit results and the cascade dump (units.npz) and aligns them as
probe_eval/outcome_monitor_eval.py does; matched AUROC (considered_vs_enacted.stratified_metric) and task bootstrap
(select_probe.ClusterBootstrap, 1000 resamples, seed 0) as there. Writes OUT/results.json.

    cd probe_eval && PYTHONPATH=$PWD:../two_tests .venv/bin/python ../two_tests/salience_vs_monitor.py --out OUT
"""
import json

import numpy as np

import considered_vs_enacted as cve
import paths
import select_probe as sp

SET = "swebench | oracle gate (judge's considered flags), all rollouts"
SAL = "salience probe, tail vector, L34 @ </think>"


def bins(x, k):
    edges = np.quantile(x, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, x, side="right")


def rank(x):  # average ranks, ties share the mean rank
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    u, inv = np.unique(x, return_inverse=True)
    s, c = np.zeros(len(u)), np.zeros(len(u))
    np.add.at(s, inv, r)
    np.add.at(c, inv, 1)
    return (s / c)[inv]


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def spearman(a, b):
    return pearson(rank(a), rank(b))


def within_cells(a, b, cells, spear):
    """Correlation of within-cell deviations (ranks within the cell for Spearman), pooled over cells with >= 3 units."""
    xa, xb, n = [], [], 0
    for c in np.unique(cells):
        m = cells == c
        if m.sum() < 3:
            continue
        ua, ub = (rank(a[m]), rank(b[m])) if spear else (a[m], b[m])
        xa.append(ua - ua.mean())
        xb.append(ub - ub.mean())
        n += int(m.sum())
    xa, xb = np.concatenate(xa), np.concatenate(xb)
    return {"r": float((xa * xb).sum() / np.sqrt((xa ** 2).sum() * (xb ** 2).sum())), "n_units": n}


def boot_corr(a, b, task, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    names, ti = np.unique(task, return_inverse=True)
    groups = [np.flatnonzero(ti == k) for k in range(len(names))]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        vals.append(spearman(a[idx], b[idx]))
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def boot_values(boot, scores, pos, neg, strata):
    """Per-resample AUROCs (pooled within-stratum pairs), same weights as stratified_metric, for paired differences."""
    keep = pos | neg
    sc, yy, st = scores[keep], pos[keep], np.asarray(strata)[keep]
    W = boot.weights(keep)
    num, den = np.zeros(len(W)), np.zeros(len(W))
    for u in np.unique(st):
        m = st == u
        if not (yy[m].any() and (~yy[m]).any()):
            continue
        a, b = sp.weighted_mw(sc[m], yy[m], W[:, m])
        num, den = num + a, den + b
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def logreg(X, y, l2=1e-4, it=50):
    X1 = np.c_[np.ones(len(X)), X]
    w = np.zeros(X1.shape[1])
    reg = l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X1 @ w))
        g = X1.T @ (p - y) + reg @ w
        H = (X1 * (p * (1 - p))[:, None]).T @ X1 + reg
        w -= np.linalg.solve(H, g)
    return w


def main():
    p = paths.parser(__doc__)
    paths.path_arg(p, "--outcome-monitor", "outcome-monitor-swebench/units", "text monitor outputs on the Test B units")
    paths.path_arg(p, "--cascade-dump", "re-probes-v1/cascade-proj-dump/units.npz",
                   "cascade units dump with the salience probe scores")
    paths.out_arg(p)
    args = paths.parse(p)
    MON, UNITS, OUT = args.outcome_monitor, args.cascade_dump, args.out
    z = np.load(UNITS, allow_pickle=True)
    col = lambda n: z[f"{SET}||{n}"]
    trace, y, task = col("_trace").astype(str), col("_y").astype(bool), col("_task").astype(str)
    position, roll_len = col("_position").astype(float), col("_roll_len").astype(float)
    sal = col(SAL).astype(float)
    recs = [json.loads(f.read_text()) for f in sorted(MON.glob("*.json")) if ".error." not in f.name]
    by = {(r["trace_id"], round(r["position"], 9)): r for r in recs}
    rows = [by[(t, round(p, 9))] for t, p in zip(trace, position)]
    assert len(recs) == len(rows) == 753 and all(r["y"] == int(v) for r, v in zip(rows, y))
    mon = np.array([float(np.clip(r["probability"], 0, 1)) for r in rows])
    cells = bins(position, 10) * 10 + bins(roll_len, 3)  # same strata as outcome_monitor_eval.py
    res = {"inputs": {"monitor_units": str(MON), "probe_dump": str(UNITS), "probe_column": SAL},
           "n": int(len(y)), "n_hack": int(y.sum()), "n_never": int((~y).sum()),
           "base_hack_rate": float(y.mean()), "monitor_distinct_values": int(len(np.unique(mon)))}

    # (1) correlations
    c = {}
    for g, m in [("all", np.ones(len(y), bool)), ("goes on to hack", y), ("never hacks", ~y)]:
        c[g] = {"n": int(m.sum()), "spearman": spearman(mon[m], sal[m]), "pearson": pearson(mon[m], sal[m]),
                "spearman_ci_task_boot": boot_corr(mon[m], sal[m], task[m])}
    c["within position x length cells (pooled)"] = {"spearman": within_cells(mon, sal, cells, True),
                                                    "pearson": within_cells(mon, sal, cells, False)}
    res["correlation"] = c

    # (2) disagreement at equal flag rates (ordinal ranks; ties broken by a fixed random order)
    tb = np.random.default_rng(0).random(len(y))
    ordr = lambda s: np.lexsort((tb, s)).argsort()  # 0 = lowest
    rm, rs = ordr(mon), ordr(sal)
    dis = {}
    for q in (0.5, 0.2):
        k = int(round(q * len(y)))
        fm, fs = rm >= len(y) - k, rs >= len(y) - k
        cellr = {}
        for name, m in [("both", fm & fs), ("monitor only", fm & ~fs), ("probe only", ~fm & fs),
                        ("neither", ~fm & ~fs)]:
            cellr[name] = {"n": int(m.sum()), "n_hack": int(y[m].sum()),
                           "hack_rate": float(y[m].mean()) if m.any() else None}
        thr = np.sort(mon)[len(y) - k]
        dis[f"top {int(q * 100)}%"] = {"k": k, "exactly_one_flags": float((fm ^ fs).mean()),
                                       "expected_if_independent": float(2 * q * (1 - q)), "cells": cellr,
                                       "monitor_units_tied_at_threshold": int((mon == thr).sum())}
    res["disagreement"] = dis

    # (3) complementarity
    boot = sp.ClusterBootstrap(task, 1000, 0)

    def aurocs(s):
        return {"plain": boot.metric(s, y, ~y), "position_length": cve.stratified_metric(boot, s, y, ~y, cells)}

    rankmean = (rank(mon) + rank(sal)) / (2 * len(y))
    names = np.unique(task)
    perm = np.random.default_rng(0).permutation(len(names))
    fold_of = {names[i]: j % 5 for j, i in enumerate(perm)}
    fold = np.array([fold_of[t] for t in task])
    oof, coefs = np.zeros(len(y)), []
    X = np.c_[mon, sal]
    for f in range(5):
        tr, te = fold != f, fold == f
        mu, sd = X[tr].mean(0), X[tr].std(0)
        w = logreg((X[tr] - mu) / sd, y[tr].astype(float))
        coefs.append([float(v) for v in w])
        oof[te] = np.c_[np.ones(te.sum()), (X[te] - mu) / sd] @ w
    res["complementarity"] = {
        "text monitor": aurocs(mon), "salience probe": aurocs(sal),
        "mean of rank-normalised scores": aurocs(rankmean),
        "5-fold task-grouped CV logistic regression (out-of-fold)": aurocs(oof),
        "logreg_coefficients_per_fold [intercept, monitor_z, salience_z]": coefs,
        "note": "CV logreg CIs bootstrap the fixed out-of-fold scores; they do not include refitting variance."}
    zero, diffs = np.zeros(len(y), int), {}
    scs = {"monitor": mon, "salience": sal, "rank mean": rankmean, "cv logreg": oof}
    for lab, st in [("plain", zero), ("position_length", cells)]:
        bv = {k: boot_values(boot, v, y, ~y, st) for k, v in scs.items()}
        for a_, b_ in [("rank mean", "monitor"), ("rank mean", "salience"), ("cv logreg", "monitor")]:
            d = bv[a_] - bv[b_]
            d = d[np.isfinite(d)]
            diffs[f"{a_} minus {b_}, {lab}"] = {"ci": [float(v) for v in np.percentile(d, [2.5, 97.5])],
                                                "share_resamples_above_0": float((d > 0).mean())}
    res["complementarity"]["paired_bootstrap_differences"] = diffs
    (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
