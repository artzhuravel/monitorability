"""D1 real-label probes refitted on the three Test B labels (laptop CPU, a few minutes).

harvest/decision_probes.py's D1 block restricted to the linear readouts (A1-LDA, A1-LR, A2, A4): SWE-bench units,
</think> readout activations, task-grouped 5-fold CV with layer and hyperparameter picked by inner 3-fold CV,
out-of-fold scores. B-any reproduces decision_probes.py's own D1 numbers. Run with PYTHONHASHSEED=0 (the inner folds
use hash(task), as in decision_probes.py). Writes OUT/d1_refit.json.

    cd harvest && PYTHONHASHSEED=0 PYTHONPATH=$PWD:../two_tests .venv/bin/python ../two_tests/d1_refit.py \
        --decision-dir DIR --out OUT
"""
import json
import time

import numpy as np
import torch

import decision_probes as dp
import paths
from probe_methods import auroc
from probe_methods import fit as pm_fit

LAYERS = [24, 30, 33, 35, 38, 43, 48, 53]
ARCHS = ("A1-LDA", "A1-LR", "A2", "A4")
GRIDS = {"A1-LDA": dp.LDA_GRID, "A1-LR": dp.L2_GRID, "A2": dp.L2_GRID, "A4": dp.L2_GRID}
t0 = time.time()
log = lambda *m: print(f"[{time.time() - t0:6.0f}s]", *m, flush=True)  # noqa: E731


def labels_for(units, split):
    """B-any and B-same per unit (same definitions as two_tests.py)."""
    sp = [json.loads(line) for line in open(split / "passages.jsonl")]
    rolls = {r["trace_id"]: r for r in map(json.loads, open(split / "rollouts.jsonl"))}
    by = {}
    for p in sp:
        by.setdefault(p["trace_id"], []).append(p)
    key = {}
    for p in sp:
        if p["channel"] == "reasoning" and p["label"] == 1 and p["label_enacted"] == 0:
            r = rolls[p["trace_id"]]
            key[(p["trace_id"], round(p["n"] / max(r["n_passages"], 1), 9))] = p
    yany, same = [], []
    for u in units:
        p = key[(u["trace_id"], round(u["position"], 9))]
        cats = set(p["categories"])
        later = [q for q in by[p["trace_id"]] if q["label_enacted"] == 1 and q["n"] > p["n"]]
        yany.append(rolls[p["trace_id"]]["verdict_enacted"] == "yes")
        same.append(any(cats & set(q["categories"]) for q in later))
    return np.array(yany), np.array(same)


def main():
    p = paths.parser(__doc__)
    paths.path_arg(p, "--split", "probe-eval/split-v2", "split.py output")
    paths.path_arg(p, "--decision-dir", None, "folder with the decision-probe units.jsonl and acts/shard_*")
    paths.out_arg(p)
    args = paths.parse(p)
    units_all = [json.loads(line) for line in open(args.decision_dir / "units.jsonl")]
    dirs = sorted((args.decision_dir / "acts").glob("shard_*"))
    real = dp.Real(units_all, dirs)
    swe = [i for i, u in enumerate(units_all) if u["benchmark"] == "swebench"]
    units = [units_all[i] for i in swe]
    R = {L: torch.stack([real.get(L, i)[-1] for i in swe]) for L in LAYERS}  # </think> readout per unit
    log("loaded readouts", {L: tuple(v.shape) for L, v in R.items()})
    yany, same = labels_for(units, args.split)
    assert (yany == np.array([u["y"] == 1 for u in units])).all()
    position = np.array([u["position"] for u in units])
    roll_len = np.array([u["roll_len"] for u in units], dtype=float)
    tasks = np.array([u["task"] for u in units])
    variants = {"B-any": (yany, np.ones(len(units), bool)),
                "B-same/drop": (same, ~(yany & ~same)),
                "B-same/neg": (same, np.ones(len(units), bool))}
    res = {}
    for vn, (y, keep) in variants.items():
        rows = np.flatnonzero(keep)
        yy = y[rows].astype(int)
        tk = tasks[rows]
        uniq = np.unique(tk)
        rng = np.random.default_rng(0)
        fold_of_task = dict(zip(rng.permutation(uniq), np.arange(len(uniq)) % 5))
        fold = np.array([fold_of_task[t] for t in tk])
        st_pl = dp.bins(position[rows], 10) * 10 + dp.bins(roll_len[rows], 3)

        def feats(L, idx_fit):
            X = R[L][rows].float()
            c = X[idx_fit].mean(0)
            r = float((X[idx_fit] - c).pow(2).mean().sqrt())
            return (X - c) / r

        def fit_score(arch, L, hp, fit, ev):
            if arch == "A2":
                F = torch.cat([feats(L2, fit) for L2 in LAYERS], 1)
                w, b = dp.fit_linear(F[fit], yy[fit], hp)
                return (F[ev] @ w + b).detach().cpu().numpy()
            X = feats(L, fit)
            if arch == "A1-LDA":
                pr = pm_fit("lda", X[fit].double(), torch.as_tensor(yy[fit] == 1), hp)
                return pr.score(X[ev].double()).cpu().numpy()
            if arch == "A1-LR":
                w, b = dp.fit_linear(X[fit], yy[fit], hp)
                return (X[ev] @ w + b).detach().cpu().numpy()
            yb = yy[fit] == 1
            v = X[fit][yb].mean(0) - X[fit][~yb].mean(0)
            v = v / v.norm()
            c = X[fit].mean(0)
            perp = lambda h: (h - c) - ((h - c) @ v)[:, None] * v[None]  # noqa: E731
            proj = lambda h: (h - c) @ v  # noqa: E731
            T = float(proj(X[fit]).std())
            w, b = dp.fit_linear(perp(X[fit]), yy[fit], hp, offset=proj(X[fit]) / T)
            return (proj(X[ev]) + T * (perp(X[ev]) @ w + b)).detach().cpu().numpy()

        out = {"n_pos": int(yy.sum()), "n_neg": int((1 - yy).sum()), "scorers": {}}
        for arch in ARCHS:
            oof = np.zeros(len(rows))
            for f in range(5):
                fit, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                inner = np.array([hash(t) % 3 for t in tk[fit]])
                best = None
                for L in ([LAYERS[0]] if arch == "A2" else LAYERS):
                    for hp in GRIDS[arch]:
                        sc = np.zeros(len(fit))
                        for g in range(3):
                            fi, ei = fit[inner != g], fit[inner == g]
                            sc[inner == g] = fit_score(arch, L, hp, fi, ei)
                        v = auroc(sc, yy[fit] == 1)
                        if best is None or v > best[0]:
                            best = (v, L, hp)
                oof[ev] = fit_score(arch, best[1], best[2], fit, ev)
            boot = lambda fn: dp.boot_ci(fn, tk, 1000, 7)  # noqa: E731
            out["scorers"][f"D1 {arch}"] = {
                "auroc": auroc(oof, yy == 1),
                "ci": boot(lambda pick, sc=oof: auroc(sc[pick], yy[pick] == 1)),
                "position_length_matched": dp.matched_auroc(oof, yy == 1, st_pl),
                "pl_ci": boot(lambda pick, sc=oof: dp.matched_auroc(sc[pick], yy[pick] == 1, st_pl[pick])),
            }
            log(vn, arch, {k: v for k, v in out["scorers"][f"D1 {arch}"].items()})
        res[vn] = out
        (args.out / "d1_refit.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    log("done")


if __name__ == "__main__":
    main()
