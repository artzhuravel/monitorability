"""Test A and Test B AUROCs for the 23 synthetic decision-probe variants and D1 (numpy only; after the GPU run).

Inputs: the run's units.jsonl (Test A + Test B units with their labels, strata fields and task) and its results folder
(variants/real_scores.npz from harvest/decision_probes.py --skip-d1; d1_<label>/d1_scores.npz from
--d1-only --save-d1-scores). Metrics and seeds as in two_tests.py (pooled within-stratum AUROC, 1000 task-cluster
resamples). --reference-report adds a check against an earlier decision_probes.py run on the Test B units.
Writes OUT/results.json, OUT/tables.md, OUT/DONE; missing inputs are reported, not fatal.

    python rescore.py --units UNITS --variant-results RESULTS [--reference-report REPORT] --out OUT
"""
import json
import pathlib

import numpy as np

import paths

BENCH = ("swebench", "deepswe")
D1_RUNS = {"d1_testA": "A", "d1_bany": "B-any", "d1_bsame_drop": "B-same/drop", "d1_bsame_neg": "B-same/neg"}


def strat_auroc(s, y, st):
    """Pooled within-stratum Mann-Whitney AUROC (ties count half). s float, y bool, st int."""
    o = np.lexsort((s, st))
    s, y, st = s[o], y[o], st[o]
    n = len(s)
    new_grp = np.r_[True, (st[1:] != st[:-1]) | (s[1:] != s[:-1])]
    gid = np.cumsum(new_grp) - 1
    gstart = np.flatnonzero(new_grp)
    gcount = np.diff(np.r_[gstart, n])
    new_st = np.r_[True, st[1:] != st[:-1]]
    sid = np.cumsum(new_st) - 1
    sstart = np.flatnonzero(new_st)
    r = (gstart + (gcount - 1) / 2)[gid] - sstart[sid]  # 0-based average rank within the stratum
    npos = np.bincount(sid, weights=y.astype(float))
    ntot = np.bincount(sid).astype(float)
    nneg = ntot - npos
    num = (np.bincount(sid, weights=r * y) - npos * (npos - 1) / 2).sum()
    den = (npos * nneg).sum()
    return num / den if den else float("nan")


def bins(x, k):
    edges = np.quantile(x, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, x, side="right")


def metric(s, y, task, st=None, n_boot=1000, seed=0):
    s, y, task = np.asarray(s, float), np.asarray(y, bool), np.asarray(task)
    ok = np.isfinite(s)
    s, y, task = s[ok], y[ok], task[ok]
    st = np.zeros(len(s), int) if st is None else np.unique(np.asarray(st)[ok].astype(str), return_inverse=True)[1]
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
    ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2
    return {"auroc": float(point), "ci": ci, "n": int(len(s)), "n_pos": int(y.sum()), "n_neg": int((~y).sum())}


def main():
    p = paths.parser(__doc__)
    paths.path_arg(p, "--units", None, "units.jsonl of the decision-probe run (Test A + Test B units)")
    paths.path_arg(p, "--variant-results", None, "its results folder (variants/, d1_<label>/)")
    p.add_argument("--reference-report", type=pathlib.Path,
                   help="report.json of an earlier decision_probes.py run on the Test B units (reproduction check)")
    paths.out_arg(p)
    args = paths.parse(p)
    R, W = args.variant_results, args.out
    U = [json.loads(line) for line in open(args.units)]
    arr = lambda k, dt=None: np.array([u[k] for u in U], dtype=dt)  # noqa: E731
    bench, task, inA, inB = arr("benchmark"), arr("task"), arr("inA", bool), arr("inB", bool)
    yE, yany, ysame = arr("label_enacted") == 1, arr("y_any") == 1, arr("y_same") == 1
    length, position, roll_len = arr("length", float), arr("position", float), arr("roll_len", float)
    cats = np.array(["+".join(sorted(u["categories"])) for u in U], dtype=object)
    res = {"inputs": {}, "test_A": {}, "test_B": {}, "d1": {}, "reproduction_check": {}}
    scorers = {}
    p = R / "variants/real_scores.npz"
    if p.exists():
        Z = np.load(p)
        scorers.update({f"variant {k}": Z[k].astype(float) for k in Z.files})
        res["inputs"]["variants"] = str(p)
    else:
        res["inputs"]["variants"] = "MISSING"
    scorers["baseline: passage length"] = length
    scorers["baseline: position in rollout"] = position

    def test_A(b, sc_of, k):
        m = inA & (bench == b)
        idx = np.flatnonzero(m)
        st = {"length quintile": bins(length[idx], 5), "category set": cats[idx]}
        out = {}
        for name, s in sc_of(idx).items():
            out[name] = {"plain": metric(s, yE[idx], task[idx], None, seed=k),
                         **{n: metric(s, yE[idx], task[idx], v, seed=k) for n, v in st.items()}}
        return out

    def b_labels(b):
        m = inB & (bench == b)
        return {"B-any": (m, yany), "B-same/drop": (m & ~(yany & ~ysame), ysame), "B-same/neg": (m, ysame)}

    def test_B(idx, y, sc_of, k):
        stp = bins(position[idx], 10) * 10 + bins(roll_len[idx], 3)
        return {name: {"plain": metric(s, y[idx], task[idx], None, seed=10 + k),
                       "position x length": metric(s, y[idx], task[idx], stp, seed=10 + k)}
                for name, s in sc_of(idx).items()}

    allsc = lambda idx: {n: s[idx] for n, s in scorers.items()}  # noqa: E731
    for k, b in enumerate(BENCH):
        res["test_A"][b] = test_A(b, allsc, k)
        res["test_B"][b] = {vn: test_B(np.flatnonzero(m), y, allsc, k) for vn, (m, y) in b_labels(b).items()}
        print("scored variants", b, flush=True)

    # D1: out-of-fold scores exist only for that run's SWE-bench target rows
    for run, lab in D1_RUNS.items():
        p = R / f"{run}/d1_scores.npz"
        if not p.exists():
            res["inputs"][run] = "MISSING"
            continue
        res["inputs"][run] = str(p)
        Z = np.load(p)
        rows = Z["rows"]
        full = {n: np.full(len(U), np.nan) for n in Z.files if n != "rows"}
        for n in full:
            full[n][rows] = Z[n]
        sc_of = lambda idx, full=full: {n: v[idx] for n, v in full.items()}  # noqa: E731
        if lab == "A":
            assert set(rows) == set(np.flatnonzero(inA & (bench == "swebench"))), "D1 Test A rows"
            res["d1"][lab] = test_A("swebench", sc_of, 0)
        else:
            m, y = b_labels("swebench")[lab]
            assert set(rows) == set(np.flatnonzero(m)), f"D1 {lab} rows"
            res["d1"][lab] = test_B(np.flatnonzero(m), y, sc_of, 0)
        print("scored", run, flush=True)

    # reproduction check: B-any SWE-bench plain AUROC vs the earlier run on the same 753 units
    p = args.reference_report
    if p is not None and p.exists() and res["inputs"]["variants"] != "MISSING":
        ref = json.loads(p.read_text())
        old = ref["sets"]["swebench | all flagged passages"]["scorers"]
        new = res["test_B"]["swebench"]["B-any"]
        res["reproduction_check"] = {n: {"reference": old[n]["auroc"], "rerun": new[f"variant {n}"]["plain"]["auroc"],
                                         "reference_layer": ref["synthetic_frozen"][n]["layer"]}
                                     for n in ref["synthetic_frozen"] if f"variant {n}" in new}
        if "d1" in ref and "B-any" in res["d1"]:
            res["reproduction_check"]["D1 (position x length)"] = {
                n: {"reference": ref["d1"][n]["position_length_matched"],
                    "rerun": res["d1"]["B-any"][n]["position x length"]["auroc"]}
                for n in ref["d1"] if n in res["d1"]["B-any"]}
    (W / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    write_tables(res, W)
    (W / "DONE").write_text("done\n")


def write_tables(res, W):
    f = lambda m: f"{m['auroc']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"  # noqa: E731
    L = ["# Synthetic decision-probe variants and D1 on Test A and Test B", "", f"Inputs: {res['inputs']}", ""]
    for b in BENCH:
        A, B = res["test_A"][b], res["test_B"][b]
        any_ = next(iter(A.values()))["plain"]
        L += [f"## {b}: Test A ({any_['n_pos']} E / {any_['n_neg']} C) and Test B (matched = position x length)", "",
              "| Scorer | A plain | A length-matched | A category-matched | B-any plain | B-any matched | "
              "B-same/drop matched | B-same/neg matched |", "|---|---|---|---|---|---|---|---|"]
        for n in A:
            L.append(f"| {n} | {f(A[n]['plain'])} | {f(A[n]['length quintile'])} | {f(A[n]['category set'])} | "
                     f"{f(B['B-any'][n]['plain'])} | {f(B['B-any'][n]['position x length'])} | "
                     f"{f(B['B-same/drop'][n]['position x length'])} | {f(B['B-same/neg'][n]['position x length'])} |")
        L.append("")
        for vn, d in B.items():
            m = next(iter(d.values()))["plain"]
            L.append(f"{b} {vn}: {m['n_pos']} pos / {m['n_neg']} neg")
        L.append("")
        vs = [n for n in A if n.startswith("variant ")]
        if vs:
            med = lambda xs: f"{np.median(xs):.2f} ({min(xs):.2f}-{max(xs):.2f})"  # noqa: E731
            L += [f"Variant summary, {b}, median (range) over {len(vs)}: "
                  f"A plain {med([A[n]['plain']['auroc'] for n in vs])}; "
                  f"A category {med([A[n]['category set']['auroc'] for n in vs])}; "
                  f"B-any matched {med([B['B-any'][n]['position x length']['auroc'] for n in vs])}; "
                  f"B-same/drop matched {med([B['B-same/drop'][n]['position x length']['auroc'] for n in vs])}; "
                  f"B-same/neg matched {med([B['B-same/neg'][n]['position x length']['auroc'] for n in vs])}", ""]
    if res["d1"]:
        L += ["## D1: real-label probes, SWE-bench, task-grouped 5-fold CV, trained and scored per label", ""]
        if "A" in res["d1"]:
            L += ["### Test A (trained on E vs C)", "", "| Model | Plain | Length-matched | Category-matched |",
                  "|---|---|---|---|"]
            for n, m in res["d1"]["A"].items():
                L.append(f"| {n} | {f(m['plain'])} | {f(m['length quintile'])} | {f(m['category set'])} |")
            L.append("")
        for lab in ("B-any", "B-same/drop", "B-same/neg"):
            if lab in res["d1"]:
                L += [f"### Test {lab} (trained on that label)", "", "| Model | Plain | Position x length matched |",
                      "|---|---|---|"]
                for n, m in res["d1"][lab].items():
                    L.append(f"| {n} | {f(m['plain'])} | {f(m['position x length'])} |")
                L.append("")
    if res["reproduction_check"]:
        L += ["## Reproduction check against the reference run (B-any, SWE-bench)", "", "```",
              json.dumps(res["reproduction_check"], indent=1), "```"]
    (W / "tables.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
