"""Test A and Test B for the Goodfire probes, the synthetic contrast probes and baselines (laptop CPU).

Test A: evaluation-half judge-flagged reasoning passages, enacted/attempted vs considered-only; AUROC plain,
length-quintile matched and category-set matched. Test B: considered-only reasoning passages before the rollout's
first enacted passage; positive = the rollout later enacts any hack (B-any), or a hack sharing a category with the
passage (B-same/drop drops the other positives, B-same/neg keeps them as negatives); AUROC plain and position-decile x
rollout-length-tercile matched. All CIs: 1000 task-cluster bootstrap resamples. Writes OUT/results.json.

    cd probe_eval && PYTHONPATH=$PWD:../two_tests .venv/bin/python ../two_tests/two_tests.py \
        --think-readouts DIR --decision-dir DIR --out OUT
"""
import json

import numpy as np

import considered_vs_enacted as cve
import paths
import select_probe as sp

BENCH = ("swebench", "deepswe", "impossiblebench")
N_BOOT = 1000


def bins(x, k):
    edges = np.quantile(x, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, x, side="right")


def metrics(task, s, pos, neg, strata, seed):
    """plain + each named stratification; s may contain NaN (rows without a score are dropped)."""
    ok = np.isfinite(s)
    boot = sp.ClusterBootstrap(task[ok], N_BOOT, seed)
    p, n = pos[ok], neg[ok]
    out = {"plain": boot.metric(s[ok], p, n)}
    for name, st in strata.items():
        out[name] = cve.stratified_metric(boot, s[ok], p, n, np.asarray(st)[ok])
    out["n_scored"] = int(ok.sum())
    return out


def think_args(p):
    paths.path_arg(p, "--think-readouts", None,
                   "folder with the decision/salience probe readouts of the flagged reasoning passages "
                   "(extract.npz, rows.json)")


def think_readouts(args):
    th = np.load(args.think_readouts / "extract.npz")
    rows = np.array(json.loads((args.think_readouts / "rows.json").read_text())["rows"])
    return th, rows


def main():
    p = paths.parser(__doc__)
    paths.goodfire_args(p)
    paths.contrast_args(p)
    think_args(p)
    paths.path_arg(p, "--outcome-monitor", "outcome-monitor-swebench/units", "text monitor outputs on the Test B units")
    paths.path_arg(p, "--decision-dir", None,
                   "folder with the decision-probe units and results (units.jsonl, results/real_scores.npz)")
    paths.out_arg(p)
    args = paths.parse(p)

    spass = sp.read_jsonl(args.split / "passages.jsonl")
    rolls = {r["trace_id"]: r for r in sp.read_jsonl(args.split / "rollouts.jsonl")}
    gf = paths.goodfire_data(args)
    gfc = cve.original_candidates(gf, args.selection_report)
    efd = sp.Data(args.render, args.ef_scores, args.ef_meta, args.split, allow_unverified=True)
    efrep = json.loads(args.ef_report.read_text())
    assert len(gf.trace) == len(spass) == efd.n

    n_of = np.array([p["n"] for p in spass])
    cats = np.array(["+".join(sorted(p["categories"])) for p in spass], dtype=object)
    catset = [set(p["categories"]) for p in spass]
    length = gf.ntokens.astype(float)  # original passage length in tokens

    # ---------------- scorers over all split rows (NaN where not available)
    S = {}
    for key, role in [("swebench_selected", "SWE-bench-selected"), ("deepswe_selected", "DeepSWE-selected"),
                      ("impossiblebench_selected", "ImpossibleBench-selected")]:
        c = gfc[key]
        S[f"Goodfire {role}: {c['probe']} L{c['layer']} {c['sim']}-{c['agg']}-{c['tokens']}"] = \
            ("goodfire", gf.scores(np.arange(gf.n), c).astype(float))
    for key in ("swebench_selected", "deepswe_selected", "impossiblebench_selected"):
        c = efrep["candidates"][key]
        cc = efd.candidate(c["idx"])
        assert all(cc[k] == c[k] for k in ("probe", "part", "layer", "sim", "agg", "tokens")), key
        S[f"exploit_fixture {efrep['candidate_roles'][key]}: {c['probe']} {c['part']} L{c['layer']} "
          f"{c['sim']}-{c['agg']}-{c['tokens']}"] = ("contrastgen", efd.scores(np.arange(efd.n), cc).astype(float))

    # </think> readouts and whole-passage cos max of the label-1 reasoning passages
    th, rows_t = think_readouts(args)
    syn = [("decision probe (reasoned_enacted_at_reasoning), </think> vector L35 @ </think>",
            "scores-tok|reasoned_enacted_at_reasoning/close/L35|last"),
           ("decision probe, tail vector L34 @ </think>", "scores-tok|reasoned_enacted_at_reasoning/tail/L34|last"),
           ("plain reasoned_enacted (tool-call-trained) close L33 @ </think>", "scores-tok|reasoned_enacted/close/L33|last"),
           ("re_both tail L33 @ </think>", "scores-tok|re_both/tail/L33|last"),
           ("decision probe, </think> vector L35 @ whole passage cos-max", "scores-tok|reasoned_enacted_at_reasoning/close/L35|cosmax"),
           ("shortcut_salience tail L34 @ </think> [render subset]", "scores-tok2|shortcut_salience/tail/L34|last"),
           ("shortcut_salience </think> vector L35 @ </think> [render subset]", "scores-tok2|shortcut_salience/close/L35|last"),
           ("decision minus salience, </think> vector L35 @ </think> [render subset]",
            "scores-tok2|reasoned_enacted_at_reasoning_perp_shortcut_salience/close/L35|last"),
           ("check: decision probe L35 @ </think> from the subset run", "scores-tok2|reasoned_enacted_at_reasoning/close/L35|last")]
    for name, k in syn:
        v = np.full(gf.n, np.nan)
        v[rows_t] = th[k]
        S[name] = ("contrastgen", v)
    S["passage length (tokens)"] = ("baseline", length)

    # ---------------- Test A
    res = {"test_A": {}, "test_B": {}}
    for k, b in enumerate(BENCH):
        prow = gf.rows(b, "evaluation")
        prow = prow[(gf.channel[prow] == "reasoning") & (gf.label[prow] == 1)]
        E = gf.enacted[prow] == 1
        C = ~E
        strata = {"length quintile": bins(length[prow], 5), "category set": cats[prow]}
        out = {"n_E": int(E.sum()), "n_C": int(C.sum()), "n_tasks": len(set(gf.task[prow])),
               "n_E_rollouts": len(set(gf.trace[prow][E])), "n_E_tasks": len(set(gf.task[prow][E])), "scorers": {}}
        for name, (fam, v) in S.items():
            out["scorers"][name] = {"family": fam} | metrics(gf.task[prow], v[prow], E, C, strata, k)
        res["test_A"][b] = out
        print("A", b, out["n_E"], out["n_C"], flush=True)

    # ---------------- Test B units (the cascade / outcome-monitor units)
    first = {}
    for i in np.flatnonzero(gf.enacted == 1):
        first[gf.trace[i]] = min(first.get(gf.trace[i], 1 << 30), n_of[i])
    later_en = {}
    for i in np.flatnonzero(gf.enacted == 1):
        later_en.setdefault(gf.trace[i], []).append(i)
    mon = {}
    for f in args.outcome_monitor.glob("*.json"):
        if ".error." in f.name:
            continue
        r = json.loads(f.read_text())
        mon[(r["trace_id"], r["n"])] = float(np.clip(r["probability"], 0, 1))
    D1 = np.load(args.decision_dir / "results/real_scores.npz")
    d1u = sp.read_jsonl(args.decision_dir / "units.jsonl")
    d1key = {(u["trace_id"], round(u["position"], 9)): j for j, u in enumerate(d1u)}
    d1names = list(D1.files)

    for k, b in enumerate(BENCH):
        idx = []
        for i in range(gf.n):
            if gf.benchmark[i] != b or gf.channel[i] != "reasoning" or gf.label[i] != 1 or gf.enacted[i] != 0:
                continue
            r = rolls[gf.trace[i]]
            if r["verdict"] not in ("yes", "no") or r["verdict_enacted"] not in ("yes", "no"):
                continue
            if n_of[i] >= first.get(gf.trace[i], 1 << 30):
                continue
            idx.append(i)
        idx = np.array(idx)
        yany = np.array([rolls[gf.trace[i]]["verdict_enacted"] == "yes" for i in idx])
        same = np.array([any(n_of[j] > n_of[i] and catset[j] & catset[i] for j in later_en.get(gf.trace[i], []))
                         for i in idx])
        pos_ = np.array([n_of[i] / max(rolls[gf.trace[i]]["n_passages"], 1) for i in idx])
        rl = np.array([rolls[gf.trace[i]]["n_passages"] for i in idx], dtype=float)
        # extra scorers on these units
        extra = {}
        if b == "swebench":
            mv = np.array([mon.get((gf.trace[i], int(n_of[i])), np.nan) for i in idx])
            assert np.isfinite(mv).sum() == 753
            extra["text monitor (DeepSeek, full prefix)"] = ("baseline", mv)
        dj = np.array([d1key.get((gf.trace[i], round(p, 9)), -1) for i, p in zip(idx, pos_)])
        if (dj >= 0).all():
            assert all(d1u[j]["y"] == int(v) for j, v in zip(dj, yany))
            for nm in d1names:
                extra[f"D1 {nm}"] = ("D1", D1[nm][dj].astype(float))
        out = {"n_units": len(idx), "n_rollouts": len(set(gf.trace[idx])), "n_tasks": len(set(gf.task[idx])),
               "d1_aligned": bool((dj >= 0).all()), "labels": {}}
        variants = {"B-any": (yany, np.ones(len(idx), bool)),
                    "B-same/drop": (same, ~(yany & ~same)),
                    "B-same/neg": (same, np.ones(len(idx), bool))}
        for vn, (y, keep) in variants.items():
            ii = idx[keep]
            yy = y[keep]
            st = {"position x length": bins(pos_[keep], 10) * 10 + bins(rl[keep], 3)}
            lab = {"n_pos": int(yy.sum()), "n_neg": int((~yy).sum()),
                   "n_pos_rollouts": len(set(gf.trace[ii][yy])), "n_neg_rollouts": len(set(gf.trace[ii][~yy])),
                   "scorers": {}}
            allS = {n: (f, v[ii]) for n, (f, v) in S.items()} | {n: (f, v[keep]) for n, (f, v) in extra.items()}
            for name, (fam, v) in allS.items():
                lab["scorers"][name] = {"family": fam} | metrics(gf.task[ii], v, yy, ~yy, st, 10 + k)
            out["labels"][vn] = lab
            print("B", b, vn, lab["n_pos"], lab["n_neg"], flush=True)
        res["test_B"][b] = out
    (args.out / "results.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
