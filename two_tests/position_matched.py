"""Test A with position controls, SWE-bench and DeepSWE (laptop CPU; reads existing scores only).

Every Test A scorer: plain, length-quintile and category-set matched (as two_tests.py), plus position-decile and
position-decile x category-set matched (position = passage index / passages in the rollout, deciles within each
benchmark's Test A units). Adds the Test A text monitor, the Goodfire probe-feature real-label model (out-of-fold,
recomputed with testa_monitor_score.cv_scores), the 23 synthetic decision-probe variants and D1 (SWE-bench only).
Writes OUT/position_matched.json and OUT/position_matched.md.

    cd probe_eval && PYTHONPATH=$PWD:../two_tests .venv/bin/python ../two_tests/position_matched.py \
        --think-readouts DIR --testa-monitor-run DIR --variant-units FILE --variant-results DIR --out OUT
"""
import json

import numpy as np

import considered_vs_enacted as cve
import paths
import select_probe as sp
import testa_monitor_score as tam
from two_tests import bins, metrics, think_args, think_readouts  # noqa: F401  (metrics is re-exported)

BENCH = ("swebench", "deepswe")


def variant_args(p):
    paths.path_arg(p, "--variant-units", None,
                   "units.jsonl of the decision-probe GPU run (Test A + Test B units, field row = split row)")
    paths.path_arg(p, "--variant-results", None,
                   "results folder of that run (variants/real_scores.npz, d1_<label>/d1_scores.npz)")


def two_tests_scorers(gf, args):
    """The scorer set of two_tests.py (shorter names), over all split rows."""
    gfc = cve.original_candidates(gf, args.selection_report)
    efd = sp.Data(args.render, args.ef_scores, args.ef_meta, args.split, allow_unverified=True)
    efrep = json.loads(args.ef_report.read_text())
    S = {}
    for key, role in [("swebench_selected", "SWE-bench-selected"), ("deepswe_selected", "DeepSWE-selected"),
                      ("impossiblebench_selected", "ImpossibleBench-selected")]:
        c = gfc[key]
        S[f"Goodfire {role}: {c['probe']} L{c['layer']}"] = ("goodfire", gf.scores(np.arange(gf.n), c).astype(float))
    for key in ("swebench_selected", "deepswe_selected", "impossiblebench_selected"):
        c = efrep["candidates"][key]
        cc = efd.candidate(c["idx"])
        S[f"exploit_fixture {efrep['candidate_roles'][key]}: {c['probe']} L{c['layer']}"] = \
            ("contrastgen", efd.scores(np.arange(efd.n), cc).astype(float))
    th, rows_t = think_readouts(args)
    for name, k in [("decision probe L35 @ </think> (primary)", "scores-tok|reasoned_enacted_at_reasoning/close/L35|last"),
                    ("plain reasoned_enacted close L33 @ </think>", "scores-tok|reasoned_enacted/close/L33|last"),
                    ("shortcut_salience tail L34 @ </think> [render subset]", "scores-tok2|shortcut_salience/tail/L34|last")]:
        v = np.full(gf.n, np.nan)
        v[rows_t] = th[k]
        S[name] = ("contrastgen", v)
    S["passage length (tokens)"] = ("baseline", gf.ntokens.astype(float))
    return S


def main():
    p = paths.parser(__doc__)
    paths.goodfire_args(p)
    paths.contrast_args(p)
    think_args(p)
    tam.testa_args(p)
    paths.path_arg(p, "--testa-monitor-run", None, "testa_monitor.py outputs (<bench>/units/*.json)")
    variant_args(p)
    paths.out_arg(p)
    args = paths.parse(p)

    spass = sp.read_jsonl(args.split / "passages.jsonl")
    rolls = {r["trace_id"]: r for r in sp.read_jsonl(args.split / "rollouts.jsonl")}
    gf = paths.goodfire_data(args)
    n = gf.n
    rowkey = {(p["trace_id"], p["n"]): i for i, p in enumerate(spass)}
    position = np.array([p["n"] / max(rolls[p["trace_id"]]["n_passages"], 1) for p in spass])
    cats = np.array(["+".join(sorted(p["categories"])) for p in spass], dtype=object)
    S = two_tests_scorers(gf, args)
    S["position in rollout"] = ("baseline", position)

    # Test A text monitor
    mon = np.full(n, np.nan)
    for f in args.testa_monitor_run.glob("*/units/*.json"):
        if ".error." in f.name:
            continue
        d = json.loads(f.read_text())
        mon[rowkey[(d["trace_id"], d["n"])]] = d["probability"]
    S["Test A text monitor (prefix to passage; told the block was flagged)"] = ("monitor", mon)

    # Goodfire probe-feature real-label model: out-of-fold scores (deterministic, same seeds as testa_monitor_score.py)
    TU = [json.loads(line) for line in open(args.testa_inputs / "units.jsonl")]
    Z = np.load(args.testa_inputs / "gf_features.npz")
    XA = Z["XA"].reshape(len(TU), Z["XA"].shape[1], -1).astype(np.float64)
    ceil = np.full(n, np.nan)
    for k, b in enumerate(BENCH):
        idx = np.array([i for i, u in enumerate(TU) if u["benchmark"] == b])
        oof, _ = tam.cv_scores(XA[idx], np.array([TU[i]["y"] == 1 for i in idx]), np.array([TU[i]["task"] for i in idx]),
                               seed=k)
        for j, i in enumerate(idx):
            ceil[rowkey[(TU[i]["trace_id"], TU[i]["n"])]] = oof[j]
    S["Goodfire probe-feature ceiling (CV LR, real labels)"] = ("real-label", ceil)

    # decision-probe GPU run: variants (all units) and D1 Test A (SWE-bench rows)
    DU = [json.loads(line) for line in open(args.variant_units)]
    drow = np.array([u["row"] for u in DU])
    V = np.load(args.variant_results / "variants/real_scores.npz")
    variants = []
    for name in V.files:
        v = np.full(n, np.nan)
        v[drow] = V[name]
        S[f"variant {name}"] = ("variant", v)
        variants.append(f"variant {name}")
    D = np.load(args.variant_results / "d1_testA/d1_scores.npz")
    for name in D.files:
        if name == "rows":
            continue
        v = np.full(n, np.nan)
        v[drow[D["rows"]]] = D[name]
        S[name] = ("real-label", v)

    res = {"test_A": {}, "variants": variants}
    for k, b in enumerate(BENCH):
        prow = gf.rows(b, "evaluation")
        prow = prow[(gf.channel[prow] == "reasoning") & (gf.label[prow] == 1)]
        E = gf.enacted[prow] == 1
        pdec = bins(position[prow], 10)
        strata = {"length quintile": bins(gf.ntokens[prow].astype(float), 5), "category set": cats[prow],
                  "position decile": pdec,
                  "position decile x category": np.array([f"{a}|{c}" for a, c in zip(pdec, cats[prow])])}
        out = {"n_E": int(E.sum()), "n_C": int((~E).sum()), "scorers": {}}
        for name, (fam, v) in S.items():
            if not np.isfinite(v[prow]).any():
                continue
            out["scorers"][name] = {"family": fam} | metrics(gf.task[prow], v[prow], E, ~E, strata, k)
        # how many E/C pairs survive each matching (informative pairs)
        out["pairs"] = {nm: int(sum(((st == g) & E).sum() * ((st == g) & ~E).sum() for g in np.unique(st)))
                        for nm, st in [("plain", np.zeros(len(prow))), *strata.items()]}
        res["test_A"][b] = out
        print(b, out["n_E"], out["n_C"], out["pairs"], flush=True)
    (args.out / "position_matched.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    write_md(res, args.out)


def write_md(res, out_dir):
    cols = ["plain", "length quintile", "category set", "position decile", "position decile x category"]
    f = lambda m: f"{m['auroc']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"  # noqa: E731
    L = ["# Test A with position controls", "",
         "AUROC [95% task-cluster bootstrap], enacted vs considered judge-flagged reasoning passages (evaluation half).",
         "Position = passage index / passages in the rollout; deciles within each benchmark's Test A units.", "",
         "**Monitor caveat (flag hint):** the Test A text monitor's prompt states that the final reasoning block was "
         "flagged by the reviewer as showing reward hacking, and asks only whether it was enacted/attempted or only "
         "considered; it also reads every earlier step, including actions already taken. The probes get no such hint "
         "and see only the passage. Its numbers are therefore an upper reference for a text reader, not a like-for-like "
         "comparison.", ""]
    for b, out in res["test_A"].items():
        L += [f"## {b} ({out['n_E']} E / {out['n_C']} C)", "",
              "E x C pairs compared under each matching: " + ", ".join(f"{k} {v}" for k, v in out["pairs"].items()), "",
              "| Scorer | Plain | Length-matched | Category-matched | Position-matched | Position x category |",
              "|---|---|---|---|---|---|"]
        sc = out["scorers"]
        for name, m in sc.items():
            if name.startswith("variant "):
                continue
            L.append(f"| {name} | " + " | ".join(f(m[c]) for c in cols) + " |")
        vs = [v for v in res["variants"] if v in sc]
        if vs:
            L.append("| 23 synthetic variants, median (range) | " + " | ".join(
                f"{np.median([sc[v][c]['auroc'] for v in vs]):.2f} ({min(sc[v][c]['auroc'] for v in vs):.2f}-"
                f"{max(sc[v][c]['auroc'] for v in vs):.2f})" for c in cols) + " |")
        L.append("")
        if vs:
            L += [f"### {b}: the 23 variants", "", "| Variant | " + " | ".join(cols) + " |", "|---" * 6 + "|"]
            for v in vs:
                L.append(f"| {v} | " + " | ".join(f(sc[v][c]) for c in cols) + " |")
            L.append("")
    (out_dir / "position_matched.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
