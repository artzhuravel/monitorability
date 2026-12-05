"""DeepSWE Test A, and SWE-bench <-> DeepSWE transfer, for the real-label models (laptop CPU).

Scores the D1 runs of slurm/d1_deepswe.sbatch (within-DeepSWE CV and both transfer directions) and
gf_combined_transfer.py exactly like position_matched.py (same units, strata, metric code and seeds: SWE-bench 0,
DeepSWE 1). Writes OUT/testA_new.json and OUT/testA_tables.md (DeepSWE also lists the frozen scorers from
position_matched.json).

    cd probe_eval && PYTHONPATH=$PWD:../two_tests .venv/bin/python ../two_tests/deepswe_score_testA.py \
        --gf-transfer GF.json --position-matched PM.json --out OUT
"""
import json

import numpy as np

import paths
import position_matched as pm
import select_probe as sp
from two_tests import bins

DS = "probe-eval/deepswe-testA-2026-12-05"
RUNS = (("cv_deepswe", "trained and tested within DeepSWE (CV)"),
        ("swe_to_deepswe", "trained on SWE-bench, tested on DeepSWE"),
        ("deepswe_to_swe", "trained on DeepSWE, tested on SWE-bench"))
FROZEN_FOR = ("deepswe",)  # benchmarks whose table also lists the frozen scorers of position_matched.json


def write_tables(res, pmA, out_dir):
    f = lambda m: f"{m['auroc']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"  # noqa: E731
    cols = ["plain", "category set", "position decile x category"]
    L = ["# Test A on DeepSWE (all scorers) and cross-benchmark transfer", "",
         "AUROC [95% task-cluster bootstrap, 1,000 resamples]. Columns: A: all | A: same hack type | "
         "A: same hack type and position.", ""]
    for b in ("deepswe", "swebench"):
        L += [f"## {b}", "", "| Scorer | A: all | A: same hack type | A: same hack type and position |",
              "|---|---|---|---|"]
        if b in FROZEN_FOR:
            for n, m in pmA[b]["scorers"].items():
                if not n.startswith("variant "):
                    L.append(f"| {n} (frozen / existing) | " + " | ".join(f(m[c]) for c in cols) + " |")
        for n, m in res[b]["scorers"].items():
            L.append(f"| {n} | " + " | ".join(f(m[c]) for c in cols) + " |")
        L.append("")
    (out_dir / "testA_tables.md").write_text("\n".join(L) + "\n")


def main():
    p = paths.parser(__doc__)
    paths.goodfire_args(p)
    paths.path_arg(p, "--units-both", f"{DS}/units_testA_both.jsonl",
                   "units of the D1 DeepSWE runs (Test A units of both benchmarks, field row = split row)")
    paths.path_arg(p, "--d1-results", f"{DS}/results", "folder with <run>/d1_scores.npz of slurm/d1_deepswe.sbatch")
    paths.path_arg(p, "--gf-transfer", None, "gf_combined_transfer.py gf_combined_transfer.json")
    paths.path_arg(p, "--position-matched", None, "position_matched.py position_matched.json (frozen rows)")
    paths.out_arg(p)
    args = paths.parse(p)

    spass = sp.read_jsonl(args.split / "passages.jsonl")
    rolls = {r["trace_id"]: r for r in sp.read_jsonl(args.split / "rollouts.jsonl")}
    gf = paths.goodfire_data(args)
    n = gf.n
    rowkey = {(p["trace_id"], p["n"]): i for i, p in enumerate(spass)}
    position = np.array([p["n"] / max(rolls[p["trace_id"]]["n_passages"], 1) for p in spass])
    cats = np.array(["+".join(sorted(p["categories"])) for p in spass], dtype=object)
    DU = [json.loads(line) for line in open(args.units_both)]
    drow = np.array([u["row"] for u in DU])

    S = {}
    for run, label in RUNS:
        f = args.d1_results / run / "d1_scores.npz"
        if not f.exists():
            print("missing", f)
            continue
        Z = np.load(f)
        for name in Z.files:
            if name == "rows":
                continue
            v = np.full(n, np.nan)
            v[drow[Z["rows"]]] = Z[name]
            S[f"{name} | {label}"] = v
    T = json.loads(args.gf_transfer.read_text())
    for run, label in (("swebench_to_deepswe", "trained on SWE-bench, tested on DeepSWE"),
                       ("deepswe_to_swebench", "trained on DeepSWE, tested on SWE-bench")):
        v = np.full(n, np.nan)
        for key, sc in T[run]["scores"].items():
            tid, nn = key.split("|")
            v[rowkey[(tid, int(nn))]] = sc
        S[f"Combined Goodfire probes | {label}"] = v

    res = {}
    for k, b in enumerate(("swebench", "deepswe")):
        prow = gf.rows(b, "evaluation")
        prow = prow[(gf.channel[prow] == "reasoning") & (gf.label[prow] == 1)]
        E = gf.enacted[prow] == 1
        pdec = bins(position[prow], 10)
        strata = {"length quintile": bins(gf.ntokens[prow].astype(float), 5), "category set": cats[prow],
                  "position decile": pdec,
                  "position decile x category": np.array([f"{a}|{c}" for a, c in zip(pdec, cats[prow])])}
        res[b] = {"n_E": int(E.sum()), "n_C": int((~E).sum()), "scorers": {}}
        for name, v in S.items():
            if not np.isfinite(v[prow]).any():
                continue
            assert np.isfinite(v[prow]).all(), (name, b, int((~np.isfinite(v[prow])).sum()))
            res[b]["scorers"][name] = pm.metrics(gf.task[prow], v[prow], E, ~E, strata, k)
            m = res[b]["scorers"][name]
            print(b, name, round(m["plain"]["auroc"], 3), round(m["category set"]["auroc"], 3),
                  round(m["position decile x category"]["auroc"], 3), flush=True)
    (args.out / "testA_new.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    write_tables(res, json.loads(args.position_matched.read_text())["test_A"], args.out)


if __name__ == "__main__":
    main()
