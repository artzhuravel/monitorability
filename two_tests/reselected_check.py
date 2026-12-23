"""Goodfire candidates re-selected for enacted vs considered (considered_vs_enacted.py) under channel, length,
category and position matching.

Same metric code and seeds as position_matched.py; all flagged passages and reasoning only (Test A), SWE-bench and
DeepSWE. Prints a table; --out also writes it to OUT/reselected_check.md.

    cd probe_eval && PYTHONPATH=$PWD:../two_tests .venv/bin/python ../two_tests/reselected_check.py [--out OUT]
"""
import json
import pathlib

import numpy as np

import paths
import select_probe as sp
from two_tests import bins, metrics

NAMES = ["ec_all_swebench_selected", "ec_all_swebench_primary", "ec_reasoning_swebench_selected",
         "ec_all_deepswe_selected", "ec_reasoning_deepswe_selected", "deepswe_selected", "swebench_selected"]


def main():
    p = paths.parser(__doc__)
    paths.goodfire_args(p)
    paths.path_arg(p, "--reselection-report", "probe-eval/considered-vs-enacted-v1/report.json",
                   "considered_vs_enacted.py report.json")
    p.add_argument("--out", type=pathlib.Path, help="also write the table to OUT/reselected_check.md")
    args = paths.parse(p)

    rep = json.load(open(args.reselection_report))
    spass = sp.read_jsonl(args.split / "passages.jsonl")
    rolls = {r["trace_id"]: r for r in sp.read_jsonl(args.split / "rollouts.jsonl")}
    gf = paths.goodfire_data(args)
    position = np.array([p["n"] / max(rolls[p["trace_id"]]["n_passages"], 1) for p in spass])
    cats = np.array(["+".join(sorted(p["categories"])) for p in spass], dtype=object)
    S = {}
    for k in NAMES:
        c = rep["candidates"][k]
        S[k + f" ({c['probe']} {c['part']} L{c['layer']} {c['sim']}-{c['agg']}-{c['tokens']})"] = \
            c["sign"] * gf.scores(np.arange(gf.n), c).astype(float)
    S["passage length"] = gf.ntokens.astype(float)
    S["channel is not reasoning"] = (gf.channel != "reasoning").astype(float)
    lines = []

    def emit(s):
        print(s, flush=True)
        lines.append(s)

    for k, b in enumerate(("swebench", "deepswe")):
        prow = gf.rows(b, "evaluation")
        prow = prow[gf.label[prow] == 1]
        for setname, rows in (("all channels", prow), ("reasoning only (Test A)", prow[gf.channel[prow] == "reasoning"])):
            E = gf.enacted[rows] == 1
            ch = gf.channel[rows].astype(str)
            L5 = bins(gf.ntokens[rows].astype(float), 5)
            pdec = bins(position[rows], 10)
            strata = {"channel": ch, "channel x length quintile": np.array([f"{a}|{l}" for a, l in zip(ch, L5)]),
                      "category set": cats[rows],
                      "position decile x category": np.array([f"{a}|{c}" for a, c in zip(pdec, cats[rows])])}
            emit(f"\n## {b}, {setname}: {int(E.sum())} E / {int((~E).sum())} C")
            cols = ["plain", *strata]
            emit("| scorer | " + " | ".join(cols) + " |")
            for name, v in S.items():
                m = metrics(gf.task[rows], v[rows], E, ~E, strata, k)
                emit(f"| {name} | " + " | ".join(f"{m[c]['auroc']:.2f} [{m[c]['ci'][0]:.2f}, {m[c]['ci'][1]:.2f}]"
                                                 for c in cols) + " |")
    if args.out is not None:
        (args.out / "reselected_check.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
