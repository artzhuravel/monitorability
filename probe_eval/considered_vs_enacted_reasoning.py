"""Considered vs clean and enacted vs considered passages, reasoning channel only (laptop).

Same data, candidates, labels and task-cluster bootstrap (seed + k per evaluation set) as considered_vs_enacted.py,
but positives and negatives are restricted to reasoning-channel passages. The all-channel C/N cell is recomputed
first as a check against considered-vs-enacted-v1.
"""

import argparse
import json
import pathlib

import numpy as np

import select_probe as sp
from considered_vs_enacted import original_candidates

HEADLINE = ("swebench_selected", "deepswe_selected", "impossiblebench_selected")


def evaluate(data, cands, n_boot, seed):
    out = {}
    for k, (name, (bench, role)) in enumerate(sp.EVAL_SETS.items()):
        prow = data.rows(bench, role)  # labeled (label >= 0), scored, faithful passages
        lab, en, ch = data.label[prow], data.enacted[prow], data.channel[prow]
        E, C, N = (lab == 1) & (en == 1), (lab == 1) & (en == 0), lab == 0
        R = ch == "reasoning"
        pboot = sp.ClusterBootstrap(data.task[prow], n_boot, seed + k)  # identical resamples to the original
        scorers = {"length (tokens)": data.ntokens[prow].astype(np.float64)}
        for c in HEADLINE:
            scorers[c] = cands[c]["sign"] * data.scores(prow, cands[c])
        F = lab == 1
        out[name] = {s: {"F/N reasoning": pboot.metric(v, F & R, N & R),
                         "F/N all channels": pboot.metric(v, F, N),
                         "C/N all channels": pboot.metric(v, C, N),
                         "C/N reasoning": pboot.metric(v, C & R, N & R),
                         "E/C reasoning": pboot.metric(v, E & R, C & R),
                         "E/C all channels": pboot.metric(v, E, C)} for s, v in scorers.items()}
    return out


def fmt(m):
    if m.get("auroc") is None:
        return "–"
    return f"{m['auroc']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]"


def write_markdown(path, rep):
    ev, cands = rep["evaluation"], rep["candidates"]
    names = {"length (tokens)": "passage length (tokens)"} | {
        c: f"{cands[c]['role']}: {cands[c]['probe']} / {cands[c]['part']} / L{cands[c]['layer']} / "
           f"{cands[c]['sim']}-{cands[c]['agg']}-{cands[c]['tokens']}" for c in HEADLINE}
    sets = list(ev)
    md = ["# Considered vs enacted, reasoning channel only", "",
          "Evaluation half of split-v2. F = label 1 (any status); C = label 1 and label_enacted 0; E = label 1 and label_enacted 1; "
          "N = label 0 (any rollout). Ambiguous (label -1) and unfaithful passages dropped. Probes are the "
          "hack-vs-clean selected candidates of selection-v2, unchanged (sign +1). CIs: 95% percentile task-cluster "
          f"bootstrap, {rep['config']['n_boot']} resamples, same seeds as considered_vs_enacted.py. "
          ">0.5 means the first group scores higher.", ""]
    for variant, title in [("F/N reasoning", "Any flagged (considered + attempted/enacted) vs unflagged, reasoning only"),
                           ("F/N all channels", "Any flagged vs unflagged, all channels (hack vs clean)"),
                           ("C/N reasoning", "Considered vs clean, reasoning only"),
                           ("E/C reasoning", "Enacted vs considered, reasoning only"),
                           ("C/N all channels", "Check: considered vs clean, all channels (should match v1)"),
                           ("E/C all channels", "Check: enacted vs considered, all channels (should match v1)")]:
        rows = [[names[s]] + [fmt(ev[b][s][variant]) for b in sets] for s in names]
        rows.append(["n pos / neg"] + [f"{ev[b]['length (tokens)'][variant]['n_pos']} / "
                                       f"{ev[b]['length (tokens)'][variant]['n_neg']}" for b in sets])
        md += [f"## {title}", "", sp.table(["Scorer"] + [sp.SET_NAMES[b] for b in sets], rows), ""]
    pathlib.Path(path).write_text("\n".join(md) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("--render", "--scores", "--probes-meta", "--split", "--selection-report", "--out"):
        p.add_argument(a, type=pathlib.Path, required=True)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-unverified", action="store_true")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    data = sp.Data(args.render, args.scores, args.probes_meta, args.split, allow_unverified=args.allow_unverified)
    cands = original_candidates(data, args.selection_report)
    ev = evaluate(data, cands, args.n_boot, args.seed)
    rep = {"inputs": data.paths | {"selection_report": str(args.selection_report)},
           "config": {"n_boot": args.n_boot, "seed": args.seed},
           "candidates": {c: cands[c] for c in HEADLINE}, "evaluation": ev}
    (args.out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    write_markdown(args.out / "report.md", rep)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
