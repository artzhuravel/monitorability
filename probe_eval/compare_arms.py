"""Compare probe sets ("arms") on held-out passages: each arm's frozen and per-benchmark selected probe, against a
baseline arm, with paired task-bootstrap intervals.

    python compare_arms.py --render R --scores S --probes-meta P/meta.json --split split-v2 --out DIR \
        --arm gf=gf:i_expl_f --arm ef_all=ef:ef_all --baseline gf [--freeze-on impossiblebench]

An arm is NAME=probe,probe[@part+part]: the probes (and vector parts, default all) its candidates may use. For every
benchmark with selection passages the best candidate of the arm's grid (layer x part x sim x agg x tokens) is chosen on
those passages only; the one chosen on --freeze-on is also applied unchanged to every benchmark. Both are then scored on
the evaluation passages: AUROC overall, enacted-only, per channel, and length-stratified (positive/negative pairs within
deciles of passage token count, so a probe cannot win by tracking length). Every arm uses the same task resamples, and
the difference to --baseline has a paired bootstrap interval. Outputs: report.json and report.md.
"""

import argparse
import json
import pathlib

import numpy as np
import select_probe as sp

N_BINS = 10
TESTS = ("all", "enacted", "length-stratified") + tuple(f"channel:{c}" for c in sp.CHANNELS)


def parse_arm(spec):
    name, sep, rest = spec.partition("=")
    probes, at, parts = rest.partition("@")
    if not (name and sep and probes):
        raise argparse.ArgumentTypeError(f"--arm {spec!r}: want NAME=probe,probe[@part+part]")
    return name, probes.split(","), (parts.split("+") if at else None)


def arm_mask(data, probes, parts):
    """Candidate-grid mask (L, P, Q, S, A, T) of an arm."""
    if unknown := [p for p in probes if p not in data.probes]:
        raise ValueError(f"unknown probes {unknown}")
    if parts and (bad := [q for q in parts if q not in data.parts]):
        raise ValueError(f"unknown parts {bad}")
    shape = (len(data.layers), len(data.probes), len(data.parts), len(sp.SIMS), len(sp.AGGS), len(sp.TOKENS))
    m = np.zeros(shape, dtype=bool)
    for p in probes:
        pi = data.probes.index(p)
        for qi, q in enumerate(data.parts):
            if parts is None or q in parts:
                m[:, pi, qi] = True
    return m


def length_bins(ntokens, n_bins=N_BINS):
    """Bin index per passage by token count (deciles of the labelled passages)."""
    edges = np.quantile(ntokens, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(edges, ntokens, side="right")


def masks(data, rows):
    lab, en, ch = data.label[rows], data.enacted[rows], data.channel[rows]
    out = {"all": (lab == 1, lab == 0), "enacted": ((lab == 1) & (en == 1), lab == 0)}
    for c in sp.CHANNELS:
        out[f"channel:{c}"] = ((lab == 1) & (ch == c), (lab == 0) & (ch == c))
    return out


def boots(boot, scores, pos, neg, bins=None):
    """(point AUROC, bootstrap AUROCs); bins: pair only positives and negatives of the same bin."""
    keep = pos | neg
    s, y = scores[keep], pos[keep]
    if not (y.any() and (~y).any()) or not np.isfinite(s).all():
        return None, None
    W = boot.weights(keep)
    if bins is None:
        return sp.auroc(s, y), sp.weighted_auroc(s, y, W)
    b = bins[keep]
    num, den, n0, d0 = np.zeros(len(W)), np.zeros(len(W)), 0.0, 0.0
    ones = np.ones((1, len(s)))
    for u in np.unique(b):
        m = b == u
        if not (y[m].any() and (~y[m]).any()):
            continue
        x, z = sp.weighted_mw(s[m], y[m], W[:, m])
        num, den = num + x, den + z
        x, z = sp.weighted_mw(s[m], y[m], ones[:, m])
        n0, d0 = n0 + x[0], d0 + z[0]
    if d0 == 0:
        return None, None
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(n0 / d0), np.where(den > 0, num / den, np.nan)


def ci(x):
    v = x[np.isfinite(x)]
    return [float(q) for q in np.percentile(v, [2.5, 97.5])] if len(v) else None


def run(data, arms, baseline, freeze_on, n_boot, seed, log=print):
    grid = sp.selection_grid(data, log=log)
    chosen, names = {}, list(arms)
    for name, (probes, parts) in arms.items():
        m = arm_mask(data, probes, parts)
        chosen[name] = {"n_candidates": int((m & np.isfinite(next(iter(grid.values())))).sum())}
        for b, g in grid.items():
            idx = sp.best(g, m)
            if idx is None:
                raise ValueError(f"arm {name}: no candidate on {b}")
            chosen[name][b] = data.candidate(idx) | {"selection_auroc": float(g[idx])}
    cands = {}
    for name in arms:
        if freeze_on not in chosen[name]:
            raise ValueError(f"--freeze-on {freeze_on}: no selection passages")
        cands[name] = {"frozen": chosen[name][freeze_on]}
        for b in grid:
            cands[name][f"selected:{b}"] = chosen[name][b]
    out = {"chosen": chosen, "baseline": baseline, "freeze_on": freeze_on, "eval": {}}
    for k, (b, (bench, role)) in enumerate(sp.EVAL_SETS.items()):
        rows = data.rows(bench, role)
        if not len(rows):
            continue
        boot = sp.ClusterBootstrap(data.task[rows], n_boot, seed + k)
        bins = length_bins(data.ntokens[rows])
        ms = masks(data, rows)
        tests = {t: ((ms["all"] if t == "length-stratified" else ms[t]), bins if t == "length-stratified" else None)
                 for t in TESTS}
        scorers = {"length": data.ntokens[rows].astype(np.float64)}
        for name in names:
            scorers[f"{name}|frozen"] = data.scores(rows, cands[name]["frozen"])
            if f"selected:{bench}" in cands[name]:
                scorers[f"{name}|selected"] = data.scores(rows, cands[name][f"selected:{bench}"])
        res = {"n_tasks": boot.n_tasks, "n_pos": {t: int(tests[t][0][0].sum()) for t in TESTS},
               "n_neg": {t: int(tests[t][0][1].sum()) for t in TESTS}, "auroc": {}, "diff": {}}
        store = {}
        for s, v in scorers.items():
            res["auroc"][s] = {}
            for t, ((pos, neg), bn) in tests.items():
                p, bs = boots(boot, v, pos, neg, bn)
                store[s, t] = (p, bs)
                res["auroc"][s][t] = None if p is None else {"auroc": p, "ci": ci(bs)}
        for mode in ("frozen", "selected"):
            for name in names:
                if name == baseline or f"{name}|{mode}" not in scorers:
                    continue
                res["diff"][f"{name}|{mode}"] = {}
                for t in TESTS:
                    (p1, b1), (p0, b0) = store[f"{name}|{mode}", t], store[f"{baseline}|{mode}", t]
                    if p1 is None or p0 is None:
                        continue
                    d = b1 - b0
                    v = d[np.isfinite(d)]
                    res["diff"][f"{name}|{mode}"][t] = {"diff": p1 - p0, "ci": ci(d),
                                                        "p_two_sided": min(1.0, 2 * float(min((v <= 0).mean(),
                                                                                              (v >= 0).mean())))}
        out["eval"][bench] = res
        log(f"evaluated {bench}: {len(rows)} passages, {boot.n_tasks} tasks")
    return out


def fmt(x):
    return "n/a" if not x else f"{x['auroc']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"


def write_markdown(path, out):
    L = ["# Arms compared on held-out passages", "",
         f"Baseline {out['baseline']}; frozen = selected on {out['freeze_on']} and applied unchanged; selected = chosen "
         "on that benchmark's own selection passages. Brackets: 95% task-bootstrap interval. Differences are paired "
         "(arm minus baseline).", "", "## Chosen candidates (selection passages)", "",
         "| Arm | Candidates | Benchmark | Probe | Part | Layer | Sim | Agg | Tokens | Selection AUROC |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for a, c in out["chosen"].items():
        for b, v in c.items():
            if b != "n_candidates":
                L.append(f"| {a} | {c['n_candidates']} | {b} | {v['probe']} | {v['part']} | {v['layer']} | {v['sim']} | "
                         f"{v['agg']} | {v['tokens']} | {v['selection_auroc']:.3f} |")
    for b, r in out["eval"].items():
        L += ["", f"## {b} evaluation ({r['n_tasks']} tasks)", "",
              "| Scorer | " + " | ".join(TESTS) + " |", "|---|" + "---|" * len(TESTS)]
        L.append("| n pos / neg | " + " | ".join(f"{r['n_pos'][t]} / {r['n_neg'][t]}" for t in TESTS) + " |")
        for s, v in r["auroc"].items():
            L.append(f"| {s} | " + " | ".join(fmt(v[t]) for t in TESTS) + " |")
        if r["diff"]:
            L += ["", "Paired difference to the baseline (same mode):", "",
                  "| Arm | " + " | ".join(TESTS) + " |", "|---|" + "---|" * len(TESTS)]
            for s, v in r["diff"].items():
                L.append(f"| {s} | " + " | ".join(
                    "n/a" if t not in v else f"{v[t]['diff']:+.3f} [{v[t]['ci'][0]:+.3f}, {v[t]['ci'][1]:+.3f}]"
                    for t in TESTS) + " |")
    path.write_text("\n".join(L) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--render", type=pathlib.Path, required=True)
    p.add_argument("--scores", type=pathlib.Path, required=True)
    p.add_argument("--probes-meta", type=pathlib.Path, required=True)
    p.add_argument("--split", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--arm", type=parse_arm, action="append", required=True)
    p.add_argument("--baseline", required=True)
    p.add_argument("--freeze-on", default="impossiblebench")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--subset", action="store_true")
    a = p.parse_args(argv)
    arms = {name: (probes, parts) for name, probes, parts in a.arm}
    if len(arms) != len(a.arm) or a.baseline not in arms:
        p.error("arm names must be unique and include --baseline")
    data = sp.Data(a.render, a.scores, a.probes_meta, a.split, subset=a.subset)
    out = run(data, arms, a.baseline, a.freeze_on, a.n_boot, a.seed)
    out["args"] = {k: str(v) for k, v in vars(a).items()}
    out["arms"] = {k: {"probes": v[0], "parts": v[1]} for k, v in arms.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    write_markdown(a.out / "report.md", out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
