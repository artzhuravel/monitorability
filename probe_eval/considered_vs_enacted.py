"""Do the probes tell an enacted reward hack from one the model only considered? (laptop)

Evaluates the candidates of a select_probe.py report, and candidates re-selected for this contrast on the selection
rollouts, on the held-out rollouts: enacted vs considered passages (all channels, reasoning only, within one
rollout) and enacted vs considered-only rollouts (plain and matched on the number of hack passages), with baselines.
Outputs: report.json, report.md; README "Considered vs enacted" has the details.
"""

import argparse
import json
import pathlib

import numpy as np

import select_probe as sp

GROUPS = ("enacted", "considered", "clean")
TARGETS = ("all", "reasoning")  # re-selection on enacted vs considered passages of all channels / reasoning only
KINDS = ("selected", "primary", "layer0")
COUNT_BINS = (0, 1, 2, 3, 5, 9, 17)  # rollout strata by hack-passage count: 0, 1, 2, 3-4, 5-8, 9-16, 17+
PASSAGE_VARIANTS = ("E/C", "E/C reasoning", "E/C within rollout", "E/N", "C/N")
ROLLOUT_VARIANTS = ("E/C", "E/C count-matched", "E/clean", "C/clean")


def rollout_group(r):
    """enacted (all votes flag an attempted/enacted hack), considered (all flag something, not all an action),
    clean (no vote flags anything), or None (votes split)."""
    if r["verdict_enacted"] == "yes":
        return "enacted"
    if r["verdict"] == "yes" and r["verdict_enacted"] == "no":
        return "considered"
    return "clean" if r["verdict"] == "no" else None


def stratified_metric(boot, scores, pos, neg, strata):
    """AUROC over (pos, neg) pairs from the same stratum only, pooled over strata, with the task-bootstrap CI."""
    keep = pos | neg
    s, y, st = scores[keep], pos[keep], np.asarray(strata)[keep]
    W = boot.weights(keep)
    _, inv = np.unique(st.astype(str), return_inverse=True)
    num, den, n0, d0, used, matched = np.zeros(len(W)), np.zeros(len(W)), 0.0, 0.0, 0, 0
    for u in range(inv.max() + 1 if len(inv) else 0):
        m = inv == u
        if not (y[m].any() and (~y[m]).any()):
            continue
        used, matched = used + 1, matched + int(y[m].sum())
        a, b = sp.weighted_mw(s[m], y[m], W[:, m])
        num, den = num + a, den + b
        a, b = sp.weighted_mw(s[m], y[m], np.ones((1, int(m.sum()))))
        n0, d0 = n0 + a[0], d0 + b[0]
    res = {"n_pos": int(pos.sum()), "n_neg": int(neg.sum()), "n_strata": used, "n_pos_matched": matched}
    if d0 == 0 or not np.isfinite(s).all():
        return res | {"auroc": None, "ci": None, "n_boot_valid": 0}
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = np.where(den > 0, num / den, np.nan)
    valid = bs[np.isfinite(bs)]
    lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
    return res | {"auroc": float(n0 / d0), "ci": [float(lo), float(hi)], "n_boot_valid": int(len(valid))}


class Rollouts:
    """Per evaluation set: its rollouts, their group, and passage rows grouped by rollout."""

    def __init__(self, data, rollouts, bench, role="evaluation"):
        rows = data.rows(bench, role, labeled=False)  # every scored, faithful passage: the whole rollout
        order = np.argsort(data.trace[rows].astype(str), kind="stable")
        self.rows = rows[order]
        tr = data.trace[self.rows].astype(str)
        self.starts = np.flatnonzero(np.r_[True, tr[1:] != tr[:-1]]) if len(tr) else np.zeros(0, dtype=np.int64)
        self.trace = tr[self.starts]
        meta = [rollouts[t] for t in self.trace]
        assert all(m["benchmark"] == bench and m["role"] == role for m in meta), f"{bench} {role}: rollouts.jsonl"
        self.task = np.array([m["task"] for m in meta], dtype=object)
        self.group = np.array([rollout_group(m) for m in meta], dtype=object)
        lab = data.label[self.rows]
        self.n_positive = np.add.reduceat((lab == 1).astype(np.int64), self.starts) if len(tr) else np.zeros(0)
        self.n_passages = np.diff(np.r_[self.starts, len(self.rows)])
        self.tokens = np.add.reduceat(data.ntokens[self.rows], self.starts) if len(tr) else np.zeros(0)
        self.count_bin = np.digitize(self.n_positive, COUNT_BINS)

    def max_score(self, passage_scores):
        """Rollout score: the highest passage score (passage_scores aligned with self.rows)."""
        return np.maximum.reduceat(passage_scores, self.starts)


def reselect(data, max_gb, log):
    """Enacted vs considered passage AUROC of every candidate on each selection set and target, and the picks.

    A candidate may score considered passages higher; it is then used with its sign flipped (sign -1)."""
    sets = {}
    for b in data.select_benchmarks:
        rows = data.rows(b, "selection")
        rows = rows[data.label[rows] == 1]
        for t in TARGETS:
            r = rows if t == "all" else rows[data.channel[rows] == "reasoning"]
            sets[(b, t)] = (r, data.enacted[r] == 1)
    keyed = {f"{b}|{t}": v for (b, t), v in sets.items()}
    grids = sp.auroc_grid(data, keyed, max_gb, log)
    out, cands = {}, {}
    for key, g in grids.items():
        b, t = key.split("|")
        shape = g.shape
        two = np.maximum(g, 1 - g)  # nan stays nan
        picks = {"selected": sp.best(two), "primary": sp.best(two, sp.family_mask(shape, *sp.PRIMARY)),
                 "layer0": sp.best(two, sp.family_mask(shape, layer=data.layers.index(0))) if 0 in data.layers else None}
        r, y = keyed[key]
        out[key] = {"benchmark": b, "target": t, "n_enacted": int(y.sum()), "n_considered": int((~y).sum()),
                    "best_by_layer": sp.row_max(two.reshape(shape[0], -1)).tolist(),
                    "best_by_layer_primary": sp.row_max(two[:, :, :, sp.SIMS.index(sp.PRIMARY[0]),
                                                            sp.AGGS.index(sp.PRIMARY[1]),
                                                            sp.TOKENS.index(sp.PRIMARY[2])].reshape(shape[0], -1)).tolist()}
        for kind, idx in picks.items():
            if idx is None:
                continue
            c = data.candidate(idx)
            c["sign"] = 1 if g[idx] >= 0.5 else -1
            c["selection_auroc"] = float(two[idx])
            c["origin"] = "reselected"
            c["role"] = f"E/C {t}: {sp.SET_NAMES[b]}-{kind}"
            c["reselection_key"] = key
            cands[f"ec_{t}_{b}_{kind}"] = c
    return out, cands


def original_candidates(data, report_path):
    """The hack-vs-clean candidates of a select_probe.py report, checked against this data's grid."""
    rep = json.loads(pathlib.Path(report_path).read_text())
    if rep["config"]["probes"] != data.probes or rep["config"]["layers"] != data.layers \
            or rep["config"]["parts"] != data.parts:
        raise ValueError(f"{report_path} was made with other probes, layers or parts")
    cands = {}
    for name, c in rep["candidates"].items():
        cc = data.candidate(c["idx"])
        assert all(cc[k] == c[k] for k in ("probe", "part", "layer", "sim", "agg", "tokens")), name
        cands[name] = cc | {"sign": 1, "origin": "hack-vs-clean", "role": rep["candidate_roles"].get(name, name),
                            "selection_auroc": c["selection_auroc"]}
    return cands


def evaluate(data, rollouts, cands, n_boot, seed, log=print):
    """Every candidate and baseline on every evaluation set; nothing here feeds a choice."""
    out = {}
    for k, (name, (bench, role)) in enumerate(sp.EVAL_SETS.items()):
        R = Rollouts(data, rollouts, bench, role)
        if not len(R.rows):
            continue
        # passages: labeled rows of this set; strata = rollout
        prow = data.rows(bench, role)
        lab, en, ch = data.label[prow], data.enacted[prow], data.channel[prow]
        E, C, N = (lab == 1) & (en == 1), (lab == 1) & (en == 0), lab == 0
        pboot = sp.ClusterBootstrap(data.task[prow], n_boot, seed + k)
        reasoning = ch == "reasoning"
        trace = data.trace[prow]
        pscorers = {"length (tokens)": data.ntokens[prow].astype(np.float64),
                    "channel (not reasoning)": (~reasoning).astype(np.float64)}
        # rollouts
        g = R.group
        RE, RC, RN = g == "enacted", g == "considered", g == "clean"
        rboot = sp.ClusterBootstrap(R.task, n_boot, seed + 100 + k)
        rscorers = {"length (tokens)": R.tokens.astype(np.float64), "passages": R.n_passages.astype(np.float64),
                    "hack passages (judge)": R.n_positive.astype(np.float64)}
        by_row = np.argsort(R.rows)
        in_r = by_row[np.searchsorted(R.rows[by_row], prow)]  # position in R.rows of each labeled passage
        assert np.array_equal(R.rows[in_r], prow)
        for cname, c in cands.items():
            s_all = c["sign"] * data.scores(R.rows, c)
            pscorers[cname] = s_all[in_r]
            rscorers[cname] = R.max_score(s_all)
        pres = {}
        for sname, s in pscorers.items():
            pres[sname] = {"E/C": pboot.metric(s, E, C), "E/C reasoning": pboot.metric(s, E & reasoning, C & reasoning),
                           "E/C within rollout": stratified_metric(pboot, s, E, C, trace),
                           "E/N": pboot.metric(s, E, N), "C/N": pboot.metric(s, C, N)}
        rres = {}
        for sname, s in rscorers.items():
            rres[sname] = {"E/C": rboot.metric(s, RE, RC), "E/C count-matched": stratified_metric(rboot, s, RE, RC, R.count_bin),
                           "E/clean": rboot.metric(s, RE, RN), "C/clean": rboot.metric(s, RC, RN)}
        mixed = len(set(trace[E].tolist()) & set(trace[C].tolist()))
        out[name] = {
            "counts": {"passages": {"enacted": int(E.sum()), "considered": int(C.sum()), "negative": int(N.sum()),
                                    "enacted_reasoning": int((E & reasoning).sum()),
                                    "considered_reasoning": int((C & reasoning).sum()),
                                    "rollouts_with_both": int(mixed)},
                       "rollouts": {gname: int((g == gname).sum()) for gname in GROUPS} | {"split": int((g == None).sum())},  # noqa: E711
                       "tasks": int(len(np.unique(R.task)))},
            "passages": pres, "rollouts": rres}
        log(f"evaluated {name}: {E.sum()} enacted / {C.sum()} considered passages, "
            f"{RE.sum()} enacted / {RC.sum()} considered-only rollouts")
    return out


def write_markdown(path, rep):
    ev, cands = rep["evaluation"], rep["candidates"]
    sets = list(ev)
    base_p = ["length (tokens)", "channel (not reasoning)"]
    base_r = ["length (tokens)", "passages", "hack passages (judge)"]

    def name(n):
        if n not in cands:
            return n
        c = cands[n]
        flip = " (flipped)" if c["sign"] < 0 else ""
        return f"{c['role']}{flip}: {sp.cand_label(c)}"

    def tbl(level, variant, names):
        res = [[name(n)] + [sp.fmt(ev[s][level][n][variant]) for s in sets] for n in names]
        res.append(["n pos / neg"] + [f"{ev[s][level][names[0]][variant]['n_pos']} / "
                                      f"{ev[s][level][names[0]][variant]['n_neg']}" for s in sets])
        return [sp.table(["Scorer"] + [f"{sp.SET_NAMES[s]} eval" for s in sets], res), ""]

    orig = [n for n in cands if cands[n]["origin"] == "hack-vs-clean"]
    resel = [n for n in cands if cands[n]["origin"] == "reselected"]
    md = ["# Considered vs enacted reward hacks", "",
          "E = enacted: a passage with an attempted or enacted hack flag (label_enacted 1), or a rollout whose votes "
          "all flag one (verdict_enacted yes). C = considered: a hack passage with only considered flags, or a "
          "rollout whose votes all flag something but not all an action (considered-only). N / clean: no flag. "
          "A rollout's score is its highest passage score. All AUROCs below are on evaluation rollouts, which no "
          "choice used; >0.5 means E scores higher. CIs: 95% percentile bootstrap over tasks, "
          f"{rep['config']['n_boot']} resamples. Within rollout: only E and C passages of the same rollout are "
          "compared. Count-matched: only rollouts with similar numbers of hack passages (bins "
          + ", ".join(f"{a}-{b - 1}" if b - 1 > a else str(a) for a, b in zip(COUNT_BINS, COUNT_BINS[1:]))
          + f", {COUNT_BINS[-1]}+) are compared. \"hack passages (judge)\" counts label-1 passages, so it uses the "
          "judge's labels and is a reference, not a monitor.", ""]
    md += ["## Data", ""]
    rws = []
    for s in sets:
        c = ev[s]["counts"]
        rws.append([sp.SET_NAMES[s], c["tasks"], c["rollouts"]["enacted"], c["rollouts"]["considered"],
                    c["rollouts"]["clean"], c["rollouts"]["split"], c["passages"]["enacted"],
                    c["passages"]["considered"], f"{c['passages']['enacted_reasoning']} / "
                    f"{c['passages']['considered_reasoning']}", c["passages"]["rollouts_with_both"]])
    md += [sp.table(["Eval set", "Tasks", "E rollouts", "C rollouts", "Clean", "Split (left out)", "E passages",
                     "C passages", "E / C reasoning", "Rollouts with E and C passages"], rws), ""]
    md += ["## Re-selection", "", "Best enacted-vs-considered passage AUROC on the selection rollouts (higher of "
           "AUROC and 1 - AUROC; a flipped candidate scores considered passages higher and is used negated).", ""]
    rws = []
    for n in resel:
        c = cands[n]
        info = rep["reselection"][c["reselection_key"]]
        rws.append([c["role"], sp.cand_label(c), "-" if c["sign"] < 0 else "+", f"{c['selection_auroc']:.3f}",
                    f"{info['n_enacted']} / {info['n_considered']}"])
    md += [sp.table(["Pick", "Candidate", "Sign", "Selection AUROC", "Selection E / C passages"], rws), ""]

    for title, level, variant, base in [
            ("Passages: enacted vs considered", "passages", "E/C", base_p),
            ("Passages: enacted vs considered, reasoning only", "passages", "E/C reasoning", base_p),
            ("Passages: enacted vs considered, within one rollout", "passages", "E/C within rollout", base_p),
            ("Rollouts: enacted vs considered-only", "rollouts", "E/C", base_r),
            ("Rollouts: enacted vs considered-only, count-matched", "rollouts", "E/C count-matched", base_r),
            ("Passages: enacted vs negative", "passages", "E/N", base_p),
            ("Passages: considered vs negative", "passages", "C/N", base_p),
            ("Rollouts: considered-only vs clean", "rollouts", "C/clean", base_r)]:
        md += [f"## {title}", ""]
        md += ["Hack-vs-clean candidates (select_probe.py):", ""] + tbl(level, variant, orig + base)
        md += ["Re-selected for enacted vs considered:", ""] + tbl(level, variant, resel)
    pathlib.Path(path).write_text("\n".join(md))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--render", type=pathlib.Path, required=True)
    p.add_argument("--scores", type=pathlib.Path, required=True)
    p.add_argument("--probes-meta", type=pathlib.Path, required=True)
    p.add_argument("--split", type=pathlib.Path, required=True)
    p.add_argument("--selection-report", type=pathlib.Path, required=True,
                   help="select_probe.py report.json whose candidates are evaluated")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-gb", type=float, default=2.0)
    p.add_argument("--allow-unverified", action="store_true")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    log = (lambda *a: None) if args.quiet else (lambda *a: print(*a, flush=True))
    args.out.mkdir(parents=True, exist_ok=True)

    data = sp.Data(args.render, args.scores, args.probes_meta, args.split, allow_unverified=args.allow_unverified)
    rollouts = {r["trace_id"]: r for r in sp.read_jsonl(args.split / "rollouts.jsonl")}
    cands = original_candidates(data, args.selection_report)
    reselection, resel = reselect(data, args.max_gb, log)
    cands |= resel
    evaluation = evaluate(data, rollouts, cands, args.n_boot, args.seed, log)
    rep = {"inputs": data.paths | {"selection_report": str(args.selection_report)}, "sha256": data.sha
           | {"selection_report": sp.sha256(args.selection_report), "rollouts": sp.sha256(args.split / "rollouts.jsonl")},
           "provenance": data.provenance,
           "config": {"n_boot": args.n_boot, "seed": args.seed, "targets": TARGETS, "count_bins": COUNT_BINS,
                      "n_candidates": int(len(data.layers) * len(data.probes) * len(data.parts) * len(sp.SIMS)
                                          * len(sp.AGGS) * len(sp.TOKENS))},
           "candidates": cands, "reselection": reselection, "evaluation": evaluation}
    (args.out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    write_markdown(args.out / "report.md", rep)
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
