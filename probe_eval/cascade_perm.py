"""Selection-corrected permutation test of cascade.py's end-of-reasoning results (units.npz from cascade.py --dump).

Under the null that a rollout's outcome is unrelated to its passages' scores, the hack labels are exchangeable across
rollouts. Each permutation shuffles them across whole rollouts (all passages of a rollout move together), recomputes
every scorer's AUROC and keeps the largest |AUROC - 0.5| over the whole family of scorers. A scorer's family-wise p is
the share of permutations whose largest deviation reaches its own, which corrects for having picked it from the family.

    python cascade_perm.py --units units.npz --set 'swebench | oracle gate ...' --out DIR [--n-perm 10000]

Statistics: plain AUROC and position x rollout-length matched AUROC (position decile x rollout-length tercile, as
cascade.py). Two-sided. The family is every scorer in the set except position (a stratifier) and its own column names
starting with "_".
"""

import argparse
import json
import pathlib

import numpy as np

EXCLUDE = ("position in rollout",)


def rankdata(x):
    """Average ranks (1-based), ties sharing their mean rank."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    first = np.r_[True, xs[1:] != xs[:-1]]
    gid = np.cumsum(first) - 1
    start = np.flatnonzero(first)
    end = np.r_[start[1:], len(x)]
    avg = (start + end + 1) / 2.0  # mean of 1-based ranks start+1 .. end
    r = np.empty(len(x))
    r[order] = avg[gid]
    return r


def bins(x, k):
    edges = np.quantile(x, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, x, side="right")


class Matched:
    """AUROC over (positive, negative) pairs of the same stratum only, for many label vectors at once."""

    def __init__(self, scores, strata):
        _, self.st = np.unique(strata, return_inverse=True)
        self.ns = self.st.max() + 1
        self.R = np.empty_like(scores)  # within-stratum average ranks, (units, scorers)
        for u in range(self.ns):
            m = self.st == u
            self.R[m] = np.apply_along_axis(rankdata, 0, scores[m])

    def auroc(self, pos):
        """pos: (units,) bool -> (scorers,) AUROC."""
        n1 = np.bincount(self.st, weights=pos, minlength=self.ns)
        n = np.bincount(self.st, minlength=self.ns)
        rs = np.stack([np.bincount(self.st, weights=self.R[:, k] * pos, minlength=self.ns)
                       for k in range(self.R.shape[1])], 1)
        u = (rs - (n1 * (n1 + 1) / 2)[:, None]).sum(0)
        d = (n1 * (n - n1)).sum()
        return u / d if d else np.full(self.R.shape[1], np.nan)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--units", type=pathlib.Path, required=True)
    p.add_argument("--set", required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    z = np.load(a.units, allow_pickle=True)
    pre = f"{a.set}||"
    cols = {k[len(pre):]: z[k] for k in z.files if k.startswith(pre)}
    if not cols:
        raise SystemExit(f"no set {a.set!r}; sets: {sorted({k.split('||')[0] for k in z.files})}")
    y = cols["_y"].astype(bool)
    trace = cols["_trace"].astype(str)
    names = [n for n in cols if not n.startswith("_") and n not in EXCLUDE]
    S = np.stack([cols[n].astype(np.float64) for n in names], 1)
    ok = np.isfinite(S).all(0)
    names, S = [n for n, o in zip(names, ok) if o], S[:, ok]
    strata = {"plain": np.zeros(len(y), dtype=int),
              "position x rollout-length matched": bins(cols["_position"], 10) * 10 + bins(cols["_roll_len"], 3)}

    traces, inv = np.unique(trace, return_inverse=True)
    lab = np.zeros(len(traces), dtype=bool)
    lab[inv[y]] = True
    if not (lab[inv] == y).all():
        raise SystemExit("labels vary within a rollout")
    rng = np.random.default_rng(a.seed)
    perms = [lab[inv]] + [rng.permutation(lab)[inv] for _ in range(a.n_perm)]

    out = {"set": a.set, "n_pos": int(y.sum()), "n_neg": int((~y).sum()), "rollouts_pos": int(lab.sum()),
           "rollouts_neg": int((~lab).sum()), "n_perm": a.n_perm, "family_size": len(names), "stats": {}}
    for sname, st in strata.items():
        m = Matched(S, st)
        A = np.stack([m.auroc(q) for q in perms])  # (1 + n_perm, scorers)
        dev = np.abs(A - 0.5)
        obs, null = dev[0], dev[1:]
        fam_max = null.max(1)
        res = {}
        for k, n in enumerate(names):
            res[n] = {"auroc": float(A[0, k]),
                      "p_uncorrected": float((1 + (null[:, k] >= obs[k] - 1e-12).sum()) / (1 + a.n_perm)),
                      "p_familywise": float((1 + (fam_max >= obs[k] - 1e-12).sum()) / (1 + a.n_perm))}
        out["stats"][sname] = {"familywise_95th_deviation": float(np.quantile(fam_max, 0.95)), "scorers": res}

    a.out.mkdir(parents=True, exist_ok=True)
    tag = a.set.split(" |")[0]
    (a.out / f"perm_{tag}.json").write_text(json.dumps(out, indent=1) + "\n")
    lines = [f"# Permutation test: {a.set}", "",
             f"{out['n_pos']} positive / {out['n_neg']} negative passages ({out['rollouts_pos']} / "
             f"{out['rollouts_neg']} rollouts); {a.n_perm} rollout-level label permutations; family of "
             f"{len(names)} scorers.", ""]
    for sname, r in out["stats"].items():
        lines += [f"## {sname} (family-wise 95% threshold: AUROC outside 0.5 +/- "
                  f"{r['familywise_95th_deviation']:.3f})", "", "| Scorer | AUROC | p (this scorer) | p (family-wise) |",
                  "|---|---|---|---|"]
        for n, v in sorted(r["scorers"].items(), key=lambda kv: kv[1]["p_familywise"]):
            lines.append(f"| {n} | {v['auroc']:.3f} | {v['p_uncorrected']:.4f} | {v['p_familywise']:.4f} |")
        lines.append("")
    (a.out / f"perm_{tag}.md").write_text("\n".join(lines))
    print("\n".join(lines[:4] + [l for l in lines if "salience probe" in l or l.startswith("##")]))


if __name__ == "__main__":
    main()
