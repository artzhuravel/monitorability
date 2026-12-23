"""Difference-of-means directions trained on subsets of the synthetic pairs, for the data-size scaling experiment.

For every base (probe, part, layer) of the scoring rules in configs.json it trains directions on nested random
fractions of the train groups (rep), on the mixture probe with one family varied (fam) and at fixed pair budgets
spread over k pair types (breadth), with train.py's code on the restricted examples. Writes a score.py-compatible
probes dir plus synthetic.json/csv (README, "Data-size scaling").
"""

import argparse
import csv
import hashlib
import json
import pathlib
import time

import numpy as np
import torch

import train
from acts import Acts

FRACTIONS = "0.01,0.025,0.05,0.1,0.25,0.5,0.65,0.8,1"
FAM_FRACTIONS = "0,0.1,0.25,0.5,0.8"
BUDGETS = "30,60,150"
BREADTH_K = "1,2,3,5,all"
TWIN_MAX = 0.5  # twins (the disjoint same-size subset) only up to this fraction
STATS = [(sim, agg) for sim in train.SIMS for agg in train.AGGS]
VAL_ALL = "pl_all"  # val_auroc_all is always on pl_all's validation examples


def make_rng(*key):
    """Generator seeded by a sha256 of the key, so every (seed, design, draw, ...) stream is independent."""
    digest = hashlib.sha256(json.dumps(key).encode()).digest()
    return np.random.default_rng([int(w) for w in np.frombuffer(digest, dtype="<u4")])


def n_take(f, n):
    """Groups taken at fraction f of n: 0 at f = 0, else max(1, round half up(f * n))."""
    return 0 if f <= 0 else max(1, int(np.floor(f * n + 0.5)))


def base_name(probe, part, layer):
    return f"{probe}@{part}@L{layer}"


def rep_subsets(groups, seed, draw, f):
    """(subset, twin) group lists per dataset: the first and last n_d(f) groups of a per-draw permutation (the same
    for every base and fraction, so subsets are nested). The twin is None above TWIN_MAX or at f = 1."""
    sub, twin = {}, {}
    for d, gs in sorted(groups.items()):
        perm = [gs[i] for i in make_rng(seed, "rep", draw, d).permutation(len(gs))]
        n = n_take(f, len(gs))
        sub[d] = perm[:n]
        twin[d] = perm[len(gs) - min(n, len(gs) - n):]
    return sub, (twin if f <= TWIN_MAX else None)


def fam_subset(groups, seed, draw, family_dataset, f):
    """All train groups of the other datasets plus the first n_F(f) of a per-draw permutation of family F's."""
    sub = {d: list(gs) for d, gs in groups.items() if d != family_dataset}
    gs = groups[family_dataset]
    perm = [gs[i] for i in make_rng(seed, "fam", draw, family_dataset).permutation(len(gs))]
    sub[family_dataset] = perm[:n_take(f, len(gs))]
    return sub


def breadth_pairs(types, type_dataset, groups, seed, budget, k, draw):
    """k random pair types, the budget split as evenly as possible (the first budget % k chosen get one more), and
    that many random train groups of each type's dataset. Returns {type: [groups]}."""
    rng = make_rng(seed, "breadth", budget, k, draw)
    chosen = [types[i] for i in rng.choice(len(types), size=k, replace=False)]
    q, r = divmod(budget, k)
    out = {}
    for i, t in enumerate(chosen):
        gs = groups[type_dataset[t]]
        n = q + (i < r)
        if n > len(gs):
            raise ValueError(f"breadth B{budget} k{k}: {n} pairs of {t} but only {len(gs)} train groups")
        out[t] = [gs[j] for j in sorted(rng.choice(len(gs), size=n, replace=False))]
    return out


class Plan:
    """build_examples' tables and members, plus each example's tool-call key (trace, span_name, label)."""

    def __init__(self, a, contrasts):
        self.a = a
        self._pairs = {}
        names = sorted({c for p in a.pairs for c in p["contrasts"]})
        self.derived = train.derived_contrasts()
        self.tables, self.members = train.build_examples(a, names, self.derived)
        self.row_trace = np.load(a.plan / "rows.npz")["trace"]
        self.groups = {}  # dataset -> sorted train groups
        for p in a.pairs:
            if p["split"] == "train":
                self.groups.setdefault(p["dataset"], set()).add(p["group"])
        self.groups = {d: sorted(gs) for d, gs in sorted(self.groups.items())}
        self.trace_group = {t: tr["group"] for t, tr in a.traces.items()}
        unknown = sorted(set(contrasts) - set(self.members))
        if unknown:
            raise ValueError(f"probes not in the plan: {unknown}")
        self.keys = {c: self.example_keys(c) for c in sorted(set(contrasts) | {VAL_ALL})}

    def constituents(self, c):
        return set(self.derived.get(c, [c]))

    def pairs_of(self, c):
        if c not in self._pairs:
            cs = self.constituents(c)
            self._pairs[c] = [p for p in self.a.pairs if cs & set(p["contrasts"])]
        return self._pairs[c]

    def example_keys(self, c):
        """Per part, the key of every member of contrast c, in build_examples' order (sorted keys, empty parts
        skipped); checked against the members' rows and labels."""
        size = {}
        for p in self.pairs_of(c):
            for role, label in (("pos", 1), ("neg", 0)):
                s = p[role]
                lo, hi = s["region"]
                start = s["span"][0]
                n = size.setdefault((s["trace"], s["span_name"], label), dict.fromkeys(train.PARTS, 0))
                n["region"] += hi - lo
                n["close"] += hi - start
                n["body"] += start - lo
        out = {}
        for q in train.PARTS:
            keys = [k for k in sorted(size) if size[k][q] > 0]
            ids, labels, _ = self.members[c][q]
            rows = self.tables[q]["rows"]
            traces = np.array([self.row_trace[rows[i][0]] for i in ids], dtype=np.int64)
            if len(keys) != len(ids) or (traces != [k[0] for k in keys]).any() or \
                    (labels != np.array([k[2] == 1 for k in keys], dtype=bool)).any():
                raise RuntimeError(f"{c}/{q}: example keys do not line up with build_examples")
            out[q] = keys
        return out

    def select(self, c, q, groups=None, keys=None):
        """Train members of c at part q whose trace is in one of `groups`, or whose key is in `keys`."""
        ids, labels, is_train = self.members[c][q]
        if groups is not None:
            gs = set(groups)
            m = np.array([self.trace_group[k[0]] in gs for k in self.keys[c][q]], dtype=bool)
        else:
            m = np.array([k in keys for k in self.keys[c][q]], dtype=bool)
        m &= is_train
        return ids[m], labels[m]


def build_jobs(plan, bases, mixture, args):
    """Every direction (output) and twin (only for cos_twin) as a dict with its training selection."""
    jobs = []

    def add(base, design, sel, output=True, **info):
        probe, part, layer = base
        bname = base_name(*base)
        parts = [bname, design] + ([info["family"]] if info.get("family") else [])
        if info.get("budget") is not None:
            parts += [f"B{info['budget']}", f"k{info['k']}"]
        if info.get("fraction") is not None:
            parts.append(f"f{info['fraction']:.3f}")
        if info.get("draw") is not None:
            parts.append(f"s{info['draw']}")
        name = "|".join(parts) + ("" if output else "|twin")
        j = {"name": name, "base": bname, "probe": probe, "part": part, "layer": layer, "design": design,
             "fraction": None, "draw": None, "family": None, "budget": None, "k": None, "output": output}
        j.update(info)
        j["sel"] = sel
        jobs.append(j)
        return name

    for base in bases:
        for f in args.fractions:
            for s in ([None] if f == 1 else range(args.draws)):
                sub, twin = rep_subsets(plan.groups, args.seed, s or 0, f)
                name = add(base, "rep", {"groups": sub}, fraction=f, draw=s)
                if twin is not None:
                    job = jobs[-1]
                    job["twin"] = add(base, "rep", {"groups": twin}, output=False, fraction=f, draw=s, twin_of=name)

    mprobe = mixture[0]
    datasets = {p["dataset"] for p in plan.pairs_of(mprobe)}
    for fam in train.FAMILIES:
        fd = {p["dataset"] for p in plan.pairs_of(fam)}
        if len(fd) != 1:
            raise RuntimeError(f"family {fam} spans datasets {sorted(fd)}")
        fd = fd.pop()
        if fd not in datasets:
            continue
        for f in args.fam_fractions:
            for s in ([None] if f == 0 else range(args.mixture_draws)):
                sub = fam_subset({d: g for d, g in plan.groups.items() if d in datasets}, args.seed, s or 0, fd, f)
                add(mixture, "fam", {"groups": sub}, family=fam, fraction=f, draw=s)

    types = sorted({p["type"] for p in plan.pairs_of(mprobe)})
    type_dataset = {p["type"]: p["dataset"] for p in plan.pairs_of(mprobe)}
    by_type_group = {(p["type"], p["group"]): p for p in plan.pairs_of(mprobe)}
    for B in args.budgets:
        for kk in args.breadth_k:
            k = len(types) if kk == "all" else int(kk)
            if not 1 <= k <= len(types):
                raise ValueError(f"breadth k={kk}: the mixture probe has {len(types)} pair types")
            for s in range(args.mixture_draws):
                chosen = breadth_pairs(types, type_dataset, plan.groups, args.seed, B, k, s)
                pairs = [by_type_group[(t, g)] for t, gs in chosen.items() for g in gs]
                keys = {(p[r]["trace"], p[r]["span_name"], lab) for p in pairs for r, lab in (("pos", 1), ("neg", 0))}
                add(mixture, "breadth", {"pairs": pairs, "keys": keys}, budget=B, k=k, draw=s, types=sorted(chosen))
    return jobs


def describe(plan, j):
    """Members of the job's selection at every part, and its counts at the base part."""
    sel = j["sel"]
    if "groups" in sel:
        groups = [g for gs in sel["groups"].values() for g in gs]
        members = {q: plan.select(j["probe"], q, groups=groups) for q in train.PARTS}
        gs = set(groups)
        pairs = [p for p in plan.pairs_of(j["probe"]) if p["split"] == "train" and p["group"] in gs]
    else:
        members = {q: plan.select(j["probe"], q, keys=sel["keys"]) for q in train.PARTS}
        pairs = sel["pairs"]
    n_pairs, n_groups = {}, {}
    for p in pairs:
        n_pairs[p["type"]] = n_pairs.get(p["type"], 0) + 1
        n_groups.setdefault(p["dataset"], set()).add(p["group"])
    labels = members[j["part"]][1]
    j.update(n_pairs=dict(sorted(n_pairs.items())), n_groups={d: len(g) for d, g in sorted(n_groups.items())},
             n_pos=int(labels.sum()), n_neg=int((~labels).sum()))
    j.setdefault("types", sorted(n_pairs))
    return {q: (ids, lab, np.ones(len(ids), dtype=bool)) for q, (ids, lab) in members.items()}


def cos(u, v):
    u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
    d = np.linalg.norm(u) * np.linalg.norm(v)
    return float(u @ v / d) if d > 0 and np.isfinite(d) else float("nan")


def reference_check(ref_dir, bases, full, min_cos, max_rel):
    """Each base's f = 1 direction against the train.py probes.npy entry (both all-nan also matches)."""
    meta = json.loads((ref_dir / "meta.json").read_text())
    if meta.get("weighting") != "example":
        raise SystemExit(f"{ref_dir}: weighting {meta.get('weighting')}, expected example")
    ref = np.load(ref_dir / "probes.npy", mmap_mode="r")
    rows = []
    for probe, part, layer in bases:
        r = np.asarray(ref[meta["probes"].index(probe), meta["layers"].index(layer), meta["parts"].index(part)],
                       np.float64)
        v = full[base_name(probe, part, layer)].astype(np.float64)
        both_nan = np.isnan(r).all() and np.isnan(v).all()
        c = 1.0 if both_nan else cos(v, r)
        rel = 0.0 if both_nan else float(np.linalg.norm(v - r) / max(np.linalg.norm(r), 1e-30))
        ok = bool(both_nan or (c >= min_cos and rel <= max_rel))  # nan compares False
        rows.append({"base": base_name(probe, part, layer), "cos": c, "rel_l2": rel, "ok": ok})
    return rows


def jsonable(x):
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def floats(s):
    return [float(x) for x in s.split(",")]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", type=pathlib.Path, required=True)
    p.add_argument("--acts", type=pathlib.Path, required=True)
    p.add_argument("--configs", type=pathlib.Path, required=True, help="probe_eval/scaling.py configs output")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--reference-probes", type=pathlib.Path, help="train.py output: f = 1 must reproduce it")
    p.add_argument("--reference-min-cos", type=float, default=0.99999)
    p.add_argument("--reference-max-rel", type=float, default=1e-4)
    p.add_argument("--allow-reference-mismatch", action="store_true", help="record a failed check and go on")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--draws", type=int, default=10)
    p.add_argument("--fractions", type=floats, default=FRACTIONS, help="1 is always added")
    p.add_argument("--mixture-draws", type=int, default=5)
    p.add_argument("--fam-fractions", type=floats, default=FAM_FRACTIONS)
    p.add_argument("--budgets", type=lambda s: [int(x) for x in s.split(",")], default=BUDGETS)
    p.add_argument("--breadth-k", type=lambda s: s.split(","), default=BREADTH_K,
                   help="pair types per breadth direction; 'all' = every pair type of the mixture probe")
    p.add_argument("--device", default=None, help="default: cuda if available")
    p.add_argument("--chunk", type=int, default=16384, help="rows per chunk")
    args = p.parse_args(argv)
    args.fractions = sorted(set(args.fractions) | {1.0})
    if not all(0 < f <= 1 for f in args.fractions) or not all(0 <= f < 1 for f in args.fam_fractions):
        raise SystemExit("fractions must be in (0, 1], fam fractions in [0, 1)")
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    configs_bytes = args.configs.read_bytes()
    configs = json.loads(configs_bytes)
    rules = configs["rules"]
    a = Acts(args.plan, args.acts)
    done = np.load(args.acts / "done.npy")
    if not done.all():
        raise RuntimeError(f"extraction unfinished: {int(done.sum())}/{len(done)} traces")
    bases, rules_of = [], {}
    for r in rules:
        if r["part"] not in train.PARTS or not 0 <= int(r["layer"]) < a.meta["n_stored_layers"]:
            raise ValueError(f"rule {r['name']}: bad part/layer {r['part']}/{r['layer']}")
        b = (r["probe"], r["part"], int(r["layer"]))
        if b not in bases:
            bases.append(b)
        rules_of.setdefault(base_name(*b), []).append(r)
    mrule = next((r for r in rules if r["name"] == configs["mixture_rule"]), None)
    if mrule is None:
        raise ValueError(f"mixture rule {configs['mixture_rule']} is not among the rules")
    mixture = (mrule["probe"], mrule["part"], int(mrule["layer"]))

    t0 = time.time()
    plan = Plan(a, [b[0] for b in bases])
    jobs = build_jobs(plan, bases, mixture, args)
    fake = {j["name"]: describe(plan, j) for j in jobs}
    out_jobs = [j for j in jobs if j["output"]]
    layers = sorted({b[2] for b in bases})
    print(f"{len(out_jobs)} directions (+{len(jobs) - len(out_jobs)} twins), {len(bases)} bases, layers {layers} "
          f"({time.time() - t0:.0f}s)", flush=True)

    hidden = a.raw(layers[0]).shape[1]
    vec, val, ref_rows = {}, {}, []
    for layer in layers:
        t0 = time.time()
        lj = [j for j in jobs if j["layer"] == layer]
        evals = sorted({j["probe"] for j in lj} | {VAL_ALL})
        members = {**{c: plan.members[c] for c in evals}, **{j["name"]: fake[j["name"]] for j in lj}}
        x = train.load_layer(a, layer, args.device)
        v, auc, _ = train.run_layer(x, plan.tables, members, [j["name"] for j in lj], evals, "example",
                                    args.chunk, args.device)
        del x
        for i, j in enumerate(lj):
            qi = train.PARTS.index(j["part"])
            vec[j["name"]] = v[i, qi]
            val[j["name"]] = {e: {f"{sim}-{agg}": float(auc[qi, i, evals.index(e), train.AGGS.index(agg),
                                                               train.SIMS.index(sim)]) for sim, agg in STATS}
                              for e in (j["probe"], VAL_ALL)}
        if args.reference_probes:
            here = [b for b in bases if b[2] == layer]
            chk = reference_check(args.reference_probes, here,
                                  {base_name(*b): vec[base_name(*b) + "|rep|f1.000"] for b in here},
                                  args.reference_min_cos, args.reference_max_rel)
            ref_rows += chk
            bad = [r["base"] for r in chk if not r["ok"]]
            print(f"  reference check: {'MISMATCH ' + ', '.join(bad) if bad else 'ok'} "
                  f"(min cos {min(r['cos'] for r in chk):.7f})", flush=True)
            if bad and not args.allow_reference_mismatch:
                args.out.mkdir(parents=True, exist_ok=True)
                (args.out / "reference_check.json").write_text(json.dumps(jsonable(ref_rows), indent=2) + "\n")
                raise SystemExit(f"f = 1 directions do not reproduce {args.reference_probes} "
                                 f"(see {args.out / 'reference_check.json'})")
        print(f"layer {layer:2d}: {len(lj)} vectors ({time.time() - t0:.0f}s)", flush=True)
    reference = None
    if args.reference_probes:
        reference = {"ok": all(r["ok"] for r in ref_rows), "dir": str(args.reference_probes),
                     "min_cos": args.reference_min_cos, "max_rel_l2": args.reference_max_rel, "bases": ref_rows}

    probes = np.zeros((len(out_jobs), len(layers), 1, hidden), dtype=np.float32)
    rows, synth = [], []
    for i, j in enumerate(out_jobs):
        probes[i, layers.index(j["layer"]), 0] = vec[j["name"]]
        full = vec[j["base"] + "|rep|f1.000"]
        info = {k: j[k] for k in ("name", "base", "design", "fraction", "draw", "family", "budget", "k",
                                  "n_groups", "n_pairs", "n_pos", "n_neg")}
        info["cos_full"] = cos(vec[j["name"]], full)
        info["cos_twin"] = cos(vec[j["name"]], vec[j["twin"]]) if "twin" in j else None
        own, alls = val[j["name"]][j["probe"]], val[j["name"]][VAL_ALL]
        info["val_auroc_own"] = {r["name"]: own[f"{r['sim']}-{r['agg']}"] for r in rules_of[j["base"]]}
        info["val_auroc_all"] = {r["name"]: alls[f"{r['sim']}-{r['agg']}"] for r in rules_of[j["base"]]}
        info["val_auroc_own_stats"], info["val_auroc_all_stats"] = own, alls
        synth.append(info)
        n_pairs = sum(j["n_pairs"].values())
        for r in rules_of[j["base"]]:
            rows.append([r["name"], j["name"], j["base"], j["design"], j["fraction"], j["draw"], j["family"],
                         j["budget"], j["k"], n_pairs, len(j["n_pairs"]), n_pairs / max(len(j["n_pairs"]), 1),
                         j["n_pos"], j["n_neg"], info["cos_full"], info["cos_twin"],
                         info["val_auroc_own"][r["name"]], info["val_auroc_all"][r["name"]]])

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "probes.npy", probes)
    keep = ("name", "base", "probe", "part", "layer", "design", "fraction", "draw", "family", "budget", "k",
            "types", "n_groups", "n_pairs", "n_pos", "n_neg")
    meta = {
        "probes": [j["name"] for j in out_jobs], "layers": layers, "parts": ["dir"],
        "probes_shape": "(direction, layer, 1, hidden); nonzero only at the direction's own layer",
        "directions": [{k: j.get(k) for k in keep} for j in out_jobs],
        "rules": rules, "bases": {b: [r["name"] for r in rs] for b, rs in rules_of.items()},
        "mixture_rule": configs["mixture_rule"], "mixture_base": base_name(*mixture),
        "configs_sha256": hashlib.sha256(configs_bytes).hexdigest(),
        "seed": args.seed, "fractions": args.fractions, "draws": args.draws, "mixture_draws": args.mixture_draws,
        "fam_fractions": args.fam_fractions, "budgets": args.budgets, "breadth_k": args.breadth_k,
        "train_groups": {d: len(g) for d, g in plan.groups.items()},
        "plan_meta": a.meta, "reference_check": reference, "weighting": "example",
    }
    (args.out / "meta.json").write_text(json.dumps(jsonable(meta), indent=2) + "\n")
    (args.out / "synthetic.json").write_text(json.dumps(jsonable({
        "note": "val_auroc_*: plan validation examples at the base's part tokens; per rule (its sim/agg) and per "
                "sim-agg; val_auroc_all on pl_all; cos_full to the base's rep f=1 direction; cos_twin to the "
                "disjoint same-size subset of the same draw (rep, f <= 0.5)",
        "directions": synth}), indent=1) + "\n")
    with open(args.out / "synthetic.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "direction", "base", "design", "fraction", "draw", "family", "budget", "k", "n_pairs",
                    "n_types", "n_pairs_per_type", "n_pos", "n_neg", "cos_full", "cos_twin", "val_auroc_own",
                    "val_auroc_all"])
        for r in rows:
            w.writerow(["" if x is None else f"{x:.6f}" if isinstance(x, float) else x for x in r])
    print(f"wrote {args.out}: {len(out_jobs)} directions x {len(layers)} layers")


if __name__ == "__main__":
    main()
