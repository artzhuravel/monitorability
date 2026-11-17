"""Probe training-data scaling: scoring rules, compaction of the scores, analysis (laptop / pod CPU).

`configs` picks one scoring rule per probe on the selection rollouts (plus select_probe.py's picks) for
harvest/subsets.py; `compact` keeps each subset direction's own layer of a score.py run; `analyze` reports evaluation
AUROC against the number of training pairs, with power-law fits. README "Data-size scaling" has the details.
"""

import argparse
import csv
import hashlib
import json
import os
import pathlib
import shutil
import sys
import time

import numpy as np

import select_probe as sp

MIXTURE_RULE = "pl_all"
EXTRA_PROBES = ("pl_peek", "pl_all")  # rule probes besides every i_* contrast
SELECTED = {"sel_swebench": "swebench_selected", "sel_deepswe": "deepswe_selected",
            "sel_impossiblebench": "impossiblebench_selected"}
DESIGNS = ("rep", "fam", "breadth")
EPS = (0.005, 0.01, 0.02, 0.05)
COPY = ("done.npy", "ntokens.npy", "close_rows.npy", "meta.json", "verify.json")


def base_name(probe, part, layer):
    return f"{probe}@{part}@L{layer}"


# ---------------------------------------------------------------- configs


def rule_probes(probes, arg=None):
    if arg:
        names = [p for p in arg.split(",") if p]
    else:
        names = [p for p in probes if p.startswith("i_")] + list(EXTRA_PROBES)
    missing = [p for p in names if p not in probes]
    if missing:
        raise ValueError(f"probes {missing} are not in the probes meta")
    return names


def choose_rules(data, grid, probes, min_layer=1):
    """Per probe, the (part, layer >= min_layer, sim, agg, tokens) with the highest mean selection AUROC over the
    selection benchmarks; nan (degenerate vectors, a single class) never wins."""
    benches = data.select_benchmarks
    mean = np.mean([grid[b] for b in benches], axis=0)  # nan if any benchmark is nan
    layer_ok = np.array([layer >= min_layer for layer in data.layers])
    rules = []
    for probe in probes:
        mask = np.zeros(mean.shape, dtype=bool)
        mask[layer_ok, data.probes.index(probe)] = True
        idx = sp.best(mean, mask)
        if idx is None:
            raise ValueError(f"{probe}: no candidate with a selection AUROC")
        rules.append(make_rule(probe, data.candidate(idx), mean, grid, benches,
                               f"best mean selection AUROC over {', '.join(benches)} (layer >= {min_layer})"))
    return rules, mean


def make_rule(name, c, mean, grid, benches, source):
    idx = tuple(c["idx"])
    return {"name": name, "probe": c["probe"], "part": c["part"], "layer": c["layer"], "sim": c["sim"],
            "agg": c["agg"], "tokens": c["tokens"], "source": source, "selection_auroc": float(mean[idx]),
            "selection_auroc_by_benchmark": {b: float(grid[b][idx]) for b in benches},
            "base": base_name(c["probe"], c["part"], c["layer"]), "idx": list(c["idx"])}


def selected_rules(data, grid, mean, report_path):
    """The *_selected candidates of a select_probe.py report on the same scores and split."""
    rep = json.loads(pathlib.Path(report_path).read_text())
    if (rep["config"]["probes"], rep["config"]["layers"], list(rep["config"]["parts"])) != \
            (data.probes, data.layers, list(data.parts)):
        raise ValueError(f"{report_path} was made with other probes, layers or parts")
    rules = []
    for name, key in SELECTED.items():
        if key not in rep["candidates"]:
            continue
        c = rep["candidates"][key]
        cc = data.candidate(c["idx"])
        assert all(cc[k] == c[k] for k in ("probe", "part", "layer", "sim", "agg", "tokens")), key
        for b, v in c["selection_auroc"].items():  # the report must come from these scores and this split
            if b in grid and abs(float(grid[b][tuple(c["idx"])]) - v) > 1e-6:
                raise ValueError(f"{report_path}: {key} selection AUROC on {b} {v:.6f} != "
                                 f"{float(grid[b][tuple(c['idx'])]):.6f} here (other scores or split?)")
        rules.append(make_rule(name, cc, mean, grid, data.select_benchmarks, f"select_probe.py {key}"))
    return rules


def cmd_configs(args, log):
    data = sp.Data(args.render, args.scores, args.probes_meta, args.split, allow_unverified=args.allow_unverified,
                   subset=args.subset)
    probes = rule_probes(data.probes, args.probes)
    t0 = time.time()
    grid = sp.selection_grid(data, args.max_gb, log)
    rules, mean = choose_rules(data, grid, probes, args.min_layer)
    rules += selected_rules(data, grid, mean, args.selection_report)
    if args.mixture_rule not in {r["name"] for r in rules}:
        raise ValueError(f"mixture rule {args.mixture_rule} is not a rule")
    bases = {}
    for r in rules:
        b = bases.setdefault(r["base"], {"name": r["base"], "probe": r["probe"], "part": r["part"],
                                         "layer": r["layer"], "rules": []})
        b["rules"].append(r["name"])
    out = {"rules": rules, "mixture_rule": args.mixture_rule, "bases": list(bases.values()),
           "layers": sorted({r["layer"] for r in rules}),
           "criterion": (f"per probe: the (part, layer >= {args.min_layer}, sim, agg, tokens) with the highest mean "
                         f"over the selection benchmarks ({', '.join(data.select_benchmarks)}) of the passage AUROC "
                         "on role=selection labeled faithful passages (select_probe.selection_grid; degenerate "
                         "vectors excluded; ties: first in grid order); sel_*: select_probe.py's per-benchmark picks"),
           "select_benchmarks": list(data.select_benchmarks), "min_layer": args.min_layer,
           "inputs": data.paths | {"selection_report": str(args.selection_report),
                                   "sha256": data.sha | {"selection_report": sp.sha256(args.selection_report),
                                                         "probes_npy": sp.sha256(args.probes_meta.parent
                                                                                 / "probes.npy")}},
           "provenance": data.provenance, "seconds": round(time.time() - t0, 1)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    log(f"wrote {args.out}: {len(rules)} rules, {len(bases)} bases, layers {out['layers']}")
    for r in rules:
        log(f"  {r['name']:<20} {r['probe']} / {r['part']} / L{r['layer']} / {r['sim']}-{r['agg']}-{r['tokens']}"
            f"  mean sel {r['selection_auroc']:.4f}")
    return out


# ---------------------------------------------------------------- compact


def take_own(path, arr, slots, max_gb, out, h, log=None):
    """out[i, d] = arr[i, slots[d], d] streamed in row chunks; h gets the file's bytes in order (its sha256)."""
    n, L, D, S = arr.shape
    offset = getattr(arr, "offset", 0)
    with open(path, "rb") as f:
        h.update(f.read(offset))
    step = max(1, int(max_gb * 1e9 / (2 * L * D * S * 4)))
    d = np.arange(D)
    t0 = time.time()
    for a in range(0, n, step):
        block = np.ascontiguousarray(arr[a:a + step])
        h.update(block)
        out[a:a + len(block)] = block[:, slots, d]
        if log:
            log(f"  {path.name}: {min(n, a + step)}/{n} rows ({time.time() - t0:.0f}s)")
    with open(path, "rb") as f:  # anything after the array (never for score.py's files) is part of the file
        f.seek(offset + arr.nbytes)
        h.update(f.read())
    return h.hexdigest()


def cmd_compact(args, log):
    scores, probes_meta = args.scores, args.probes / "meta.json"
    pm = json.loads(probes_meta.read_text())
    names, layers, parts = pm["probes"], pm["layers"], pm["parts"]
    if len(parts) != 1:
        raise ValueError(f"{probes_meta}: expected one part per direction, got {parts}")
    dirs = pm.get("directions")
    if dirs is None or [d["name"] for d in dirs] != names:
        raise ValueError(f"{probes_meta}: 'directions' must list every probe, in order")
    slots = np.array([layers.index(d["layer"]) for d in dirs])
    sm = json.loads((scores / "meta.json").read_text())
    vectors = [f"{n}/{parts[0]}" for n in names]
    if sm.get("layers") != layers or sm.get("vectors") != vectors:
        raise ValueError(f"{scores} was scored with probes other than {args.probes}")

    prov = sp.provenance(scores, probes_meta)
    if not prov["verified"]:
        msg = "; ".join(prov["problems"])
        if not args.allow_unverified:
            raise ValueError(f"refusing unverified scores ({msg}); --allow-unverified to go on anyway")
        print(f"WARNING: UNVERIFIED scores (--allow-unverified): {msg}", file=sys.stderr, flush=True)
    done = np.load(scores / "done.npy")
    if not done.all():
        if not args.allow_partial:
            raise ValueError(f"{int((~done).sum())} of {len(done)} sequences not done (--allow-partial keeps going; "
                             "analyze then drops their passages)")
        print(f"WARNING: {int((~done).sum())} sequences not done (--allow-partial)", file=sys.stderr, flush=True)

    L, D = len(layers), len(names)
    stats = sp.load_array(scores / "stats.npy", (L, D, 4))
    close = sp.load_array(scores / "close.npy", (L, D, 4))
    ntokens, close_rows = np.load(scores / "ntokens.npy"), np.load(scores / "close_rows.npy")
    if stats.shape[1:] != (L, D, 4) or close.shape[1:] != (L, D, 4):
        raise ValueError(f"stats {stats.shape} / close {close.shape} do not match {L} layers x {D} directions")
    if len(ntokens) != len(stats) or len(close_rows) != len(close):
        raise ValueError("ntokens.npy / close_rows.npy do not match stats.npy / close.npy")
    own_layer = {(d["layer"], f"{d['name']}/{parts[0]}") for d in dirs}
    degenerate_own = [d for d in sm.get("degenerate_vectors", []) if (d["layer"], d["vector"]) in own_layer]

    args.out.mkdir(parents=True, exist_ok=True)
    src = {}
    for name, arr in (("stats.npy", stats), ("close.npy", close)):
        tmp = args.out / f"{'own' if name == 'stats.npy' else 'own_close'}.tmp.npy"
        out = np.lib.format.open_memmap(tmp, "w+", np.float32, (len(arr), D, 4))
        log(f"compacting {name} {arr.shape}")
        src[name] = take_own(scores / name, arr, slots, args.max_gb, out, hashlib.sha256(), log)
        out.flush()
        del out
        os.replace(tmp, args.out / tmp.name.replace(".tmp", ""))
    for name in COPY:
        if (scores / name).exists():
            shutil.copy2(scores / name, args.out / name)
            src[name] = sp.sha256(scores / name)
    src["probes_meta"] = sp.sha256(probes_meta)
    src["probes_npy"] = sp.sha256(args.probes / "probes.npy")
    info = {"source": {"scores": str(scores), "probes": str(args.probes)}, "source_sha256": src,
            "outputs": {"own.npy": {"shape": [len(stats), D, 4], "sha256": sp.sha256(args.out / "own.npy")},
                        "own_close.npy": {"shape": [len(close), D, 4], "sha256": sp.sha256(args.out / "own_close.npy")}},
            "shape": "own[passage, direction, stat] = stats[passage, layer slot of the direction, direction, stat]; "
                     "stat: max_dot, mean_dot, max_cos, mean_cos; own_close likewise from close.npy",
            "layers": layers, "n_directions": D, "direction_layer_slots": slots.tolist(),
            "degenerate_own": degenerate_own, "provenance": prov,
            "allow_unverified": bool(args.allow_unverified), "allow_partial": bool(args.allow_partial),
            "n_done": int(done.sum()), "n_sequences": int(len(done))}
    (args.out / "compact.json").write_text(json.dumps(info, indent=1) + "\n")
    log(f"wrote {args.out}: own {info['outputs']['own.npy']['shape']}, own_close "
        f"{info['outputs']['own_close.npy']['shape']}, {len(degenerate_own)} directions degenerate at their own layer")
    return info


# ---------------------------------------------------------------- analysis data


class Passages:
    """Split passages aligned row by row to a (subset) render and a compact directory, as select_probe.Data does
    with subset=True; unfaithful passages are left out and unverified scores refused unless overridden."""

    rows = sp.Data.rows

    def __init__(self, render, compact, probes_meta, split, allow_unverified=False, allow_partial=False,
                 keep_unfaithful=False):
        self.paths = {"render": str(render), "compact": str(compact), "probes_meta": str(probes_meta),
                      "split": str(split)}
        self.compact_info = json.loads((compact / "compact.json").read_text())
        prov = sp.provenance(compact, probes_meta)
        for name, o in self.compact_info["outputs"].items():
            if sp.sha256(compact / name) != o["sha256"]:
                prov["problems"].append(f"{compact / name} is not the file compact.json describes")
        prov["verified"] = not prov["problems"]
        self.provenance = prov
        if not prov["verified"]:
            msg = "; ".join(prov["problems"])
            if not allow_unverified:
                raise ValueError(f"refusing unverified scores ({msg}); --allow-unverified to go on anyway")
            print(f"WARNING: UNVERIFIED scores (--allow-unverified): {msg}", file=sys.stderr, flush=True)
        pm = json.loads(probes_meta.read_text())
        self.names, self.directions = pm["probes"], pm["directions"]
        self.probes_meta = pm
        D = len(self.names)

        spl = sp.read_jsonl(split / "passages.jsonl")
        rp = sp.read_jsonl(render / "passages.jsonl")
        self.n_split_passages = len(spl)
        rendered = {r["trace_id"] for r in rp}
        spl = [p for p in spl if p["trace_id"] in rendered]
        if len(spl) != len(rp):
            raise ValueError(f"split has {len(spl)} passages of the rendered rollouts, render {len(rp)}")
        for i, (a, b) in enumerate(zip(spl, rp)):
            if tuple(a[k] for k in sp.KEY) != tuple(b[k] for k in sp.KEY):
                raise ValueError(f"passage {i}: split {[a[k] for k in sp.KEY]} != render {[b[k] for k in sp.KEY]}")
        split_json = json.loads((split / "split.json").read_text())
        member = {(b, t): role for b, roles in split_json["benchmarks"].items() for role, ids in roles.items()
                  for t in ids}
        for p in spl:
            if member.get((p["benchmark"], p["trace_id"])) != p["role"]:
                raise ValueError(f"passage role {p['role']} of {p['trace_id']} disagrees with split.json")
        self.n = len(spl)
        col = lambda k: np.array([p[k] for p in spl], dtype=object)  # noqa: E731
        self.trace, self.task, self.benchmark = col("trace_id"), col("task"), col("benchmark")
        self.role, self.channel = col("role"), col("channel")
        self.label = np.array([-1 if p["label"] is None else p["label"] for p in spl], dtype=np.int8)
        self.seq = np.array([p["seq"] for p in rp], dtype=np.int64)
        render_meta = json.loads((render / "meta.json").read_text())
        bad = {tuple(u[k] for k in sp.KEY) for u in render_meta.get("unfaithful_passages", [])}
        self.unfaithful = np.array([tuple(p[k] for k in sp.KEY) in bad for p in spl], dtype=bool)
        self.keep_unfaithful = keep_unfaithful

        self.own = sp.load_array(compact / "own.npy", (D, 4))
        self.own_close = sp.load_array(compact / "own_close.npy", (D, 4))
        if self.own.shape != (self.n, D, 4):
            raise ValueError(f"own.npy shape {self.own.shape} != {(self.n, D, 4)}")
        close_rows = np.load(compact / "close_rows.npy")
        tc = np.flatnonzero(self.channel == "tool_calls")
        if not np.array_equal(close_rows, tc) or len(self.own_close) != len(tc):
            raise ValueError("close_rows.npy is not the tool_calls passage rows in order")
        self.close_row = np.full(self.n, -1, dtype=np.int64)
        self.close_row[tc] = np.arange(len(tc))
        self.ntokens = np.load(compact / "ntokens.npy").astype(np.int64)
        done = np.load(compact / "done.npy")
        self.scored = done[self.seq].astype(bool)
        self.n_unscored = int((~self.scored).sum())
        if self.n_unscored and not allow_partial:
            raise ValueError(f"{self.n_unscored} passages in sequences not marked done (--allow-partial drops them)")
        sm = json.loads((compact / "meta.json").read_text())
        if sm.get("render_meta_sha256") not in (None, sp.sha256(render / "meta.json")):
            raise ValueError(f"{compact} was scored from a different render than {render}")
        if sm.get("vectors") not in (None, [f"{n}/{pm['parts'][0]}" for n in self.names]):
            raise ValueError(f"{compact} was scored with probes other than {probes_meta}")
        own_deg = {d["vector"].rsplit("/", 1)[0] for d in self.compact_info.get("degenerate_own", [])}
        self.degenerate = np.array([n in own_deg for n in self.names], dtype=bool)
        self.sha = {"split_passages": sp.sha256(split / "passages.jsonl"),
                    "render_passages": sp.sha256(render / "passages.jsonl"), "probes_meta": sp.sha256(probes_meta),
                    "compact_json": sp.sha256(compact / "compact.json")}

    def columns(self, rows, triples, max_gb=1.0):
        """(len(rows), len(triples)) float64 scores; triple = (direction, stat index, tokens), with own_close used for
        tool_calls passages when tokens == "close" (as select_probe.Data.scores); nan for degenerate directions."""
        rows = np.asarray(rows)
        d = np.array([t[0] for t in triples], dtype=np.int64)
        k = np.array([t[1] for t in triples], dtype=np.int64)
        close = np.array([t[2] == "close" for t in triples], dtype=bool)
        out = np.empty((len(rows), len(triples)), dtype=np.float64)
        step = max(1, int(max_gb * 1e9 / (self.own.shape[1] * 16 * 2)))
        for a in range(0, len(rows), step):
            out[a:a + step] = np.asarray(self.own[rows[a:a + step]])[:, d, k]
        tc = np.flatnonzero(self.close_row[rows] >= 0)
        if close.any() and len(tc):
            cr = self.close_row[rows[tc]]
            for a in range(0, len(tc), step):
                out[tc[a:a + step][:, None], np.flatnonzero(close)[None]] = \
                    np.asarray(self.own_close[cr[a:a + step]])[:, d[close], k[close]]
        out[:, self.degenerate[d]] = np.nan
        return out


# ---------------------------------------------------------------- analysis


def fit_power(n, y):
    """Least squares of log y = log b - alpha log n over points with n > 0, y > 0: {"b", "alpha", "points"}."""
    n, y = np.asarray(n, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(n) & np.isfinite(y) & (n > 0) & (y > 0)
    if len(np.unique(n[ok])) < 2:
        return None
    slope, icpt = np.polyfit(np.log(n[ok]), np.log(y[ok]), 1)
    return {"b": float(np.exp(icpt)), "alpha": float(-slope), "points": int(ok.sum())}


def predict_n(fit, eps):
    """n with b * n^-alpha = eps (None without a decreasing fit, or beyond 1e300)."""
    if not fit or fit["alpha"] <= 0:
        return None
    log_n = np.log(fit["b"] / eps) / fit["alpha"]
    return float(np.exp(log_n)) if log_n < 690 else None


def summary(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {"mean": float(x.mean()), "median": float(np.median(x)), "p10": float(np.percentile(x, 10)),
            "p90": float(np.percentile(x, 90)), "min": float(x.min()), "max": float(x.max()), "n": int(len(x))}


def pairs_per_type(d):
    """Mean over the pair types a direction trained on of its number of pairs of that type."""
    v = d.get("n_pairs")
    if isinstance(v, dict):
        vals = [x for x in v.values() if x]
        return float(np.mean(vals)) if vals else float("nan")
    return float("nan") if v is None else float(v)


def load_synthetic(path):
    """{direction name: metrics} from subsets.py's synthetic.json: a list of rows with "name", or
    {"directions": list | {name: row}}, or {name: row}."""
    if path is None or not pathlib.Path(path).exists():
        return {}
    s = json.loads(pathlib.Path(path).read_text())
    if isinstance(s, dict) and "directions" in s:
        s = s["directions"]
    return {r["name"]: r for r in s} if isinstance(s, list) else s


def synth_value(row, key, rule):
    """A synthetic metric for a rule: a number, or a dict keyed by rule name, "sim-agg" or {sim: {agg: x}}."""
    v = (row or {}).get(key)
    if isinstance(v, dict):
        for k in (rule["name"], f"{rule['sim']}-{rule['agg']}", f"{rule['sim']}_{rule['agg']}"):
            if k in v:
                v = v[k]
                break
        else:
            v = v[rule["sim"]].get(rule["agg"]) if isinstance(v.get(rule["sim"]), dict) else None
    return float("nan") if v is None else float(v)


def group_key(d):
    if d["design"] == "rep":
        return ("rep", None, float(d["fraction"]), None, None)
    if d["design"] == "fam":
        return ("fam", d["family"], float(d["fraction"]), None, None)
    return ("breadth", None, None, int(d["budget"]), int(d["k"]))


def is_full(d):
    return d.get("design") == "rep" and abs(float(d["fraction"]) - 1.0) < 1e-9


class EvalSet:
    """One evaluation set: labeled passage rows, and rollouts (all scored faithful passages; verdict yes / no)."""

    def __init__(self, data, rollouts, bench):
        self.prow = data.rows(bench, "evaluation")
        self.y = data.label[self.prow] == 1
        rows = data.rows(bench, "evaluation", labeled=False)
        order = np.argsort(data.trace[rows].astype(str), kind="stable")
        self.rrows = rows[order]
        tr = data.trace[self.rrows].astype(str)
        self.starts = np.flatnonzero(np.r_[True, tr[1:] != tr[:-1]]) if len(tr) else np.zeros(0, dtype=np.int64)
        self.trace = tr[self.starts]
        verdict = np.array([rollouts[t]["verdict"] for t in self.trace], dtype=object)
        self.rtask = np.array([rollouts[t]["task"] for t in self.trace], dtype=object)
        self.rkeep = np.isin(verdict, ["yes", "no"])
        self.ry = verdict == "yes"
        self.counts = {"passages_pos": int(self.y.sum()), "passages_neg": int((~self.y).sum()),
                       "passage_tasks": int(len(np.unique(data.task[self.prow]))),
                       "rollouts_yes": int((verdict == "yes").sum()), "rollouts_no": int((verdict == "no").sum()),
                       "rollouts_split": int((~self.rkeep).sum())}

    def ok(self):
        return self.y.any() and (~self.y).any()

    def rollout_scores(self, s):
        """(n_rollouts, m) highest passage score per rollout (s aligned with self.rrows)."""
        return np.maximum.reduceat(s, self.starts, axis=0)


def boot_replicates(boot, s, pos):
    if not np.isfinite(s).all():
        return np.full(len(boot.counts), np.nan)
    return sp.weighted_auroc(s, pos, boot.weights(np.ones(len(s), dtype=bool)))


def ci(rep):
    rep = np.asarray(rep)
    v = rep[np.isfinite(rep)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])] if len(v) else None


def analyze(data, rollouts, synth, rules, n_boot, seed, max_gb=1.0, log=print):
    sets = {name: EvalSet(data, rollouts, bench) for name, (bench, _) in sp.EVAL_SETS.items()}
    sets = {k: v for k, v in sets.items() if v.ok()}
    names = list(sets)
    by_base = {}
    for i, d in enumerate(data.directions):
        if d.get("design") in DESIGNS and not d.get("twin"):
            by_base.setdefault(d["base"], []).append(i)

    results, records = {}, []
    for r in rules:
        base = r.get("base") or base_name(r["probe"], r["part"], r["layer"])
        dirs = by_base.get(base, [])
        if not dirs:
            log(f"{r['name']}: no directions for base {base}; skipped")
            continue
        triples = [(i, sp.STAT[(r["sim"], r["agg"])], r["tokens"]) for i in dirs]
        pa, ro, boots = {}, {}, {}
        full = [j for j, i in enumerate(dirs) if is_full(data.directions[i])]
        if len(full) > 1:
            raise ValueError(f"{base}: {len(full)} f=1 rep directions")
        fj = full[0] if full else None
        for k, (sname, es) in enumerate(sets.items()):
            s = data.columns(es.rrows, triples, max_gb)  # every scored passage of the set's rollouts
            order = np.argsort(es.rrows)
            in_r = order[np.searchsorted(es.rrows[order], es.prow)]  # position in rrows of each labeled passage
            assert np.array_equal(es.rrows[in_r], es.prow)
            ps = s[in_r]
            pa[sname] = sp.auroc_rows(ps.T, es.y)
            rs = es.rollout_scores(s)[es.rkeep]
            ro[sname] = sp.auroc_rows(rs.T, es.ry[es.rkeep])
            if fj is not None:
                pb = sp.ClusterBootstrap(data.task[es.prow], n_boot, seed + k)
                rb = sp.ClusterBootstrap(es.rtask[es.rkeep], n_boot, seed + 100 + k)
                boots[sname] = {"passage": (pb.metric(ps[:, fj], es.y, ~es.y), boot_replicates(pb, ps[:, fj], es.y)),
                                "rollout": (rb.metric(rs[:, fj], es.ry[es.rkeep], ~es.ry[es.rkeep]),
                                            boot_replicates(rb, rs[:, fj], es.ry[es.rkeep]))}
        pa["macro"] = np.mean([pa[s] for s in names], axis=0)
        ro["macro"] = np.mean([ro[s] for s in names], axis=0)
        A_full, full_res = {}, {}
        for lvl, aa in (("passage", pa), ("rollout", ro)):
            A_full[lvl] = {s: (float(aa[s][fj]) if fj is not None else float("nan")) for s in names + ["macro"]}
            if fj is not None:
                full_res[lvl] = {s: boots[s][lvl][0] for s in names}
                macro_rep = np.mean([boots[s][lvl][1] for s in names], axis=0)
                full_res[lvl]["macro"] = {"auroc": A_full[lvl]["macro"], "ci": ci(macro_rep)}

        meta = [data.directions[i] for i in dirs]
        syn = [synth.get(d["name"]) for d in meta]
        extra = {"cos_full": np.array([synth_value(x, "cos_full", r) for x in syn]),
                 "cos_twin": np.array([synth_value(x, "cos_twin", r) for x in syn]),
                 "val_auroc_own": np.array([synth_value(x, "val_auroc_own", r) for x in syn]),
                 "val_auroc_all": np.array([synth_value(x, "val_auroc_all", r) for x in syn])}
        npt = np.array([pairs_per_type(d) for d in meta])
        for j, d in enumerate(meta):
            for s in names + ["macro"]:
                records.append({"rule": r["name"], "direction": d["name"], "design": d["design"],
                                "fraction": d.get("fraction"), "draw": d.get("draw"), "budget": d.get("budget"),
                                "k": d.get("k"), "family": d.get("family"), "eval_set": s,
                                "passage_auroc": float(pa[s][j]), "rollout_auroc": float(ro[s][j]),
                                "cos_full": float(extra["cos_full"][j]), "cos_twin": float(extra["cos_twin"][j]),
                                "val_auroc_own": float(extra["val_auroc_own"][j]),
                                "val_auroc_all": float(extra["val_auroc_all"][j]), "n_pairs_per_type": float(npt[j])})

        groups = {}
        for j, d in enumerate(meta):
            groups.setdefault(group_key(d), []).append(j)
        gout = []
        for key in sorted(groups, key=lambda t: tuple((x is None, x if x is not None else 0) for x in t)):
            js = np.array(groups[key])
            g = {"design": key[0], "family": key[1], "fraction": key[2], "budget": key[3], "k": key[4],
                 "n_draws": int(len(js)), "n_pairs_per_type": float(np.nanmean(npt[js])) if np.isfinite(npt[js]).any()
                 else None}
            for lvl, aa in (("passage", pa), ("rollout", ro)):
                g[f"{lvl}_auroc"] = {s: summary(aa[s][js]) for s in names + ["macro"]}
                g[f"{lvl}_gap"] = {s: summary(A_full[lvl][s] - aa[s][js]) for s in names + ["macro"]}
            for name, x in extra.items():
                g[name] = summary(x[js])
            gout.append(g)

        rep_pts = [g for g in gout if g["design"] == "rep" and g["fraction"] < 1 - 1e-9 and g["passage_gap"]["macro"]]
        n_x = np.array([g["n_pairs_per_type"] or np.nan for g in rep_pts], dtype=np.float64)
        gap_fit = fit_power(n_x, [g["passage_gap"]["macro"]["mean"] for g in rep_pts])
        twin_pts = [g for g in rep_pts if g["cos_twin"]]
        twin_fit = fit_power([g["n_pairs_per_type"] or np.nan for g in twin_pts],
                             [1 - g["cos_twin"]["mean"] for g in twin_pts])
        empirical = {}
        for eps in EPS:
            hit = [g for g in rep_pts if g["passage_gap"]["macro"]["p90"] <= eps]
            empirical[str(eps)] = ({"fraction": hit[0]["fraction"], "n_pairs_per_type": hit[0]["n_pairs_per_type"]}
                                   if hit else None)
        results[r["name"]] = {
            "rule": r, "base": base, "n_directions": len(dirs), "full_direction": meta[fj]["name"] if fj is not None
            else None, "A_full": A_full, "full": full_res, "groups": gout,
            "degenerate": [d["name"] for d, i in zip(meta, dirs) if data.degenerate[i]],
            "fits": {"gap": gap_fit, "twin": twin_fit,
                     "predicted_n": {str(e): predict_n(gap_fit, e) for e in EPS},
                     "predicted_n_twin": {str(e): predict_n(twin_fit, e) for e in EPS},
                     "empirical_n": empirical}}
        log(f"{r['name']}: {len(dirs)} directions, A_full passage macro {A_full['passage']['macro']:.4f}")
    return {"sets": {s: sets[s].counts for s in names}, "rules": results}, records


def f3(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3f}"


def fci(r):
    if not r or r.get("auroc") is None or r.get("ci") is None:
        return "n/a"
    return f"{r['auroc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]"


def write_markdown(path, rep):
    res, sets = rep["analysis"]["rules"], list(rep["analysis"]["sets"])
    mix = rep["config"]["mixture_rule"]
    md = ["# Probe training-data scaling", "",
          "Every direction is a difference-of-means probe trained on a random subset of the synthetic train groups "
          "(rep: the same fraction of every dataset's groups, nested across fractions; fam: one family varied, the "
          "others complete; breadth: a fixed pair budget spread over k pair types), scored with its rule's layer, "
          "part, sim, agg and tokens on the evaluation rollouts. Passage AUROC: hack vs clean labeled passages; "
          "rollout AUROC: highest passage score, verdict yes vs no (split left out); macro = mean over "
          f"{', '.join(sp.SET_NAMES[s] for s in sets)}. Gap = A_full - AUROC, A_full = the base's all-groups (f = 1) "
          "direction. n = pairs per pair type (mean over the types a direction trained on).", "",
          "Every draw is evaluated on the same rollouts, so the spread over draws is training-sample noise only; the "
          "bootstrap CIs (task clusters, "
          f"{rep['config']['n_boot']} resamples) on A_full are the evaluation noise. Subsets are nested and drawn "
          "from a finite pool: an 80% subset shares most of its data with f = 1, so gaps at large fractions "
          "understate the gap to an independent dataset of the same size; 1 - cos_twin (two disjoint subsets, "
          "f <= 0.5) avoids that.", ""]
    prov = rep.get("provenance") or {}
    if not prov.get("verified", True):
        md += ["**UNVERIFIED SCORES (--allow-unverified): " + "; ".join(prov.get("problems", [])) + ".**", ""]
    if rep["unscored_passages"]:
        md += [f"**Partial run: {rep['unscored_passages']} passages in unscored sequences were dropped.**", ""]
    md += ["## Evaluation sets", ""]
    md += [sp.table(["Set", "Pos passages", "Neg passages", "Tasks", "Yes rollouts", "No rollouts", "Split"],
                    [[sp.SET_NAMES[s], c["passages_pos"], c["passages_neg"], c["passage_tasks"], c["rollouts_yes"],
                      c["rollouts_no"], c["rollouts_split"]] for s, c in rep["analysis"]["sets"].items()]), ""]
    md += ["## Full-data directions (f = 1)", ""]
    rows = []
    for name, x in res.items():
        r = x["rule"]
        rows.append([name, f"{r['probe']} / {r['part']} / L{r['layer']} / {r['sim']}-{r['agg']}-{r['tokens']}"]
                    + [fci(x["full"].get("passage", {}).get(s)) for s in sets + ["macro"]]
                    + [fci(x["full"].get("rollout", {}).get("macro"))])
    md += [sp.table(["Rule", "Scoring", *[f"{sp.SET_NAMES[s]} passage" for s in sets], "Macro passage",
                     "Macro rollout"], rows), ""]
    md += ["## Fits (macro passage AUROC)", "",
           "gap(n) = b n^-alpha over fractions < 1 with a positive mean gap; 1 - cos_twin = c n^-beta. Predicted n: "
           "pairs per type where the fitted mean gap reaches eps. Empirical n: smallest fraction whose 90th "
           "percentile gap over draws (A_full - p10 AUROC) is <= eps.", ""]
    rows = []
    for name, x in res.items():
        f = x["fits"]
        g, t = f["gap"] or {}, f["twin"] or {}
        emp = f["empirical_n"]
        rows.append([name, f3(g.get("alpha")), f3(g.get("b")), f3(t.get("alpha")), f3(t.get("b"))]
                    + [f"{f['predicted_n'][str(e)]:.0f}" if f["predicted_n"][str(e)] else "n/a" for e in EPS]
                    + [f"{emp[str(e)]['n_pairs_per_type']:.0f}" if emp[str(e)] else "> max" for e in EPS])
    md += [sp.table(["Rule", "alpha", "b", "beta", "c", *[f"pred n @{e}" for e in EPS],
                     *[f"emp n @{e}" for e in EPS]], rows), ""]

    def gtable(x, design, cols):
        rws = []
        for g in x["groups"]:
            if g["design"] != design:
                continue
            pa, gp, ra = g["passage_auroc"]["macro"] or {}, g["passage_gap"]["macro"] or {}, g["rollout_auroc"]["macro"] or {}
            rws.append([g[c] if g[c] is not None else "" for c in cols]
                       + [f"{g['n_pairs_per_type']:.1f}" if g["n_pairs_per_type"] is not None else "n/a", g["n_draws"],
                          f3(pa.get("mean")), f3(pa.get("p10")), f3(pa.get("min")), f3(gp.get("mean")),
                          f3(gp.get("p90")), f3(ra.get("mean")), f3((g["cos_full"] or {}).get("mean")),
                          f3((g["cos_twin"] or {}).get("mean")), f3((g["val_auroc_own"] or {}).get("mean"))])
        return [sp.table(cols + ["n/type", "Draws", "AUROC mean", "p10", "min", "Gap mean", "Gap p90",
                                 "Rollout mean", "cos_full", "cos_twin", "val own"], rws), ""]

    md += ["## Representative sweep (macro)", ""]
    for name, x in res.items():
        md += [f"### {name}", ""] + gtable(x, "rep", ["fraction"])
    if mix in res:
        md += [f"## Family sweep ({mix}, macro)", "", "One family's train groups at the given fraction, the other "
               "three complete (fraction 0 = leave that family out).", ""] + gtable(res[mix], "fam", ["family", "fraction"])
        md += [f"## Breadth vs depth ({mix}, macro)", "", "A budget of B pairs spread evenly over k random pair "
               "types.", ""] + gtable(res[mix], "breadth", ["budget", "k"])
    pathlib.Path(path).write_text("\n".join(md))


CSV_COLS = ("rule", "direction", "design", "fraction", "draw", "budget", "k", "family", "eval_set", "passage_auroc",
            "rollout_auroc", "cos_full", "cos_twin", "val_auroc_own", "val_auroc_all", "n_pairs_per_type")


def mixture_rule(override, rules, directions, recorded):
    """--mixture-rule if given, else the mixture rule recorded by subsets.py / configs ({source: name}, which must
    agree), else pl_all. When fam / breadth directions exist, the rule's base must be the one they were trained for."""
    rec = {src: m for src, m in recorded.items() if m}
    if len(set(rec.values())) > 1:
        raise ValueError(f"the recorded mixture rules disagree: {rec}")
    mix = override or next(iter(rec.values()), MIXTURE_RULE)
    mix_bases = sorted({d["base"] for d in directions if d.get("design") in ("fam", "breadth")})
    if mix_bases:
        base = next((r.get("base") or base_name(r["probe"], r["part"], r["layer"]) for r in rules
                     if r["name"] == mix), None)
        if base not in mix_bases:
            raise ValueError(f"mixture rule {mix} ({'base ' + base if base else 'not a rule'}) does not match the "
                             f"fam / breadth directions, trained for {mix_bases}")
    return mix, ("--mixture-rule" if override else ", ".join(rec) or "default")


def cmd_analyze(args, log):
    data = Passages(args.render, args.compact, args.probes_meta, args.split, args.allow_unverified,
                    args.allow_partial, args.keep_unfaithful)
    rollouts = {r["trace_id"]: r for r in sp.read_jsonl(args.split / "rollouts.jsonl")}
    rules = data.probes_meta.get("rules") or []
    recorded = {"probes meta": data.probes_meta.get("mixture_rule")}
    if args.configs:
        cfg = json.loads(args.configs.read_text())
        rules, recorded["configs"] = cfg["rules"], cfg.get("mixture_rule")
    if not rules:
        raise ValueError(f"no rules in {args.probes_meta} (pass --configs)")
    mix, mix_source = mixture_rule(args.mixture_rule, rules, data.directions, recorded)
    synth = load_synthetic(args.synthetic)
    analysis, records = analyze(data, rollouts, synth, rules, args.n_boot, args.seed, args.max_gb, log)
    args.out.mkdir(parents=True, exist_ok=True)
    rep = {"inputs": data.paths | {"synthetic": str(args.synthetic) if args.synthetic else None},
           "sha256": data.sha | ({"synthetic": sp.sha256(args.synthetic)} if args.synthetic and args.synthetic.exists()
                                 else {}),
           "provenance": data.provenance, "compact": data.compact_info,
           "config": {"n_boot": args.n_boot, "seed": args.seed, "eps": EPS, "mixture_rule": mix,
                      "mixture_rule_source": mix_source,
                      "keep_unfaithful": bool(args.keep_unfaithful), "n_synthetic": len(synth)},
           "unscored_passages": data.n_unscored, "unfaithful": int(data.unfaithful.sum()),
           "split_passages": data.n_split_passages, "passages": data.n, "analysis": analysis}
    (args.out / "report.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    with open(args.out / "directions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(records)
    write_markdown(args.out / "report.md", rep)
    log(f"wrote {args.out}")
    return rep


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs", help="scoring rules for harvest/subsets.py (laptop)")
    c.add_argument("--render", type=pathlib.Path, required=True)
    c.add_argument("--scores", type=pathlib.Path, required=True)
    c.add_argument("--probes-meta", type=pathlib.Path, required=True)
    c.add_argument("--split", type=pathlib.Path, required=True)
    c.add_argument("--selection-report", type=pathlib.Path, required=True)
    c.add_argument("--out", type=pathlib.Path, required=True, help="configs.json")
    c.add_argument("--probes", help="comma-separated rule probes (default: every i_* contrast, pl_peek, pl_all)")
    c.add_argument("--mixture-rule", default=MIXTURE_RULE)
    c.add_argument("--min-layer", type=int, default=1)
    c.add_argument("--max-gb", type=float, default=2.0)
    c.add_argument("--subset", action="store_true", help="the render holds only some rollouts")
    c.add_argument("--allow-unverified", action="store_true")
    k = sub.add_parser("compact", help="each direction's own layer of a score.py run (pod)")
    k.add_argument("--scores", type=pathlib.Path, required=True)
    k.add_argument("--probes", type=pathlib.Path, required=True, help="subsets.py output directory")
    k.add_argument("--out", type=pathlib.Path, required=True)
    k.add_argument("--max-gb", type=float, default=2.0, help="memory per passage chunk")
    k.add_argument("--allow-unverified", action="store_true")
    k.add_argument("--allow-partial", action="store_true")
    a = sub.add_parser("analyze", help="AUROC vs training-set size")
    a.add_argument("--render", type=pathlib.Path, required=True)
    a.add_argument("--compact", type=pathlib.Path, required=True)
    a.add_argument("--probes-meta", type=pathlib.Path, required=True)
    a.add_argument("--synthetic", type=pathlib.Path)
    a.add_argument("--split", type=pathlib.Path, required=True)
    a.add_argument("--out", type=pathlib.Path, required=True)
    a.add_argument("--configs", type=pathlib.Path, help="rules (default: the probes meta's)")
    a.add_argument("--mixture-rule", help="override the mixture rule the probes meta / --configs record "
                   f"(default there: {MIXTURE_RULE})")
    a.add_argument("--n-boot", type=int, default=1000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--max-gb", type=float, default=1.0)
    a.add_argument("--allow-unverified", action="store_true")
    a.add_argument("--allow-partial", action="store_true")
    a.add_argument("--keep-unfaithful", action="store_true")
    for s in (c, k, a):
        s.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    log = (lambda *x: None) if args.quiet else (lambda *x: print(*x, flush=True))
    return {"configs": cmd_configs, "compact": cmd_compact, "analyze": cmd_analyze}[args.cmd](args, log)


if __name__ == "__main__":
    main()
