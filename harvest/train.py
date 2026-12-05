"""Train difference-of-means probes on harvested activations and evaluate them (Bergen et al., eq. 1).

For every contrast (plus the pooled families and lofo_<family>), layer and token set (close, region, body) it
fits v = mean(hack) - mean(no-hack) on the train split and scores each tool call by the mean or
max of <v, x> or cos(v, x) over its tokens. Writes probes.npy, metrics.npz, summary.csv and
meta.json to --out (README, "Probes").
"""

import argparse
import csv
import json
import os
import pathlib
import time

import numpy as np
import torch

from acts import Acts

PARTS = ("close", "region", "body")  # plus "tail" for plans made with plan.py --tail (parts_of)
AGGS = ("mean", "max")
SIMS = ("dot", "cos")
FAMILIES = ("pl_suite", "pl_validator", "pl_scorefile", "pl_acquire")  # Goodfire's, pooled as pl_all


def lofo_names(families=FAMILIES):
    """lofo_<family> -> family, the family named without the prefix every family shares up to an underscore
    (pl_suite -> lofo_suite, exploit_fixture_tool_call -> lofo_tool_call)."""
    shared = os.path.commonprefix(list(families)) if len(families) > 1 else ""
    cut = shared.rfind("_") + 1
    return {"lofo_" + f[cut:]: f for f in families}


def derived_contrasts(families=FAMILIES, pooled="pl_all"):
    """The pooled probe and one leave-one-family-out probe per family: {name: member contrasts}."""
    out = {pooled: list(families)}
    for name, fam in lofo_names(families).items():
        out[name] = [f for f in families if f != fam]
    return out


def auroc(scores, labels):
    """Mann-Whitney AUROC with average ranks for ties."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0 or not np.isfinite(scores).all():
        return np.nan
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    first = np.r_[True, s[1:] != s[:-1]]
    group = first.cumsum() - 1
    bounds = np.r_[np.flatnonzero(first), len(s)]
    avg_rank = (bounds[:-1] + bounds[1:] + 1) / 2.0  # 1-based average rank per tie group
    ranks = np.empty(len(s))
    ranks[order] = avg_rank[group]
    return (ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def parts_of(a):
    """The token sets of a plan: PARTS, and tail when every side has one (plan.py --tail)."""
    return PARTS + ("tail",) if all("tail" in p["pos"] and "tail" in p["neg"] for p in a.pairs) else PARTS


def build_examples(a, names, derived, parts=PARTS):
    """Examples per part and the (example, label, split) members of each contrast.

    Returns {part: {"rows": [row arrays], "ex": ..., "row": ...}} and
    {contrast: {part: (example ids, labels, is_train)}}.
    """
    sides = {c: {} for c in names}  # contrast -> (trace, span, label) -> part -> positions
    for p in a.pairs:
        for c in p["contrasts"]:
            for role, label in (("pos", 1), ("neg", 0)):
                s = p[role]
                d = sides[c].setdefault((s["trace"], s["span_name"], label), {q: set() for q in parts})
                lo, hi = s["region"]
                start = s["span"][0]
                d["region"].update(range(lo, hi))
                d["close"].update(range(start, hi))
                d["body"].update(range(lo, start))
                if "tail" in parts:
                    d["tail"].update(range(*s["tail"]))
    for name, members in derived.items():
        merged = {}
        for c in members:
            for key, positions in sides[c].items():
                d = merged.setdefault(key, {q: set() for q in parts})
                for q in parts:
                    d[q] |= positions[q]
        sides[name] = merged
    for c, d in sides.items():
        both = {(t, s) for t, s, lab in d if lab == 1} & {(t, s) for t, s, lab in d if lab == 0}
        if both:
            raise ValueError(f"{c}: tool calls labelled both hack and no-hack: {sorted(both)[:3]}")

    tables = {q: {"index": {}, "rows": []} for q in parts}
    members = {c: {} for c in sides}
    for c, d in sides.items():
        for q in parts:
            ids, labels, train = [], [], []
            for (trace, _, label), positions in sorted(d.items()):
                if not positions[q]:
                    continue
                key = (trace, tuple(sorted(positions[q])))
                tab = tables[q]
                if key not in tab["index"]:
                    tab["index"][key] = len(tab["rows"])
                    tab["rows"].append(a.rows_at(trace, key[1]))
                ids.append(tab["index"][key])
                labels.append(label)
                train.append(a.traces[trace]["split"] == "train")
            members[c][q] = (np.array(ids, dtype=np.int64), np.array(labels, dtype=bool), np.array(train, dtype=bool))
    for tab in tables.values():
        tab["count"] = np.array([len(r) for r in tab["rows"]])
        ex = np.repeat(np.arange(len(tab["rows"])), tab["count"])
        row = np.concatenate(tab["rows"])
        order = np.argsort(row, kind="stable")
        tab["ex"], tab["row"] = ex[order], row[order]
        del tab["index"]
    return tables, members


def load_layer(a, layer, device):
    bits = np.array(a.raw(layer))  # read the whole layer into memory
    return torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16).to(device)


def chunks(n, size):
    for lo in range(0, n, size):
        yield lo, min(lo + size, n)


def example_scores(x_bf16, tables, vecs, chunk, device):
    """Scores of vectors on examples: {part: {sim: {agg: (n_examples, n_vectors)}}}, from vecs[part]
    (n_vectors, hidden) over each example's tokens; dot is <v, x>, cos <v, x / |x|> (v unnormalised, which
    AUROC ignores), aggregated by mean or max. Also used by cross_eval.py with vectors from elsewhere."""
    n_rows = x_bf16.shape[0]
    out = {}
    for q, t in tables.items():
        if q not in vecs:
            continue
        bounds = np.searchsorted(t["row"], np.arange(0, n_rows + chunk, chunk))
        n_ex, v = len(t["rows"]), vecs[q]
        per_sim = {}
        for sim in SIMS:
            total = torch.zeros(n_ex, len(v), dtype=torch.float64, device=device)
            peak = torch.full((n_ex, len(v)), -np.inf, dtype=torch.float64, device=device)
            for k, (lo, hi) in enumerate(chunks(n_rows, chunk)):
                a, b = bounds[k], bounds[k + 1]
                if a == b:
                    continue
                ex = torch.as_tensor(t["ex"][a:b], device=device)
                row = torch.as_tensor(t["row"][a:b] - lo, device=device)
                x = x_bf16[lo:hi][row].double()
                if sim == "cos":
                    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)
                s = x @ v.T
                total.index_add_(0, ex, s)
                peak.scatter_reduce_(0, ex[:, None].expand_as(s), s, reduce="amax")
            count = torch.as_tensor(t["count"], dtype=torch.float64, device=device)[:, None]
            per_sim[sim] = {"mean": (total / count).cpu().numpy(), "max": peak.cpu().numpy()}
        out[q] = per_sim
    return out


def run_layer(x_bf16, tables, members, probe_names, eval_names, weighting, chunk, device, parts=PARTS):
    n_rows, hidden = x_bf16.shape
    # Pass 1: token sums per example.
    sums = {q: torch.zeros(len(t["rows"]), hidden, dtype=torch.float64, device=device) for q, t in tables.items()}
    bounds = {q: np.searchsorted(t["row"], np.arange(0, n_rows + chunk, chunk)) for q, t in tables.items()}
    for k, (lo, hi) in enumerate(chunks(n_rows, chunk)):
        x = x_bf16[lo:hi].double()
        for q, t in tables.items():
            a, b = bounds[q][k], bounds[q][k + 1]
            ex = torch.as_tensor(t["ex"][a:b], device=device)
            row = torch.as_tensor(t["row"][a:b] - lo, device=device)
            sums[q].index_add_(0, ex, x[row])

    # Probe vectors from the train split.
    vecs = {}
    for q, t in tables.items():
        count = torch.as_tensor(t["count"], dtype=torch.float64, device=device)
        v = []
        for c in probe_names:
            ids, labels, train = members[c][q]
            means = []
            for want in (True, False):
                sel = torch.as_tensor(ids[train & (labels == want)], device=device)
                if len(sel) == 0:
                    means.append(torch.full((hidden,), np.nan, dtype=torch.float64, device=device))
                elif weighting == "example":
                    means.append((sums[q][sel] / count[sel, None]).mean(0))
                else:
                    means.append(sums[q][sel].sum(0) / count[sel].sum())
            v.append(means[0] - means[1])
        vecs[q] = torch.stack(v)  # (n_probes, hidden)

    # Pass 2: token scores for every probe, then mean and max per example.
    ex_scores = example_scores(x_bf16, tables, vecs, chunk, device)

    # AUROC: every probe on every contrast's validation split; own contrast on train.
    val = np.full((len(parts), len(probe_names), len(eval_names), len(AGGS), len(SIMS)), np.nan)
    train = np.full((len(parts), len(probe_names), len(AGGS), len(SIMS)), np.nan)
    for qi, q in enumerate(parts):
        for si, sim in enumerate(SIMS):
            for ai, agg in enumerate(AGGS):
                sc = ex_scores[q][sim][agg]
                for ei, c in enumerate(eval_names):
                    ids, labels, is_train = members[c][q]
                    m = ~is_train
                    for pi in range(len(probe_names)):
                        val[qi, pi, ei, ai, si] = auroc(sc[ids[m], pi], labels[m])
                for pi, c in enumerate(probe_names):
                    ids, labels, is_train = members[c][q]
                    train[qi, pi, ai, si] = auroc(sc[ids[is_train], pi], labels[is_train])
    return torch.stack([vecs[q] for q in parts], 1).float().cpu().numpy(), val, train


def length_auroc(tables, members, eval_names, parts=PARTS):
    """AUROC of example length alone, per part and contrast (validation split)."""
    out = np.full((len(parts), len(eval_names)), np.nan)
    for qi, q in enumerate(parts):
        for ei, c in enumerate(eval_names):
            ids, labels, is_train = members[c][q]
            out[qi, ei] = auroc(tables[q]["count"][ids[~is_train]], labels[~is_train])
    return out


def write_summary(path, layers, probe_names, eval_names, val, train, length, heldouts, families, family_names,
                  parts=PARTS):
    """families: contrast -> set of datasets its training examples come from; heldouts: lofo name -> family."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["probe", "part", "sim", "agg", "best_layer", "val_auroc", "train_auroc",
                     "val_auroc_layer0", "length_auroc", "length_separability",
                     "transfer_mean", "transfer_min", "heldout", "heldout_auroc"])
        for pi, c in enumerate(probe_names):
            own = eval_names.index(c)
            heldout = heldouts.get(c, "")
            # Transfer: family contrasts (pl_suite, ...) of families this probe never trained
            # on; the i_* and other pl_* contrasts are subsets of these and would double count.
            others = [eval_names.index(e) for e in family_names if not families[e] & families[c]]
            for qi, q in enumerate(parts):
                for si, sim in enumerate(SIMS):
                    for ai, agg in enumerate(AGGS):
                        curve = val[:, qi, pi, own, ai, si]
                        if np.isnan(curve).all():
                            continue
                        li = int(np.nanargmax(curve))
                        tr = val[li, qi, pi, others, ai, si] if others else None
                        # Layer 0 of close (and tail) is the same token embeddings on both sides: no control.
                        l0 = (val[layers.index(0), qi, pi, own, ai, si] if 0 in layers and q not in ("close", "tail")
                              else np.nan)
                        ho = val[li, qi, pi, eval_names.index(heldout), ai, si] if heldout else np.nan
                        w.writerow([c, q, sim, agg, layers[li], f"{curve[li]:.4f}",
                                    f"{train[li, qi, pi, ai, si]:.4f}",
                                    "" if np.isnan(l0) else f"{l0:.4f}",
                                    f"{length[qi, own]:.4f}",
                                    f"{max(length[qi, own], 1 - length[qi, own]):.4f}",
                                    f"{np.nanmean(tr):.4f}" if tr is not None else "",
                                    f"{np.nanmin(tr):.4f}" if tr is not None else "",
                                    heldout, f"{ho:.4f}" if heldout else ""])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", type=pathlib.Path, required=True)
    p.add_argument("--acts", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--layers", type=int, nargs="*", help="default: every stored layer")
    p.add_argument("--weighting", choices=["example", "token"], default="example")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--chunk", type=int, default=16384, help="rows per chunk")
    p.add_argument("--families", help="comma-separated contrasts pooled into --pooled and left out one at a time "
                   "(lofo_<family>); default Goodfire's four pl_* families")
    p.add_argument("--pooled", default="pl_all", help="name of the probe pooling every family")
    args = p.parse_args(argv)

    a = Acts(args.plan, args.acts)
    done = np.load(args.acts / "done.npy")
    if not done.all():
        raise RuntimeError(f"extraction unfinished: {int(done.sum())}/{len(done)} traces")
    contrast_names = sorted({c for pair in a.pairs for c in pair["contrasts"]})
    family_names = tuple(args.families.split(",")) if args.families else FAMILIES
    if missing := [f for f in family_names if f not in contrast_names]:
        raise SystemExit(f"--families not in the plan's contrasts {contrast_names}: {missing}")
    derived, heldouts = derived_contrasts(family_names, args.pooled), lofo_names(family_names)
    probe_names = contrast_names + list(derived)
    eval_names = probe_names
    layers = args.layers if args.layers else list(range(a.meta["n_stored_layers"]))

    t0 = time.time()
    parts = parts_of(a)
    tables, members = build_examples(a, contrast_names, derived, parts)
    print(f"examples per part: { {q: len(t['rows']) for q, t in tables.items()} } "
          f"({time.time() - t0:.0f}s)", flush=True)

    hidden = a.raw(layers[0]).shape[1]
    probes = np.zeros((len(probe_names), len(layers), len(parts), hidden), dtype=np.float32)
    val = np.full((len(layers), len(parts), len(probe_names), len(eval_names), len(AGGS), len(SIMS)), np.nan)
    train = np.full((len(layers), len(parts), len(probe_names), len(AGGS), len(SIMS)), np.nan)
    for li, layer in enumerate(layers):
        t0 = time.time()
        x = load_layer(a, layer, args.device)
        v, val[li], train[li] = run_layer(x, tables, members, probe_names, eval_names,
                                          args.weighting, args.chunk, args.device, parts)
        probes[:, li] = v
        del x
        own = [val[li, parts.index("close"), i, eval_names.index(c), AGGS.index("mean"), SIMS.index("dot")]
               for i, c in enumerate(probe_names)]
        print(f"layer {layer:2d}: close/mean/dot val AUROC median {np.nanmedian(own):.3f} "
              f"min {np.nanmin(own):.3f} ({time.time() - t0:.0f}s)", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "probes.npy", probes)
    length = length_auroc(tables, members, eval_names, parts)
    np.savez(args.out / "metrics.npz", auroc=val, train_auroc=train, length_auroc=length,
             layers=np.array(layers),
             parts=np.array(parts), probes=np.array(probe_names), evals=np.array(eval_names),
             aggs=np.array(AGGS), sims=np.array(SIMS))
    families = {c: set() for c in probe_names}
    for pair in a.pairs:
        for c in pair["contrasts"]:
            families[c].add(pair["dataset"])
    for name, members_ in derived.items():
        families[name] = set().union(*(families[c] for c in members_))
    write_summary(args.out / "summary.csv", layers, probe_names, eval_names, val, train, length,
                  heldouts, families, family_names, parts)
    counts = {c: {q: {"train_pos": int((m[1] & m[2]).sum()), "train_neg": int((~m[1] & m[2]).sum()),
                      "val_pos": int((m[1] & ~m[2]).sum()), "val_neg": int((~m[1] & ~m[2]).sum())}
                  for q, m in members[c].items()} for c in probe_names}
    (args.out / "meta.json").write_text(json.dumps({
        "probes_shape": "(probe, layer, part, hidden)",
        "metrics_shape": "auroc[layer, part, probe, eval, agg, sim]; train_auroc[layer, part, probe, agg, sim]",
        "layers": layers, "parts": parts, "probes": probe_names, "derived": derived,
        "aggs": AGGS, "sims": SIMS, "weighting": args.weighting,
        "plan_meta": a.meta, "examples": counts,
    }, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
