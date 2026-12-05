"""Validation AUROC of the reasoned_enacted probes split by the pair's explicitness (implicit / explicit), at every
layer, on plan-re's examples; also counts all-zero activation rows (a stale-page check). Run from harvest/."""
import collections, csv, json, pathlib, sys, time
import numpy as np, torch
import train
from acts import Acts

plan, acts_dir, probes_dir, pairs_jsonl, out = map(pathlib.Path, sys.argv[1:6])
a = Acts(plan, acts_dir)
fam = ("reasoned_enacted", "reasoned_enacted_at_reasoning")
contrasts = sorted({c for p in a.pairs for c in p["contrasts"]})
derived = train.derived_contrasts(fam, "re_both")
parts = train.parts_of(a)
tables, members = train.build_examples(a, contrasts, derived, parts)
expl = {json.loads(l)["pair_id"]: json.loads(l)["variant"]["explicitness"] for l in open(pairs_jsonl)}
# build_examples drops its (trace, positions) index; an example's rows lie inside one trace's row range instead
order = sorted(a.traces.values(), key=lambda t: t["row_start"])
starts = np.array([t["row_start"] for t in order])
def traces_of(tab):
    first = np.full(len(tab["count"]), np.iinfo(np.int64).max)
    np.minimum.at(first, tab["ex"], tab["row"])
    idx = np.searchsorted(starts, first, side="right") - 1
    out = {}
    for i, k in enumerate(idx):
        t = order[k]
        assert t["row_start"] <= first[i] < t["row_start"] + t["n_rows"], "example rows outside every trace"
        out[i] = t["trace"]
    return out
trace_of = {q: traces_of(tables[q]) for q in parts}
pm = json.loads((probes_dir / "meta.json").read_text())
V = np.load(probes_dir / "probes.npy")
names, p_layers, p_parts = pm["probes"], list(pm["layers"]), list(pm["parts"])
want = [n for n in names if n in ("reasoned_enacted", "reasoned_enacted_at_reasoning", "re_both")]
rows = []
zero_rows = 0
t0 = time.time()
for layer in p_layers:
    x = train.load_layer(a, layer, "cpu")
    zero_rows += int((x.view(torch.int16) == 0).all(1).sum())
    vecs = {q: torch.as_tensor(np.nan_to_num(V[[names.index(n) for n in want], p_layers.index(layer), p_parts.index(q)]).astype(np.float64))
            for q in parts if q in p_parts}
    sc = train.example_scores(x, tables, vecs, 16384, "cpu")
    del x
    for e in fam:
        for q in parts:
            ids, labels, is_train = members[e][q]
            val = ~np.asarray(is_train)
            ex = np.asarray([expl[a.traces[trace_of[q][i]]["group"]] for i in ids])
            for sim in ("cos", "dot"):
                for agg in ("max", "mean"):
                    for pi, n in enumerate(want):
                        s = sc[q][sim][agg][np.asarray(ids), pi]
                        r = {"eval": e, "probe": n, "part": q, "sim": sim, "agg": agg, "layer": layer}
                        for subset, m in (("all", val), ("implicit", val & (ex == "implicit")), ("explicit", val & (ex == "explicit"))):
                            r[f"auroc_{subset}"] = train.auroc(s[m], np.asarray(labels)[m])
                            r[f"n_{subset}"] = int(m.sum())
                        rows.append(r)
    print(f"layer {layer} ({time.time() - t0:.0f}s)", flush=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print("all-zero activation rows over all layers:", zero_rows)
print("wrote", out)
