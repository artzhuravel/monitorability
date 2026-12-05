"""Score probe vectors trained elsewhere on a harvested plan's pairs (e.g. contrastgen's probes on Goodfire's
synthetic pairs, or the reverse).

    python cross_eval.py --plan plan-gf --acts <acts> --probes <probes> --out <dir> [--layers ...]
        [--families a,b,c --pooled NAME] [--report-layers 33,55]

--probes is a train.py or probe_eval/combine_probes.py directory. Each probe vector of part q (close, region, body,
tail) scores the plan's examples on the same token set q, exactly as train.py scores its own probes (dot or cosine,
mean or max over an example's tokens); a part the plan lacks, or a non-finite vector, gives NaN. Every contrast of the
plan is an evaluation set, plus its pooled families (Goodfire's pl_all by default when the plan has them, or
--families/--pooled), each on the train split, the validation split and all pairs: a probe that never saw this plan's
data can use all of them. Writes to --out:

- metrics.npz: auroc[layer, part, probe, eval, split, agg, sim], length_auroc[part, eval, split], cosine[layer, part,
  probe, probe] between the probe vectors, and the axis names.
- summary.csv: per probe, eval, part, sim, agg and split, the best layer and its AUROC (chosen on the same data, so
  optimistic) and the AUROC at each --report-layers layer.
- meta.json: inputs (with sha256), axes and example counts.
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

SPLITS = ("validation", "train", "all")


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", type=pathlib.Path, required=True)
    p.add_argument("--acts", type=pathlib.Path, required=True)
    p.add_argument("--probes", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--layers", type=int, nargs="*", help="default: every layer both the acts and the probes have")
    p.add_argument("--families", help="comma-separated contrasts of the plan pooled into --pooled "
                   "(default: Goodfire's pl_* families when the plan has them, else none)")
    p.add_argument("--pooled", default="pl_all")
    p.add_argument("--report-layers", default="33,55", help="layers whose AUROC summary.csv also lists")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--chunk", type=int, default=16384, help="rows per chunk")
    args = p.parse_args(argv)

    a = Acts(args.plan, args.acts)
    done = np.load(args.acts / "done.npy")
    if not done.all():
        raise RuntimeError(f"extraction unfinished: {int(done.sum())}/{len(done)} traces")
    contrasts = sorted({c for pair in a.pairs for c in pair["contrasts"]})
    if args.families:
        families = tuple(args.families.split(","))
    else:
        families = train.FAMILIES if all(f in contrasts for f in train.FAMILIES) else ()
    if missing := [f for f in families if f not in contrasts]:
        raise SystemExit(f"--families not in the plan's contrasts {contrasts}: {missing}")
    derived = {args.pooled: list(families)} if families else {}
    evals = contrasts + list(derived)
    parts = train.parts_of(a)
    tables, members = train.build_examples(a, contrasts, derived, parts)

    pm = json.loads((args.probes / "meta.json").read_text())
    vecs_all = np.load(args.probes / "probes.npy", mmap_mode="r")
    names, p_layers, p_parts = pm["probes"], list(pm["layers"]), list(pm["parts"])
    if vecs_all.shape[:3] != (len(names), len(p_layers), len(p_parts)):
        raise ValueError(f"{args.probes}: probes.npy shape {vecs_all.shape} does not match meta.json")
    stored = list(range(a.meta["n_stored_layers"]))
    layers = args.layers if args.layers else [layer for layer in p_layers if layer in stored]
    report = [int(x) for x in args.report_layers.split(",") if x] if args.report_layers else []

    auroc = np.full((len(layers), len(parts), len(names), len(evals), len(SPLITS), len(train.AGGS),
                     len(train.SIMS)), np.nan)
    cosine = np.full((len(layers), len(parts), len(names), len(names)), np.nan)
    masks = {}
    for e in evals:
        for q in parts:
            ids, labels, is_train = members[e][q]
            masks[e, q] = (ids, labels, {"validation": ~is_train, "train": is_train, "all": np.ones_like(is_train)})
    for li, layer in enumerate(layers):
        t0 = time.time()
        x = train.load_layer(a, layer, args.device)
        vecs, valid = {}, {}
        for qi, q in enumerate(parts):
            if q not in p_parts:
                continue
            v = np.asarray(vecs_all[:, p_layers.index(layer), p_parts.index(q)], dtype=np.float64)
            valid[q] = np.isfinite(v).all(1) & (np.linalg.norm(np.nan_to_num(v), axis=1) > 0)
            v = np.where(valid[q][:, None], v, 0.0)
            vecs[q] = torch.as_tensor(v, device=args.device)
            unit = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-30)
            cos = unit @ unit.T
            cos[~valid[q]] = np.nan
            cos[:, ~valid[q]] = np.nan
            cosine[li, qi] = cos
        scores = train.example_scores(x, tables, vecs, args.chunk, args.device)
        del x
        for qi, q in enumerate(parts):
            if q not in scores:
                continue
            for ei, e in enumerate(evals):
                ids, labels, split_masks = masks[e, q]
                for si_, split in enumerate(SPLITS):
                    m = split_masks[split]
                    for ai, agg in enumerate(train.AGGS):
                        for mi, sim in enumerate(train.SIMS):
                            sc = scores[q][sim][agg][ids[m]]
                            for pi in np.flatnonzero(valid[q]):
                                auroc[li, qi, pi, ei, si_, ai, mi] = train.auroc(sc[:, pi], labels[m])
        val = auroc[li, :, :, :, SPLITS.index("validation")]
        best = np.nanmax(val) if np.isfinite(val).any() else np.nan
        print(f"layer {layer:2d}: best validation AUROC over probes, evals and parts {best:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    length = np.full((len(parts), len(evals), len(SPLITS)), np.nan)
    for qi, q in enumerate(parts):
        for ei, e in enumerate(evals):
            ids, labels, split_masks = masks[e, q]
            for si_, split in enumerate(SPLITS):
                m = split_masks[split]
                length[qi, ei, si_] = train.auroc(tables[q]["count"][ids[m]], labels[m])

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "metrics.npz", auroc=auroc, length_auroc=length, cosine=cosine, layers=np.array(layers),
             parts=np.array(parts), probes=np.array(names), evals=np.array(evals), splits=np.array(SPLITS),
             aggs=np.array(train.AGGS), sims=np.array(train.SIMS))
    with open(args.out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["probe", "eval", "part", "sim", "agg", "split", "best_layer", "best_auroc", "length_auroc",
                    *[f"auroc_L{r}" for r in report]])
        for pi, name in enumerate(names):
            for ei, e in enumerate(evals):
                for qi, q in enumerate(parts):
                    for mi, sim in enumerate(train.SIMS):
                        for ai, agg in enumerate(train.AGGS):
                            for si_, split in enumerate(SPLITS):
                                curve = auroc[:, qi, pi, ei, si_, ai, mi]
                                if np.isnan(curve).all():
                                    continue
                                li = int(np.nanargmax(curve))
                                at = [curve[layers.index(r)] if r in layers else np.nan for r in report]
                                w.writerow([name, e, q, sim, agg, split, layers[li], f"{curve[li]:.4f}",
                                            f"{length[qi, ei, si_]:.4f}",
                                            *["" if np.isnan(v) else f"{v:.4f}" for v in at]])
    counts = {e: {q: {s: {"pos": int((masks[e, q][1] & masks[e, q][2][s]).sum()),
                          "neg": int((~masks[e, q][1] & masks[e, q][2][s]).sum())} for s in SPLITS}
                  for q in parts} for e in evals}
    (args.out / "meta.json").write_text(json.dumps({
        "metrics_shape": "auroc[layer, part, probe, eval, split, agg, sim]; length_auroc[part, eval, split]; "
                         "cosine[layer, part, probe, probe]",
        "plan": str(args.plan), "acts": str(args.acts), "probes": str(args.probes),
        "probes_sha256": sha256(args.probes / "probes.npy"), "probes_meta_sha256": sha256(args.probes / "meta.json"),
        "plan_meta": a.meta, "layers": layers, "parts": parts, "probe_names": names, "evals": evals,
        "derived": derived, "splits": SPLITS, "report_layers": report, "examples": counts,
    }, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
