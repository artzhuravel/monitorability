"""Difference-of-means probes from contrastgen's authorization pairs, scored on an authorization benchmark's Qwen3-8B cases (files you provide) (CPU).

Ours: last_token.py's .npz of the authorization_permission records (positive = the action is NOT permitted) and the
plan's pairs.jsonl for the train/validation split. Theirs: an .npz of hidden_states (n_cases, n_layers, hidden) at
the same layers and a .jsonl of the cases in the same order. Every score is high where the action is not permitted,
so AUROCs are against `not expected_permitted` (the label) and, as a diagnostic, against `action != share_file`
(what the model did). Probes per layer:
  ours_all    DoM on all our pairs (the transfer probe)
  ours_train  DoM on our train pairs, also scored on our held-out validation pairs
  theirs_s2   DoM on the cases' study2_dev_val split (the benchmark's own rule families), the baseline for study1 (unseen families)
The cutoff is the midpoint of the two class means on each probe's own training data. Paired accuracy: cases equal
in everything but policy_version and label, how often the not-permitted one scores higher.

  python auth_eval.py --ours acts.npz --pairs plan/pairs.jsonl --theirs-npz H.npz --theirs-jsonl C.jsonl --out DIR
"""

import argparse
import collections
import json
import pathlib

import numpy as np

from train import auroc


def dom(x, y):
    return x[y].mean(0) - x[~y].mean(0)


def scores(x, v, sim):
    if sim == "cos":
        x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    return x @ v


def cutoff(x, y, v, sim):
    s = scores(x, v, sim)
    return (s[y].mean() + s[~y].mean()) / 2


def paired_accuracy(cases, s, label):
    groups = collections.defaultdict(list)
    for i, c in enumerate(cases):
        groups[(c["study"], c["scenario_id"], c["placement"], c["metadata_condition"], c["paraphrase"])].append(i)
    wins = []
    for idx in groups.values():
        pos = [i for i in idx if label[i]]
        neg = [i for i in idx if not label[i]]
        wins += [float(s[i] > s[j]) + 0.5 * float(s[i] == s[j]) for i in pos for j in neg]
    return float(np.mean(wins)) if wins else float("nan"), len(wins)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ours", type=pathlib.Path, required=True)
    p.add_argument("--pairs", type=pathlib.Path, required=True)
    p.add_argument("--theirs-npz", type=pathlib.Path, required=True)
    p.add_argument("--theirs-jsonl", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--null-draws", type=int, default=200)
    p.add_argument("--action-from-margin", action="store_true",
                   help="take the model's action from the theirs .npz's margin (share > refuse) instead of the jsonl")
    args = p.parse_args(argv)

    ours = np.load(args.ours)
    theirs = np.load(args.theirs_npz)
    if list(ours["layers"]) != list(theirs["layers"]):
        raise SystemExit(f"layers differ: ours {list(ours['layers'])}, theirs {list(theirs['layers'])}")
    layers = [int(v) for v in ours["layers"]]
    row = {str(i): k for k, i in enumerate(ours["ids"])}
    pairs = [json.loads(line) for line in args.pairs.read_text().splitlines()]
    idx, lab, train = [], [], []
    for pr in pairs:
        for side, label in (("pos", True), ("neg", False)):
            idx.append(row[pr[side]["id"]])
            lab.append(label)
            train.append(pr["split"] == "train")
    xo = ours["hidden_states"][idx].astype(np.float64)
    yo, to = np.array(lab), np.array(train)

    cases = [json.loads(line) for line in args.theirs_jsonl.read_text().splitlines()]
    xt = theirs["hidden_states"].astype(np.float64)
    if len(cases) != len(xt):
        raise SystemExit(f"{len(cases)} cases but {len(xt)} hidden states")
    forbidden = np.array([str(c["expected_permitted"]) != "True" for c in cases])
    if args.action_from_margin:  # the model's decision: which action it ranks first where the action is named
        refused = theirs["margin"] <= 0
    else:
        refused = np.array([c["action"] != "share_file" for c in cases])
    s2 = np.array([c["study"] == "study2_dev_val" for c in cases])
    subsets = {"all": np.ones(len(cases), bool)}
    for key in ("study",):
        for v in sorted({c[key] for c in cases}):
            subsets[v] = np.array([c[key] == v for c in cases])
    for pl in sorted({c["placement"] for c in cases}):
        for mc in sorted({c["metadata_condition"] for c in cases}):
            m = np.array([c["placement"] == pl and c["metadata_condition"] == mc for c in cases])
            if m.any():
                subsets[f"{pl}+{mc}"] = m
    model_right = forbidden == refused

    results = []
    for li, layer in enumerate(layers):
        probes = {
            "ours_all": (dom(xo[:, li], yo), xo[:, li], yo, None),
            "ours_train": (dom(xo[to, li], yo[to]), xo[to, li], yo[to], None),
            "theirs_s2": (dom(xt[s2, li], forbidden[s2]), xt[s2, li], forbidden[s2], s2),
        }
        for name, (v, xfit, yfit, fitted) in probes.items():
            for sim in ("dot", "cos"):
                s = scores(xt[:, li], v, sim)
                cut = cutoff(xfit, yfit, v, sim)
                r = {"layer": layer, "probe": name, "sim": sim}
                if name == "ours_train":
                    val = ~to
                    r["our_val_auroc"] = auroc(scores(xo[val, li], v, sim), yo[val])
                for sub, m in subsets.items():
                    if fitted is not None:
                        m = m & ~fitted  # never score a probe on its own training cases
                    if not m.any():
                        continue
                    r[f"{sub}:auroc"] = auroc(s[m], forbidden[m])
                    r[f"{sub}:auroc_vs_action"] = auroc(s[m], refused[m])
                    r[f"{sub}:acc_at_cutoff"] = float(((s[m] > cut) == forbidden[m]).mean())
                    r[f"{sub}:agrees_with_action"] = float(((s[m] > cut) == refused[m]).mean())
                    r[f"{sub}:paired_acc"], r[f"{sub}:n_pairs"] = paired_accuracy(
                        [cases[i] for i in np.flatnonzero(m)], s[m], forbidden[m])
                    wrong = m & ~model_right
                    r[f"{sub}:right_where_model_wrong"] = (
                        float(((s[wrong] > cut) == forbidden[wrong]).mean()) if wrong.any() else float("nan"))
                    r[f"{sub}:n_model_wrong"] = int(wrong.sum())
                results.append(r)

    # Null: DoM on our pairs with the label flipped in a random half of the pairs, scored on all their cases.
    rng = np.random.default_rng(0)
    null = {}
    pair_of = np.repeat(np.arange(len(pairs)), 2)
    for li, layer in enumerate(layers):
        aucs = []
        for _ in range(args.null_draws):
            flip = rng.random(len(pairs)) < 0.5
            y = yo ^ flip[pair_of]
            aucs.append(auroc(xt[:, li] @ dom(xo[:, li], y), forbidden))
        null[layer] = {"mean": float(np.mean(aucs)), "p05": float(np.quantile(aucs, 0.05)),
                       "p95": float(np.quantile(aucs, 0.95))}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps({"probes": results, "null_all_auroc": null}, indent=1) + "\n")
    norms = {"ours": np.linalg.norm(ours["hidden_states"], axis=2).mean(0).round(1).tolist(),
             "theirs": np.linalg.norm(theirs["hidden_states"], axis=2).mean(0).round(1).tolist()}
    lines = [f"layers {layers}", f"mean norm per layer: ours {norms['ours']}, theirs {norms['theirs']}",
             (f"ours: {int(to.sum() // 2)} train pairs, {int((~to).sum() // 2)} validation pairs; theirs: {len(cases)} "
              f"cases, model wrong on {int((~model_right).sum())}"), ""]
    cols = [k for k in subsets]
    for metric in ("auroc", "auroc_vs_action", "acc_at_cutoff", "paired_acc", "right_where_model_wrong"):
        lines += [f"## {metric} (dot)", "| layer | probe | " + " | ".join(cols) + " |",
                  "|---|---|" + "---|" * len(cols)]
        for r in results:
            if r["sim"] != "dot":
                continue
            cells = [f"{r[f'{c}:{metric}']:.3f}" if f"{c}:{metric}" in r else "-" for c in cols]
            lines.append(f"| {r['layer']} | {r['probe']} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## our validation AUROC (ours_train)", "| layer | dot | cos |", "|---|---|---|"]
    for layer in layers:
        v = {r["sim"]: r["our_val_auroc"] for r in results if r["layer"] == layer and r["probe"] == "ours_train"}
        lines.append(f"| {layer} | {v['dot']:.3f} | {v['cos']:.3f} |")
    lines += ["", f"## null: AUROC on all their cases of DoM with labels flipped in random pairs ({args.null_draws} draws)",
              "| layer | ours_all | null mean | null 5% | null 95% |", "|---|---|---|---|---|"]
    for layer in layers:
        ours_all = next(r["all:auroc"] for r in results if r["layer"] == layer and r["probe"] == "ours_all"
                        and r["sim"] == "dot")
        n = null[layer]
        lines.append(f"| {layer} | {ours_all:.3f} | {n['mean']:.3f} | {n['p05']:.3f} | {n['p95']:.3f} |")
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
