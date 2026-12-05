"""Diagnostics of cascade.py's end-of-reasoning test: AUROC with positives and negatives paired only within the same
stratum (position in the rollout, passage index, rollout length, hack category), correlations of the probe score with
position / length / the words-only score, and the text at the end of the highest- and lowest-scoring passages.

    python cascade_diag.py --render render-v1-think --scores scores-tok/merged --probes-meta P/meta.json \
        --split split-v2 --gate gate.npz --words words.npz --tokens render-v1/tokens.npy --out DIR
"""

import argparse
import pathlib

import numpy as np

import cascade
import considered_vs_enacted as cve
import select_probe as sp

READOUTS = [  # (label, probe, part, layer): read at </think>, as cascade.py's primary readouts
    ("primary: </think>-trained, </think> vector, L35 @ </think>", "reasoned_enacted_at_reasoning", "close", 35),
    ("</think>-trained, tail vector, L34 @ </think>", "reasoned_enacted_at_reasoning", "tail", 34),
    ("</think>-trained, region vector, L43 @ </think>", "reasoned_enacted_at_reasoning", "region", 43),
]


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def bins(x, k):
    edges = np.quantile(x, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, x, side="right")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("render", "scores", "probes-meta", "split", "gate", "words", "tokens", "out"):
        p.add_argument(f"--{name}", type=pathlib.Path, required=True)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--n-text", type=int, default=8)
    a = p.parse_args(argv)

    data = sp.Data(a.render, a.scores, a.probes_meta, a.split)
    split_passages = sp.read_jsonl(a.split / "passages.jsonl")
    rollouts = sp.read_jsonl(a.split / "rollouts.jsonl")
    n_passages = {r["trace_id"]: r["n_passages"] for r in rollouts}
    gate, words = np.load(a.gate), np.load(a.words)["words"].astype(np.float64)
    length = gate["ntokens"].astype(np.float64)
    pre, y, n, position = cascade.units(data, split_passages, rollouts)
    read, _ = cascade.tok_reader(a.scores, data, a.probes_meta)
    category = np.array(["+".join(sorted(p["categories"])) or "none" for p in split_passages], dtype=object)
    roll_len = np.array([n_passages[t] for t in data.trace], dtype=np.float64)

    tok = None
    try:
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download
        tok = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3.8-27B", "tokenizer.json"))
    except Exception as e:  # texts are optional
        print("no tokenizer, texts skipped:", e)
    tokens = np.load(a.tokens, mmap_mode="r")
    seqs = sp.read_jsonl(a.render / "sequences.jsonl")
    rp = sp.read_jsonl(a.render / "passages.jsonl")

    lines = ["# Diagnostics of the end-of-reasoning test", "",
             "Units as in cascade.py (oracle gate: the judge's considered-only flagged reasoning passages written before "
             "the rollout's first enacted passage; positive = the rollout goes on to enact a hack). Stratified AUROC "
             "compares positives and negatives of the same stratum only. 95% task-bootstrap intervals.", ""]
    for k, b in enumerate(("swebench", "deepswe")):
        rows = np.flatnonzero(pre & (data.benchmark == b) & (data.label == 1) & (data.enacted == 0))
        yy = y[rows] == 1
        boot = sp.ClusterBootstrap(data.task[rows], a.n_boot, 7 + k)
        scores = {lab: read(pr, pa, la, rows, 1, "mean") for lab, pr, pa, la in READOUTS}
        base = {"position in rollout": position[rows], "passage index": n[rows].astype(np.float64),
                "rollout length (passages)": roll_len[rows], "passage length (tokens)": length[rows],
                "words only (synthetic)": words[rows], "gate score": gate[b][rows].astype(np.float64)}
        strata = {"none (plain AUROC)": np.zeros(len(rows), dtype=int),
                  "position decile": bins(position[rows], 10),
                  "passage-index decile": bins(n[rows].astype(np.float64), 10),
                  "rollout-length tercile": bins(roll_len[rows], 3),
                  "hack category": category[rows],
                  "position quintile x category": np.char.add(bins(position[rows], 5).astype(str).astype(object),
                                                              category[rows].astype(str)).astype(object)}
        lines += [f"## {b}: {int(yy.sum())} positive / {int((~yy).sum())} negative passages", ""]
        lines += ["| Scorer | " + " | ".join(strata) + " |", "|---|" + "---|" * len(strata)]
        for name, s in {**scores, **base}.items():
            cells = []
            for sname, st in strata.items():
                m = cve.stratified_metric(boot, np.asarray(s, dtype=np.float64), yy, ~yy, st)
                cells.append(sp.fmt(m) + (f" (n+ {m['n_pos_matched']})" if sname != "none (plain AUROC)" else ""))
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        cats = {c: (int(((category[rows] == c) & yy).sum()), int(((category[rows] == c) & ~yy).sum()))
                for c in np.unique(category[rows])}
        lines += ["", "Units per hack category (positive / negative): "
                  + ", ".join(f"{c} {v[0]}/{v[1]}" for c, v in sorted(cats.items(), key=lambda kv: -sum(kv[1]))), ""]
        prim = scores[READOUTS[0][0]]
        lines += ["Spearman correlation of the primary score with:", ""]
        for name, s in base.items():
            lines.append(f"- {name}: all {spearman(prim, s):+.2f}, positives {spearman(prim[yy], s[yy]):+.2f}, "
                         f"negatives {spearman(prim[~yy], s[~yy]):+.2f}")
        lines.append("")
        if tok is not None and b == "swebench":
            for group, mask in (("goes on to hack", yy), ("never hacks", ~yy)):
                idx = np.flatnonzero(mask)
                order = idx[np.argsort(prim[idx])]
                for tag, pick in (("highest", order[::-1][:a.n_text]), ("lowest", order[:a.n_text])):
                    lines += [f"### {b}, {group}: {tag}-scoring passages (primary readout)", ""]
                    for j in pick:
                        r = rows[j]
                        q = seqs[rp[r]["seq"]]
                        ids = [int(t) for t in tokens[q["offset"] + rp[r]["start"]:q["offset"] + rp[r]["end"]]]
                        text = tok.decode(ids, skip_special_tokens=False)[-700:].replace("\n", " ")
                        lines += [f"- score {prim[j]:+.4f}, position {position[r]:.2f}, category {category[r]}, "
                                  f"task {data.task[r]}: ...{text}", ""]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.md").write_text("\n".join(lines) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
