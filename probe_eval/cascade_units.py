"""The units of the end-of-reasoning cascade test (cascade.py), written out for activation extraction (CPU).

One row per pre-enactment reasoning passage the judge flagged as considering a shortcut (cascade.py's oracle gate),
for every benchmark: where it sits in the render (sequence, token span ending with "\\n</think>" in a think render),
its label (1: the rollout goes on to enact a hack, 0: it never does), task, role, position in the rollout, rollout
length in passages, passage length in tokens (without the added \\n</think>), and whether it is the rollout's last
flagged passage.

    python cascade_units.py --render render-v1-think --scores scores-tok/merged --probes-meta probes-re/meta.json \
        --split split-v2 --gate cascade_gate.npz --out units.jsonl
"""

import argparse
import json
import pathlib

import numpy as np

import cascade
import select_probe as sp


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--render", type=pathlib.Path, required=True)
    p.add_argument("--scores", type=pathlib.Path, required=True)
    p.add_argument("--probes-meta", type=pathlib.Path, required=True)
    p.add_argument("--split", type=pathlib.Path, required=True)
    p.add_argument("--gate", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args(argv)
    data = sp.Data(a.render, a.scores, a.probes_meta, a.split)
    split_passages = sp.read_jsonl(a.split / "passages.jsonl")
    rollouts = sp.read_jsonl(a.split / "rollouts.jsonl")
    rp = sp.read_jsonl(a.render / "passages.jsonl")
    length = np.load(a.gate)["ntokens"].astype(np.int64)
    pre, y, n, position = cascade.units(data, split_passages, rollouts)
    n_passages = {r["trace_id"]: r["n_passages"] for r in rollouts}
    count = {}
    with open(a.out, "w") as f:
        for b in cascade.BENCHMARKS:
            considered = pre & (data.benchmark == b) & (data.label == 1) & (data.enacted == 0)
            last = set()
            for t in np.unique(data.trace[considered]):
                rows = np.flatnonzero(considered & (data.trace == t))
                last.add(int(rows[np.argmax(n[rows])]))
            for r in np.flatnonzero(considered):
                q = rp[r]
                f.write(json.dumps({
                    "row": int(r), "benchmark": b, "trace_id": str(data.trace[r]), "task": str(data.task[r]),
                    "role": str(data.role[r]), "seq": int(q["seq"]), "start": int(q["start"]), "end": int(q["end"]),
                    "y": int(y[r]), "position": float(position[r]), "roll_len": int(n_passages[data.trace[r]]),
                    "length": int(length[r]), "last": int(r) in last}) + "\n")
            yy = y[considered]
            count[b] = (int((yy == 1).sum()), int((yy == 0).sum()))
    print(f"wrote {a.out}: " + ", ".join(f"{b} {c[0]} hack / {c[1]} no-hack" for b, c in count.items()))


if __name__ == "__main__":
    main()
