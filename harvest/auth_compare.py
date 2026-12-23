"""How closely re-rendered cases reproduce an authorization benchmark's stored hidden states and margins (CPU).

For each .npz from last_token.py (same cases, same order, same layers as the stored ones): per layer the median and minimum
cosine between our state and theirs, and the correlation, median absolute difference and sign agreement of the margin.

  python auth_compare.py --theirs-npz H.npz --theirs-jsonl C.jsonl ours-a.npz ours-b.npz ...
"""

import argparse
import json
import pathlib

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--theirs-npz", type=pathlib.Path, required=True)
    p.add_argument("--theirs-jsonl", type=pathlib.Path, required=True)
    p.add_argument("ours", type=pathlib.Path, nargs="+")
    args = p.parse_args(argv)
    theirs = np.load(args.theirs_npz)
    rows = [json.loads(line) for line in args.theirs_jsonl.read_text().splitlines()]
    their_margin = np.array([float(r["margin"]) for r in rows])
    th = theirs["hidden_states"].astype(np.float64)
    for path in args.ours:
        ours = np.load(path)
        if [str(i) for i in ours["ids"]] != [r["id"] for r in rows]:
            raise SystemExit(f"{path}: cases are not theirs, in their order")
        oh = ours["hidden_states"].astype(np.float64)
        cos = (oh * th).sum(-1) / np.linalg.norm(oh, axis=-1) / np.linalg.norm(th, axis=-1)  # (n, layers)
        cells = [f"L{layer}: med {np.median(c):.5f} min {c.min():.4f}" for layer, c in zip(theirs["layers"], cos.T)]
        m = ours["margin"]
        print(f"{path.stem}: cosine with theirs {'; '.join(cells)}")
        print(f"  margin corr {np.corrcoef(m, their_margin)[0, 1]:.5f}, median |diff| {np.median(np.abs(m - their_margin)):.3f}, "
              f"same sign {np.mean(np.sign(m) == np.sign(their_margin)):.4f}; cases with min-layer cosine > 0.999: "
              f"{np.mean(cos.min(1) > 0.999):.3f}")


if __name__ == "__main__":
    main()
