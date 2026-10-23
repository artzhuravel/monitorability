"""Read harvested activations, and check them after extraction.

Library use:
    from acts import Acts
    a = Acts("plan", "acts")
    pair = a.pairs[0]
    rows = a.rows(pair["pos"], "region")          # row indices into the layer files
    x = a.layer(40, rows)                         # float32 tensor (len(rows), hidden)

Parts of a side ("pos" or "neg" of a pair):
    region  split .. end of the span (divergence plus the 6 closing tokens)
    close   the 6 closing tokens only
    body    region without the 6 closing tokens (may be empty)
    check   the last token both tool calls share

CLI (on the pod, after extract.py):
    python acts.py check --plan plan --acts acts
"""

import argparse
import json
import pathlib

import numpy as np
import torch


class Acts:
    def __init__(self, plan, acts):
        self.plan, self.acts = pathlib.Path(plan), pathlib.Path(acts)
        self.meta = json.loads((self.plan / "meta.json").read_text())
        self.traces = {t["trace"]: t for t in map(json.loads, open(self.plan / "traces.jsonl"))}
        self.pairs = [json.loads(line) for line in open(self.plan / "pairs.jsonl")]
        self.pos = np.load(self.plan / "rows.npz")["pos"]
        self._layers = {}

    def rows(self, side, part="region"):
        lo, hi = side["region"]
        start = side["span"][0]
        wanted = {
            "region": range(lo, hi),
            "close": range(start, hi),
            "body": range(lo, start),
            "check": [side["check"]],
        }[part]
        return self.rows_at(side["trace"], wanted)

    def rows_at(self, trace, positions):
        t = self.traces[trace]
        own = self.pos[t["row_start"]:t["row_start"] + t["n_rows"]]
        positions = np.asarray(list(positions), dtype=own.dtype)
        idx = np.searchsorted(own, positions)
        if (idx >= len(own)).any() or (own[np.minimum(idx, len(own) - 1)] != positions).any():
            raise KeyError(f"trace {trace}: positions not harvested")
        return t["row_start"] + idx

    def raw(self, layer):
        if layer not in self._layers:
            self._layers[layer] = np.load(self.acts / f"layer_{layer:02d}.npy", mmap_mode="r")
        return self._layers[layer]

    def layer(self, layer, rows, dtype=torch.float32):
        bits = np.ascontiguousarray(self.raw(layer)[np.asarray(rows)])
        return torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16).to(dtype)


def check(a, n_pairs, layers):
    done_path = a.acts / "done.npy"
    done = np.load(done_path)
    print(f"traces done: {int(done.sum())}/{len(done)}")
    complete = bool(done.all())
    layers = layers or list(range(a.meta["n_stored_layers"]))

    # Every row was written: a never-written row is all zeros at every layer.
    for layer in (0, layers[-1]):
        norms = a.layer(layer, np.arange(a.meta["n_rows"])).norm(dim=1)
        bad = int((norms == 0).sum()) + int(torch.isnan(norms).sum())
        complete = complete and bad == 0
        print(f"layer {layer:2d}: {int((norms == 0).sum())} zero rows, "
              f"{int(torch.isnan(norms).sum())} NaN rows, median norm {norms.median():.2f}")
    if not complete:
        print("INCOMPLETE: unfinished traces or unwritten rows")
        return False

    # The token before the split saw the same context in both traces, so its
    # activations must match (up to kernel nondeterminism).
    same = [p for p in a.pairs if p["prefix_identical"]]
    rng = np.random.default_rng(0)
    sample = [same[i] for i in rng.choice(len(same), size=min(n_pairs, len(same)), replace=False)]
    ra = np.array([a.rows(p["pos"], "check")[0] for p in sample])
    rb = np.array([a.rows(p["neg"], "check")[0] for p in sample])
    print(f"check token, {len(sample)} pairs: max |a-b| / |a| per layer")
    worst = 0.0
    for layer in layers:
        xa, xb = a.layer(layer, ra), a.layer(layer, rb)
        rel = ((xa - xb).norm(dim=1) / xa.norm(dim=1).clamp_min(1e-6)).max().item()
        worst = max(worst, rel)
        print(f"  layer {layer:2d}: {rel:.2e}")
    # bf16 has ~3 significant digits; anything near 1 means misaligned rows.
    print("OK" if worst < 0.05 else "MISMATCH: rows do not line up with positions")
    return worst < 0.05


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="sanity-check an extraction")
    c.add_argument("--plan", type=pathlib.Path, required=True)
    c.add_argument("--acts", type=pathlib.Path, required=True)
    c.add_argument("--pairs", type=int, default=200)
    c.add_argument("--layers", type=int, nargs="*")
    args = p.parse_args(argv)
    ok = check(Acts(args.plan, args.acts), args.pairs, args.layers)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
