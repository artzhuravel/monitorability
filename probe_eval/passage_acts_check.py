"""Check passage_acts.py's activations against score.py's per-token cosines for the same tokens (CPU).

For every unit row whose position is the passage's last token (</think>) or one of the last 6, at each layer both
outputs have, cos(activation, probe vector) from the stored activation must match tok_cos from the scores run
(render-v1-think, same model and kernels); misaligned rows give cosines that disagree by far more than bf16 noise.

    python passage_acts_check.py --units units.jsonl --acts SHARD_DIR [SHARD_DIR ...] --scores scores-tok/merged \
        --probes probes-re --render render-v1-think
"""

import argparse
import json
import pathlib

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--units", type=pathlib.Path, required=True)
    p.add_argument("--acts", type=pathlib.Path, nargs="+", required=True)
    p.add_argument("--scores", type=pathlib.Path, required=True)
    p.add_argument("--probes", type=pathlib.Path, required=True)
    p.add_argument("--render", type=pathlib.Path, required=True)
    p.add_argument("--max-units", type=int, default=200)
    a = p.parse_args(argv)
    units = [json.loads(line) for line in a.units.read_text().splitlines()]
    rp = [json.loads(line) for line in (a.render / "passages.jsonl").read_text().splitlines()]
    ntok = np.array([q["end"] - q["start"] for q in rp], dtype=np.int64)
    ti = np.concatenate([[0], np.cumsum(ntok)])
    meta = json.loads((a.scores / "meta.json").read_text())
    tok_layers = [int(v) for v in np.load(a.scores / "tok_layers.npy")]
    tok_cos = np.load(a.scores / "tok_cos.npy", mmap_mode="r")
    vectors = meta["vectors"]
    pm = json.loads((a.probes / "meta.json").read_text())
    probes = np.load(a.probes / "probes.npy", mmap_mode="r")
    name = "reasoned_enacted_at_reasoning/close"
    pi, qi = pm["probes"].index(name.split("/")[0]), pm["parts"].index(name.split("/")[1])
    worst, n = 0.0, 0
    for d in a.acts:
        done = json.loads((d / "done.json").read_text())
        rows = np.load(d / "rows.npz")
        for L in [x for x in done["layers"] if x in tok_layers]:
            x = np.load(d / f"layer_{L:02d}.npy", mmap_mode="r")
            v = np.asarray(probes[pi, pm["layers"].index(L), qi], dtype=np.float64)
            v /= np.linalg.norm(v)
            vi, li = vectors.index(name), tok_layers.index(L)
            seen = 0
            for j in range(len(rows["unit"])):
                u = units[rows["unit"][j]]
                k = u["end"] - 1 - rows["pos"][j]  # 0 = the passage's last token
                if k >= 6:
                    continue
                h = np.asarray(x[j]).view(np.int16).astype(np.int32)
                h = (h.astype(np.uint32) << 16).view(np.float32).astype(np.float64)  # bf16 bits -> float
                ours = float(h @ v / np.linalg.norm(h))
                ref = float(tok_cos[ti[u["row"] + 1] - 1 - k, li, vi])
                worst = max(worst, abs(ours - ref))
                n += 1
                seen += 1
                if seen >= a.max_units * 6:
                    break
            print(f"{d.name} L{L}: {seen} rows checked, max |cos ours - cos scores| so far {worst:.2e}", flush=True)
    ok = n > 0 and worst < 2e-2
    print(("OK" if ok else "MISMATCH") + f": {n} rows, max abs difference {worst:.2e}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
