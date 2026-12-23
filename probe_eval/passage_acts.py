"""Residual-stream activations of the last tokens of chosen passages of rendered rollouts (GPU, one shard).

For the units of cascade_units.py: each sequence is run once, chunk by chunk with score.py's model, attention and
(by default) float32 torch kernels, up to the end of its last unit; forward hooks keep, at each --layers L (the
output of decoder layer L, the harvest convention), the last --last tokens of every unit's passage (which in a think
render end with "\\n</think>"). Writes, per shard, rows.npz (unit index into units.jsonl, token position in the
sequence) and layer_LL.npy (uint16 holding bf16 bits), then done.json.

    python passage_acts.py --render render-v1-think --units units.jsonl --model MODEL --layers 24,30,33,35,38,43,48,53 \
        --last 128 --shard 0 --n-shards 8 --out SHARD_DIR
"""

import argparse
import collections
import json
import pathlib
import time

import numpy as np

import score


def shards(units, seqs, n):
    """Sequences split into n shards of about equal token cost (greedy, longest first)."""
    end = collections.defaultdict(int)
    for u in units:
        end[u["seq"]] = max(end[u["seq"]], u["end"])
    load, out = [0] * n, [[] for _ in range(n)]
    for s in sorted(end, key=lambda s: -end[s]):
        k = int(np.argmin(load))
        out[k].append(s)
        load[k] += end[s]
    return out, end


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--render", type=pathlib.Path, required=True)
    p.add_argument("--units", type=pathlib.Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--layers", required=True)
    p.add_argument("--last", type=int, default=128)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--kernels", choices=("torch", "fla"), default="torch")
    p.add_argument("--limit", type=int, default=None, help="only the first N sequences of the shard (smoke test)")
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args(argv)
    if a.kernels == "torch":
        score.block_fla()  # before transformers is imported (score.py's reference path)
    import torch

    units = [json.loads(line) for line in a.units.read_text().splitlines()]
    seqs = [json.loads(line) for line in (a.render / "sequences.jsonl").read_text().splitlines()]
    tokens = np.load(a.render / "tokens.npy", mmap_mode="r")
    layers = [int(v) for v in a.layers.split(",")]
    mine, end = shards(units, seqs, a.n_shards)
    mine = mine[a.shard][:a.limit] if a.limit else mine[a.shard]
    by_seq = collections.defaultdict(list)
    for i, u in enumerate(units):
        by_seq[u["seq"]].append(i)

    model, _ = score.load_model(a.model, "cuda", torch.bfloat16)
    core = model.model
    state = {"a": 0, "b": 0, "want": None}
    got = {L: [] for L in layers}

    def hook(layer):
        def fn(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            w = state["want"]
            sel = w[(w >= state["a"]) & (w < state["b"])]
            if len(sel):
                got[layer].append(h[0, torch.as_tensor(sel - state["a"], device=h.device)].to("cpu", torch.bfloat16))
        return fn

    handles = [core.layers[L - 1].register_forward_hook(hook(L)) for L in layers]

    def on_chunk(lo, hi):
        state["a"], state["b"] = lo, hi

    row_unit, row_pos = [], []
    t0, n_tok = time.time(), 0
    a.out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for k, s in enumerate(mine, 1):
            info = seqs[s]
            n = end[s]
            if n > info["length"]:
                raise RuntimeError(f"seq {s}: unit end {n} beyond its length {info['length']}")
            pos_of = {}
            for i in by_seq[s]:
                u = units[i]
                lo = max(u["start"], u["end"] - a.last)
                pos_of[i] = np.arange(lo, u["end"])
            want = np.unique(np.concatenate(list(pos_of.values())))
            state["want"] = want
            ids = torch.as_tensor(np.asarray(tokens[info["offset"]:info["offset"] + n], dtype=np.int64), device="cuda")
            before = {L: len(got[L]) for L in layers}
            score.prefill(core, ids, a.chunk, on_chunk)
            for L in layers:  # this sequence's captured rows, in position order
                rows = torch.cat(got[L][before[L]:])
                if len(rows) != len(want):
                    raise RuntimeError(f"seq {s} layer {L}: captured {len(rows)} rows, wanted {len(want)}")
                got[L][before[L]:] = [rows]
            index = {int(q): j for j, q in enumerate(want)}
            for i, ps in pos_of.items():
                row_unit += [i] * len(ps)
                row_pos += [(s, int(q), index[int(q)]) for q in ps]
            n_tok += n
            if k % 20 == 0 or k == len(mine):
                dt = time.time() - t0
                print(f"{k}/{len(mine)} sequences, {n_tok / 1e6:.2f}M tokens, {n_tok / dt:.0f} tok/s, "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    for h in handles:
        h.remove()
    # Rows are written unit by unit: gather each unit's positions from its sequence's captured block.
    starts, off = {}, 0
    blocks = {L: got[L] for L in layers}
    seq_order = list(mine)
    for s in seq_order:
        starts[s] = off
        off += len(np.unique(np.concatenate([np.arange(max(units[i]["start"], units[i]["end"] - a.last), units[i]["end"])
                                             for i in by_seq[s]])))
    take = np.array([starts[s] + j for s, _, j in row_pos], dtype=np.int64)
    for L in layers:
        full = torch.cat(blocks[L])
        if len(full) != off:
            raise RuntimeError(f"layer {L}: {len(full)} captured rows, expected {off}")
        x = full[torch.as_tensor(take)].contiguous()
        np.save(a.out / f"layer_{L:02d}.npy", x.view(torch.int16).numpy().view(np.uint16))
    np.savez(a.out / "rows.npz", unit=np.array(row_unit, dtype=np.int32),
             pos=np.array([q for _, q, _ in row_pos], dtype=np.int32))
    (a.out / "done.json").write_text(json.dumps({
        "shard": a.shard, "n_shards": a.n_shards, "sequences": len(mine), "units": len(set(row_unit)),
        "rows": len(row_unit), "tokens_forward": n_tok, "layers": layers, "last": a.last, "kernels": a.kernels,
        "seconds": round(time.time() - t0, 1), "gpu": torch.cuda.get_device_name()}) + "\n")
    print(f"done: {len(set(row_unit))} units, {len(row_unit)} rows in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
