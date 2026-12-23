"""A copy of a render.py output whose reasoning passages also cover the `\\n</think>` that closes them (+2 tokens), so
score.py's per-token outputs reach the end of the thinking, where end-of-reasoning probes are read. The tokens,
sequences and passage keys are unchanged (tokens.npy and sequences.jsonl are linked, not copied).

    python think_render.py RENDER OUT
"""

import json
import os
import pathlib
import sys

import numpy as np

THINK_END = [198, 248069]  # "\n", "</think>" in the Qwen3 tokenizer


def main(argv=None):
    src, out = map(pathlib.Path, (argv or sys.argv[1:]))
    out.mkdir(parents=True)
    tokens = np.load(src / "tokens.npy", mmap_mode="r")
    with open(src / "sequences.jsonl") as f:
        seqs = [json.loads(line) for line in f]
    n = 0
    with open(src / "passages.jsonl") as f, open(out / "passages.jsonl", "w") as g:
        for line in f:
            p = json.loads(line)
            if p["channel"] == "reasoning":
                s = seqs[p["seq"]]
                at = s["offset"] + p["end"]
                if p["end"] + 2 > s["length"] or [int(t) for t in tokens[at:at + 2]] != THINK_END:
                    raise ValueError(f"reasoning passage {p['trace_id']}/{p['node_index']} is not followed by \\n</think>")
                p["end"] += 2
                n += 1
            g.write(json.dumps(p) + "\n")
    for name in ("tokens.npy", "sequences.jsonl", "checks.jsonl"):
        if (src / name).exists():
            os.symlink((src / name).resolve(), out / name)
    meta = json.loads((src / "meta.json").read_text())
    meta["think_render"] = {"from": str(src.resolve()), "reasoning_passages_extended": n, "tokens_added_each": 2}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}: {n} reasoning passages extended by \\n</think>")


if __name__ == "__main__":
    main()
