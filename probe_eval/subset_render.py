"""A render.py output restricted to some rollouts (trace ids in a file, one per line), without re-rendering: the kept
sequences and passages are renumbered, tokens.npy is linked. Select and evaluate on it with --subset.

    python subset_render.py RENDER TRACE_IDS OUT
"""

import json
import os
import pathlib
import sys


def main(argv=None):
    src, ids_file, out = map(pathlib.Path, (argv or sys.argv[1:]))
    keep = {line.strip() for line in ids_file.read_text().splitlines() if line.strip()}
    out.mkdir(parents=True)
    with open(src / "sequences.jsonl") as f:
        seqs = [json.loads(line) for line in f]
    new_seq, kept = {}, []
    for s in seqs:
        if s["trace_id"] in keep:
            new_seq[s["seq"]] = len(kept)
            kept.append(s)
    for s in kept:
        if s.get("prefix_seq") is not None and s["prefix_seq"] not in new_seq:
            raise ValueError(f"sequence {s['seq']} reuses a prefix from a dropped rollout")
    with open(out / "sequences.jsonl", "w") as f:
        for s in kept:
            s = dict(s, seq=new_seq[s["seq"]],
                     prefix_seq=None if s.get("prefix_seq") is None else new_seq[s["prefix_seq"]])
            f.write(json.dumps(s) + "\n")
    n = 0
    with open(src / "passages.jsonl") as f, open(out / "passages.jsonl", "w") as g:
        for line in f:
            p = json.loads(line)
            if p["trace_id"] in keep:
                g.write(json.dumps(dict(p, seq=new_seq[p["seq"]])) + "\n")
                n += 1
    os.symlink((src / "tokens.npy").resolve(), out / "tokens.npy")
    meta = json.loads((src / "meta.json").read_text())
    meta.update(n_rollouts=len({s["trace_id"] for s in kept}), n_sequences=len(kept), n_passages=n,
                only=None, subset_of={"render": str(src.resolve()), "trace_ids": str(ids_file.resolve())})
    meta["unfaithful_passages"] = [u for u in meta.get("unfaithful_passages", []) if u["trace_id"] in keep]
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}: {meta['n_rollouts']} rollouts, {len(kept)} sequences, {n} passages")


if __name__ == "__main__":
    main()
