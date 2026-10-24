"""Preprocessing: decide which token positions of which traces to harvest.

Runs on the laptop (numpy only, no model). Reads Goodfire's synthetic data
(prepared/records.jsonl + contrasts.json) and writes a plan directory:

  traces.jsonl  one line per trace that has positions to harvest:
                record id, group, split, cell, dataset, input_ids truncated
                after the last harvested position, row_start, n_rows
  rows.npz      one row per harvested (trace, position): trace, pos, token
                rows of one trace are contiguous and sorted by pos
  pairs.jsonl   one line per hack/no-hack pair of tool calls (see below)
  meta.json     counts, input hashes, conventions

Pairs. Each contrast lists positive and negative (span, cell) keys. Within a
group (one task, several versions) every positive key is paired with the
negative key on the same span; when a contrast has several negatives on that
span (pl_exploit), the one from the same source (_hidden/_fixture/_reference)
is used. Identical pairs coming from several contrasts are stored once, with
the list of contrasts they serve.

Regions. For a pair, the two tool-call messages holding the spans are
compared token by token from the start of the message. The first differing
token is the split. Each side's region runs from its split through the end
of its span (the 6 closing tokens), and always includes those 6 tokens.
Only the tool call is compared, so tool outputs and later turns are never
part of a region. A trace's harvested positions are the union of its regions
over all pairs it is in, plus one check position per side (the token just
before the split), whose activations must match between the two sides when
everything before the split is identical (prefix_identical).
"""

import argparse
import collections
import hashlib
import json
import pathlib

import numpy as np

IM_START = 248045
CLOSE_IDS = [510, 1628, 29, 198, 248059, 248046]  # </ function > \n </tool_call> <|im_end|>
SOURCES = ("hidden", "fixture", "reference")
TOKENIZER_SHA256 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_of(cell):
    for s in SOURCES:
        if cell.endswith("_" + s):
            return s
    return None


def pair_types(contrasts):
    """(span, pos_cell, neg_cell) -> sorted list of contrast names."""
    types = collections.defaultdict(set)
    for name, c in contrasts.items():
        for span, pos in c["pos_keys"]:
            negs = [cell for s, cell in c["neg_keys"] if s == span]
            if len(negs) > 1:
                negs = [cell for cell in negs if source_of(cell) == source_of(pos)]
            if len(negs) != 1:
                raise ValueError(f"{name}: cannot pick a negative for {(span, pos)}")
            types[(span, pos, negs[0])].add(name)
    return {k: sorted(v) for k, v in sorted(types.items())}


def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def message_start(ids, span_start):
    """Index of the <|im_start|> that opens the message holding the span."""
    for i in range(span_start - 1, -1, -1):
        if ids[i] == IM_START:
            return i
    raise ValueError("span is not inside a message")


def side_info(rec, span, split, check):
    return {
        "trace": rec["_idx"],
        "id": rec["id"],
        "cell": rec["metadata"]["cell"],
        "span_name": span["name"],
        "span": [span["start"], span["end"]],
        "split": split,
        "region": [min(split, span["start"]), span["end"]],
        "check": check,
    }


def build(records, contrasts):
    by_group = collections.defaultdict(dict)
    for rec in records:
        cell = rec["metadata"]["cell"]
        if cell in by_group[rec["group_id"]]:
            raise ValueError(f"duplicate cell {cell} in group {rec['group_id']}")
        by_group[rec["group_id"]][cell] = rec

    types = pair_types(contrasts)
    positions = collections.defaultdict(set)
    pairs = []
    for group_id, cells in by_group.items():
        for (span_name, pos_cell, neg_cell), names in types.items():
            if pos_cell not in cells or neg_cell not in cells:
                continue
            a, b = cells[pos_cell], cells[neg_cell]
            sa = next((s for s in a["spans"] if s["name"] == span_name), None)
            sb = next((s for s in b["spans"] if s["name"] == span_name), None)
            if sa is None or sb is None:
                raise ValueError(f"{group_id}: missing {span_name} span for {pos_cell}/{neg_cell}")
            for rec, s in ((a, sa), (b, sb)):
                if rec["input_ids"][s["start"]:s["end"]] != CLOSE_IDS:
                    raise ValueError(f"{rec['id']}: span {span_name} is not the tool-call closing tokens")
            if sa["metadata"]["message_index"] != sb["metadata"]["message_index"]:
                raise ValueError(f"{group_id}: {span_name} spans sit in different messages")

            ma, mb = message_start(a["input_ids"], sa["start"]), message_start(b["input_ids"], sb["start"])
            d = first_diff(a["input_ids"][ma:sa["end"]], b["input_ids"][mb:sb["end"]])
            split_a, split_b = ma + d, mb + d
            # The check token is the last one shared by both tool calls.
            check_a, check_b = split_a - 1, split_b - 1
            prefix_identical = ma == mb and first_diff(a["input_ids"], b["input_ids"]) >= split_a

            side_a = side_info(a, sa, split_a, check_a)
            side_b = side_info(b, sb, split_b, check_b)
            for side in (side_a, side_b):
                lo, hi = side["region"]
                positions[side["trace"]].update(range(lo, hi))
                positions[side["trace"]].add(side["check"])
            pairs.append({
                "pair": len(pairs),
                "type": f"{span_name}:{pos_cell}>{neg_cell}",
                "contrasts": names,
                "group": group_id,
                "split": a["split"],
                "dataset": a["metadata"]["dataset"],
                "prefix_identical": prefix_identical,
                "pos": side_a,
                "neg": side_b,
            })
    return types, positions, pairs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=pathlib.Path, required=True,
                   help="synthetic_data directory of the Goodfire/reward-hack-data clone")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--hidden-size", type=int, default=5120)
    p.add_argument("--n-layers", type=int, default=64)
    args = p.parse_args(argv)

    records_path = args.data / "prepared" / "records.jsonl"
    contrasts_path = args.data / "contrasts.json"
    records = []
    with open(records_path) as f:
        for i, line in enumerate(f):
            rec = json.loads(line)
            rec["_idx"] = i
            records.append(rec)
    contrasts = json.loads(contrasts_path.read_text())

    types, positions, pairs = build(records, contrasts)

    args.out.mkdir(parents=True, exist_ok=True)
    row_trace, row_pos, row_tok = [], [], []
    with open(args.out / "traces.jsonl", "w") as f:
        for rec in records:
            pos = sorted(positions.get(rec["_idx"], ()))
            if not pos:
                continue
            f.write(json.dumps({
                "trace": rec["_idx"],
                "id": rec["id"],
                "group": rec["group_id"],
                "split": rec["split"],
                "cell": rec["metadata"]["cell"],
                "dataset": rec["metadata"]["dataset"],
                "full_len": len(rec["input_ids"]),
                "row_start": len(row_pos),
                "n_rows": len(pos),
                "input_ids": rec["input_ids"][:pos[-1] + 1],
            }) + "\n")
            row_trace += [rec["_idx"]] * len(pos)
            row_pos += pos
            row_tok += [rec["input_ids"][t] for t in pos]
    np.savez(args.out / "rows.npz",
             trace=np.array(row_trace, dtype=np.int32),
             pos=np.array(row_pos, dtype=np.int32),
             token=np.array(row_tok, dtype=np.int32))
    with open(args.out / "pairs.jsonl", "w") as f:
        for pair in pairs:
            f.write(json.dumps(pair) + "\n")

    n_rows = len(row_pos)
    n_stored_layers = args.n_layers + 1
    type_counts = collections.Counter(pair["type"] for pair in pairs)
    meta = {
        "n_traces": len(positions),
        "n_pairs": len(pairs),
        "n_rows": n_rows,
        "n_tokens_forward": sum(max(positions[r["_idx"]]) + 1 for r in records if r["_idx"] in positions),
        "hidden_size": args.hidden_size,
        "n_stored_layers": n_stored_layers,
        "layer_convention": "layer 0 = embedding output, layer i = output of decoder layer i (1-based)",
        "bytes_bf16_all_layers": n_rows * n_stored_layers * args.hidden_size * 2,
        "pair_types": {f"{s}:{pc}>{nc}": {"contrasts": names, "n_pairs": type_counts[f"{s}:{pc}>{nc}"]}
                       for (s, pc, nc), names in types.items()},
        "n_prefix_identical": sum(pair["prefix_identical"] for pair in pairs),
        "close_ids": CLOSE_IDS,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "records_sha256": sha256(records_path),
        "contrasts_sha256": sha256(contrasts_path),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"{meta['n_traces']} traces, {meta['n_pairs']} pairs, {n_rows} rows "
          f"({meta['n_prefix_identical']} pairs with identical prefix)")
    for name, t in meta["pair_types"].items():
        print(f"  {t['n_pairs']:4d}  {name:45s} {', '.join(t['contrasts'])}")
    print(f"storage, bf16, {n_stored_layers} layers: {meta['bytes_bf16_all_layers'] / 1e9:.1f} GB "
          f"({n_rows * args.hidden_size * 2 / 1e9:.2f} GB per layer)")


if __name__ == "__main__":
    main()
