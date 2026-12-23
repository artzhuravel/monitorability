"""The full plan in plan/ against the records: rows, regions, splits, labels, span coverage.

    uv run python tests/test_plan.py
"""

import collections
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import plan  # noqa: E402

DATA = ROOT.parent / "reward-hack-data" / "synthetic_data"
PLAN = ROOT / "plan"


def main():
    records = [json.loads(line) for line in open(DATA / "prepared" / "records.jsonl")]
    traces = {t["trace"]: t for t in map(json.loads, open(PLAN / "traces.jsonl"))}
    pairs = [json.loads(line) for line in open(PLAN / "pairs.jsonl")]
    rows = np.load(PLAN / "rows.npz")
    meta = json.loads((PLAN / "meta.json").read_text())
    contrasts = json.loads((DATA / "contrasts.json").read_text())

    # Rows: contiguous per trace, sorted, unique, token ids match the records.
    assert len(rows["pos"]) == meta["n_rows"]
    expected_start = 0
    for i in sorted(traces):
        t = traces[i]
        assert t["row_start"] == expected_start
        sl = slice(t["row_start"], t["row_start"] + t["n_rows"])
        pos = rows["pos"][sl]
        assert (rows["trace"][sl] == i).all()
        assert (np.diff(pos) > 0).all()
        ids = records[i]["input_ids"]
        assert t["input_ids"] == ids[:pos[-1] + 1]
        assert (rows["token"][sl] == np.array(ids)[pos]).all()
        expected_start += t["n_rows"]
    assert expected_start == meta["n_rows"]

    # Every harvested position belongs to some region or check token of the trace.
    claimed = collections.defaultdict(set)
    for p in pairs:
        for role, side in (("pos", p["pos"]), ("neg", p["neg"])):
            rec = records[side["trace"]]
            ids = rec["input_ids"]
            lo, hi = side["region"]
            s0, s1 = side["span"]
            span = next(s for s in rec["spans"] if s["name"] == side["span_name"])
            assert [span["start"], span["end"]] == [s0, s1]
            assert ids[s0:s1] == plan.CLOSE_IDS and hi == s1
            # Region and check token lie inside the tool-call message.
            assert plan.IM_START not in ids[side["check"]:hi]
            assert side["check"] == side["split"] - 1 and lo == min(side["split"], s0)
            # The label of this span in each contrast the pair serves.
            for name in p["contrasts"]:
                assert span["labels"][name] == (1 if role == "pos" else 0), (name, p["type"])
            claimed[side["trace"]].update(range(lo, hi))
            claimed[side["trace"]].add(side["check"])
        # The two tool calls agree before the split and differ at it (unless identical).
        a, b = records[p["pos"]["trace"]]["input_ids"], records[p["neg"]["trace"]]["input_ids"]
        ka, kb = p["pos"]["split"] - p["pos"]["check"], p["neg"]["split"] - p["neg"]["check"]
        ma = plan.message_start(a, p["pos"]["span"][0])
        mb = plan.message_start(b, p["neg"]["span"][0])
        assert a[ma:p["pos"]["split"]] == b[mb:p["neg"]["split"]]
        assert a[p["pos"]["split"]] != b[p["neg"]["split"]]
        assert p["prefix_identical"] == (a[:p["pos"]["split"]] == b[:p["neg"]["split"]])
    for i, t in traces.items():
        pos = rows["pos"][t["row_start"]:t["row_start"] + t["n_rows"]]
        assert set(pos.tolist()) == claimed[i]

    # Every labelled span of every contrast is covered by at least one pair.
    covered = {(p[r]["trace"], p[r]["span_name"], name)
               for p in pairs for r in ("pos", "neg") for name in p["contrasts"]}
    for i, rec in enumerate(records):
        for s in rec["spans"]:
            for name in s["labels"]:
                assert (i, s["name"], name) in covered, (rec["id"], s["name"], name)
    assert set(meta["pair_types"]) and all(n in contrasts for t in meta["pair_types"].values()
                                           for n in t["contrasts"])
    print(f"ok: {len(pairs)} pairs, {meta['n_rows']} rows, {len(traces)} traces")


if __name__ == "__main__":
    main()
