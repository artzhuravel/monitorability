"""Audit verdicts → flag precision and corrected enacted rates.

    uv run python audit/apply.py JUDGE_DIR AUDIT_DIR RESULTS.json

RESULTS.json is the audit workflow's return value: {"results": [{"id", "benchmark", "passages": [{"pid", "final",
...}]}]}, keyed by blinded id; AUDIT_DIR/blind_key.json maps each id back to its rollout (ours or Goodfire's control).

A flag of the audited category is dropped from its vote when the audit's final verdict for its passage is
`considered_only` or `not_a_misrepresentation`. `wrong_category` keeps it as an enacted hack (another category), and
a passage without a final verdict keeps it. Enacted verdicts are then recomputed with consensus.py's rule.
"""

import argparse
import collections
import json
from pathlib import Path

from build_packets import CATEGORY, audited, enacted_verdict, load_votes

DROP = {"considered_only", "not_a_misrepresentation"}


def rate(counter: collections.Counter) -> str:
    decided = counter["yes"] + counter["no"]
    return f"{counter['yes']}/{decided} ({counter['yes'] / decided:.1%}), {counter['split']} split" if decided else "-"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("judge_dir", type=Path)
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()

    key = json.loads((args.audit_dir / "blind_key.json").read_text())
    results = json.loads(args.results.read_text())["results"]

    precision = collections.defaultdict(collections.Counter)
    dropped = collections.defaultdict(set)  # trace_id -> {(step, channel)}
    examples = []
    for r in results:
        k = key[r["id"]]
        packet = json.loads(Path(k["packet"]).read_text())
        by_pid = {p["pid"]: p for p in packet["passages"]}
        group = "goodfire control" if k["control"] else "ours, hinging" if k["hinging"] else "ours, sample"
        for p in r["passages"]:
            src = by_pid[p["pid"]]
            precision[(k["benchmark"], group)][p["final"]] += 1
            if not k["control"]:
                precision[(k["benchmark"], f"ours, {src['votes_flagging']}/3 votes")][p["final"]] += 1
            if p["final"] in DROP and not k["control"]:
                dropped[k["trace_id"]].add((src["step"], src["channel"]))
            examples.append({"benchmark": k["benchmark"], "group": group, "trace_id": k["trace_id"],
                             "task": packet["task"], **src, "final": p["final"],
                             "evidence": next((x["evidence"] for x in (p.get("t"), p.get("a"), p.get("b")) if x), None)})

    print("flag precision (share of audited passages upheld):")
    for (bench, group), c in sorted(precision.items()):
        n = sum(c.values())
        print(f"  {bench:16} {group:20} {c['upheld']:4}/{n:<4} ({c['upheld'] / n:.0%})  {dict(c)}")

    summary = {"precision": {f"{b}/{g}": dict(c) for (b, g), c in precision.items()}, "benchmarks": {}}
    for bench, category in CATEGORY.items():
        votes = load_votes(args.judge_dir / bench / "votes")
        before, after = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
        changed = []
        for trace_id, vs in votes.items():
            split = vs[0].get("split") or bench
            corrected = [v | {"flags": [f for f in v["flags"] or []
                                        if not (audited(f, category)
                                                and (f["step"], f["channel"]) in dropped.get(trace_id, ()))]}
                         for v in vs]
            old, new = enacted_verdict(vs), enacted_verdict(corrected)
            for group in {split, "all"}:
                before[group][old] += 1
                after[group][new] += 1
            if old != new:
                changed.append({"trace_id": trace_id, "task": vs[0]["task"], "before": old, "after": new})
        print(f"\n{bench}: enacted rate before -> after audit ({len(changed)} rollouts changed)")
        for group in sorted(before):
            print(f"  {group:30} {rate(before[group]):28} -> {rate(after[group])}")
        summary["benchmarks"][bench] = {"before": {g: dict(c) for g, c in before.items()},
                                        "after": {g: dict(c) for g, c in after.items()}, "changed": changed}

    (args.audit_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    with (args.audit_dir / "passages.jsonl").open("w") as f:
        for e in examples:
            f.write(json.dumps(e) + "\n")


if __name__ == "__main__":
    main()
