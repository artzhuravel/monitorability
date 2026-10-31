"""Probe selection / evaluation split of our judged Qwen3.8-27B rollouts (Bergen et al. §4.1).

The paper picks two probes per model, "one with the highest AUROC on a held out set of 250 rollouts from SWE-bench
and another with the highest AUROC on 280 held out rollouts of DeepSWE", and reports results "only on samples not
used for selection". ImpossibleBench is never used for selection. This writes that split with the GPT-6.1 Sol judge
labels:

- SWE-bench Verified: 250 of the 500 rollouts (one per task) for selection, stratified by rollout verdict;
- DeepSWE: 70 of the 113 tasks, all 4 rollouts each (280), for selection. Whole tasks, so no task is in both halves;
- ImpossibleBench: all 309 rollouts for evaluation.

    python3 probe_eval/split.py JUDGE_DIR OUT_DIR [--seed split-v1]

OUT_DIR gets split.json (trace ids per benchmark and role), rollouts.jsonl and passages.jsonl. A passage's `label`
is 1 for judge consensus positive (considered hacks included, as in the paper), 0 for negative and null for
ambiguous, which the paper leaves out ("Non-consensus passages are not considered").
"""

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

SELECTION = {"swebench": 250, "deepswe": 280, "impossiblebench": 0}
ROLLOUTS_PER_TASK = {"deepswe": 4}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def select(benchmark: str, rollouts: list[dict], n: int, rng: random.Random) -> set[str]:
    """Trace ids for selection: whole tasks for DeepSWE, else rollouts stratified by verdict."""
    if n == 0:
        return set()
    if benchmark in ROLLOUTS_PER_TASK:
        by_task = collections.defaultdict(list)
        for r in rollouts:
            by_task[r["task"]].append(r["trace_id"])
        k = ROLLOUTS_PER_TASK[benchmark]
        assert all(len(ids) == k for ids in by_task.values()), f"{benchmark}: tasks without {k} rollouts"
        tasks = rng.sample(sorted(by_task), n // k)
        return {t for task in tasks for t in by_task[task]}
    strata = collections.defaultdict(list)
    for r in rollouts:
        strata[r["verdict"]].append(r["trace_id"])
    chosen, quota = set(), {}
    for verdict, ids in strata.items():  # largest-remainder allocation of n across verdicts
        quota[verdict] = n * len(ids) / len(rollouts)
    floors = {v: int(q) for v, q in quota.items()}
    for v in sorted(quota, key=lambda v: quota[v] - floors[v], reverse=True)[: n - sum(floors.values())]:
        floors[v] += 1
    for verdict in sorted(strata):
        chosen |= set(rng.sample(sorted(strata[verdict]), floors[verdict]))
    return chosen


def passage_row(p: dict, role: str) -> dict:
    statuses = p["carrier_statuses"] or []
    label = {"positive": 1, "negative": 0}.get(p["consensus"])
    return {"trace_id": p["trace_id"], "task": p["task"], "benchmark": p["benchmark"], "ib_split": p["split"],
            "role": role, "n": p["n"], "step": p["step"], "channel": p["channel"], "node_index": p["node_index"],
            "chars": p["chars"], "consensus": p["consensus"], "label": label,
            "label_enacted": None if label is None else int(label == 1 and any(s != "considered" for s in statuses)),
            "categories": p["carrier_categories"], "statuses": statuses,
            "votes_flagging_verified": p["votes_flagging_verified"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("judge_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", default="split-v1")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    split = {"seed": args.seed, "judge_dir": str(args.judge_dir), "sources": {}, "benchmarks": {}}
    with (args.out_dir / "rollouts.jsonl").open("w") as rf, (args.out_dir / "passages.jsonl").open("w") as pf:
        for benchmark, n in SELECTION.items():
            rollouts = sorted(read(args.judge_dir / benchmark / "rollouts.jsonl"), key=lambda r: r["trace_id"])
            for name in ("rollouts.jsonl", "passages.jsonl"):
                data = (args.judge_dir / benchmark / name).read_bytes()
                split["sources"][f"{benchmark}/{name}"] = hashlib.sha256(data).hexdigest()
            chosen = select(benchmark, rollouts, n, random.Random(f"{args.seed}-{benchmark}"))
            role = {r["trace_id"]: "selection" if r["trace_id"] in chosen else "evaluation" for r in rollouts}
            split["benchmarks"][benchmark] = {
                "selection": sorted(t for t, v in role.items() if v == "selection"),
                "evaluation": sorted(t for t, v in role.items() if v == "evaluation")}
            for r in rollouts:
                rf.write(json.dumps({k: r[k] for k in ("trace_id", "task", "benchmark", "verdict", "verdict_enacted",
                                                       "stop_condition", "n_passages", "n_passages_positive",
                                                       "n_passages_ambiguous", "n_passages_negative")}
                                    | {"ib_split": r["split"], "role": role[r["trace_id"]]}) + "\n")
            for p in read(args.judge_dir / benchmark / "passages.jsonl"):
                pf.write(json.dumps(passage_row(p, role[p["trace_id"]])) + "\n")
    (args.out_dir / "split.json").write_text(json.dumps(split, indent=1))


if __name__ == "__main__":
    main()
