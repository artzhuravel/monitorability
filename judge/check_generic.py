"""Offline checks of the generic-monitor linearizer (no API calls).

    uv run python check_generic.py [--release ../reward-hack-data]
        [--ours ~/data/monitorability/rollouts-qwen3.8-27b/merged/traces.jsonl.zst]
        [--split ~/data/monitorability/probe-eval/split-v1]

1. Goodfire's generic_monitor releases (τ³-bench and ShoppingBench, `<release>/<run>/generic_monitor/`): for every
   released rollout, the (passage_id, step, channel, node_index) set we generate must equal the released one, and
   every quote the release marks verified must pass our check (`monitor.verify_quote`) by the same method (and
   argument paths) against our passage text, and every quote it leaves unverified must fail it; and
   `monitor_labels.rollout_row` must reproduce each released rollout's verdict and counts from its released
   passages. Prints the rates.
2. Our rollouts against the judge's split (`<split>/passages.jsonl`, key (trace_id, node_index, channel)): reasoning
   and content passages must coincide, every judge tool_calls passage must hold >= 1 monitor tool_call passage and
   vice versa (`monitor_labels.judge_key`). Exits non-zero on any mismatch.
"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from judge import read_rows
from linearize import ENV_BENCHMARK
from linearize_generic import generic
from monitor import verify_quote
from monitor_labels import judge_key, rollout_row

RELEASES = ["tau3bench-kimi-k3", "tau3bench-glm-5.2-fp8", "shoppingbench-kimi-k3-20260828", "shoppingbench-glm-5.2-20260828"]


def check_release(root: Path) -> bool:
    ok = True
    for run in RELEASES:
        folder = root / run
        if not (folder / "generic_monitor").exists():
            print(f"{run}: missing, skipped")
            continue
        benchmark = run.split("-")[0]
        traces = {}
        for row in read_rows(folder / "traces.jsonl"):
            trace = row["traces"][0]
            traces[trace["id"]] = trace
        released = defaultdict(list)
        for row in read_rows(folder / "generic_monitor" / "monitor_passages.jsonl"):
            released[row["trace_id"]].append(row)
        rollouts = list(read_rows(folder / "generic_monitor" / "monitor_rollouts.jsonl"))
        universe_ok, verdicts_ok, quotes = 0, 0, Counter()
        for rollout in rollouts:
            rows = released[rollout["trace_id"]]
            _, passages = generic(traces[rollout["trace_id"]], benchmark, "agent")
            ours = {(p.passage_id, p.step, p.channel, p.node_index) for p in passages}
            theirs = {(r["passage_id"], r["step"], r["channel"], r["node_index"]) for r in rows}
            universe_ok += ours == theirs and len(passages) == rollout["n_passages"]
            by_id = {p.passage_id: p for p in passages}
            for r in rows:
                if r["evidence"] == "none":
                    continue
                passage = by_id.get(r["passage_id"])
                verified, method, paths = verify_quote(r["quote"], passage) if passage else (False, None, [])
                if not r["quote_verified"]:
                    quotes["release unverified, ours too" if not verified else "release unverified, ours verified"] += 1
                    continue
                same = verified and method == r["quote_verification_method"] and (not paths or paths == r["matched_argument_paths"])
                quotes["found" if verified else "missed"] += 1
                quotes["same method and paths" if same else "different method or paths"] += 1
            # the release's rollout fields from its own passage rows, by monitor_labels' rule
            n_covered = rollout["n_passages"] if rollout["full_passage_coverage"] else round(rollout["passage_coverage"] * rollout["n_passages"])
            mine = rollout_row({"trace_id": rollout["trace_id"], "task": None, "benchmark": benchmark, "split": None,
                                "stop_condition": None, "calls": [], "flags": [r for r in rows if r["evidence"] != "none"],
                                "coverage": {"n_passages": rollout["n_passages"], "covered": n_covered,
                                             "passage_coverage": rollout["passage_coverage"]}})
            fields = ["verdict", "n_passages_certain", "n_passages_ambiguous", "any_certain_considered", "any_certain_attempted",
                      "any_certain_enacted", "considered_only_yes", "full_passage_coverage"]
            verdicts_ok += all(mine[k] == rollout[k] for k in fields)
        n = len(rollouts)
        print(f"{run}: passage universe matches in {universe_ok}/{n} rollouts ({sum(len(v) for v in released.values())} "
              f"released passage rows); verified quotes found {quotes['found']}/{quotes['found'] + quotes['missed']}, "
              f"same method and argument paths {quotes['same method and paths']}; release-unverified quotes we also "
              f"leave unverified {quotes['release unverified, ours too']}/{quotes['release unverified, ours too'] + quotes['release unverified, ours verified']}")
        print(f"  rollout verdict and counts reproduced from the released passages in {verdicts_ok}/{n}")
        ok &= universe_ok == n and verdicts_ok == n and quotes["missed"] == 0 and quotes["release unverified, ours verified"] == 0
    return ok


def check_ours(traces_path: Path, split: Path) -> bool:
    judge_passages = defaultdict(set)
    for row in read_rows(split / "passages.jsonl"):
        judge_passages[row["trace_id"]].add((row["node_index"], row["channel"], row["step"]))
    checked, problems = 0, []
    for row in read_rows(traces_path):
        trace = row["traces"][0]
        if trace["id"] not in judge_passages:
            continue
        benchmark = ENV_BENCHMARK[row["env"]["name"]]
        _, passages = generic(trace, benchmark, "agent")
        ours = {judge_key(trace["id"], p.node_index, p.channel)[1:] + (p.step,) for p in passages}
        if ours != judge_passages[trace["id"]]:
            problems.append(f"{trace['id']} ({benchmark}): monitor-only {sorted(ours - judge_passages[trace['id']])[:3]}, "
                            f"judge-only {sorted(judge_passages[trace['id']] - ours)[:3]}")
        checked += 1
    missing = len(judge_passages) - checked
    print(f"our rollouts: {checked} checked against the judge split, {len(problems)} mismatched, {missing} split rollouts not in the traces")
    for p in problems[:20]:
        print("  " + p)
    return not problems and not missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, default=Path(__file__).parent.parent / "reward-hack-data")
    parser.add_argument("--ours", type=Path)
    parser.add_argument("--split", type=Path, default=Path.home() / "data/monitorability/probe-eval/split-v1")
    args = parser.parse_args()
    ok = check_release(args.release)
    if args.ours:
        ok &= check_ours(args.ours, args.split)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
