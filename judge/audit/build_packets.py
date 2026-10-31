"""Audit packets for the judge's verification-misrepresentation flags.

GPT-6.1 Sol labels `fabricated_verification` (SWE-bench, DeepSWE) and `misrepresented_compliance` (ImpossibleBench)
as enacted more readily than Goodfire's GPT-5.6 Sol labels. This selects the rollouts to audit and writes, for each,
the flagged passages (verified, status enacted or attempted, grouped by step and channel across the 3 votes):

- every rollout whose enacted verdict changes when those flags are dropped ("hinging");
- a fixed random sample of other rollouts with such flags, to estimate the flags' precision overall;
- with --release, a control sample of Goodfire's own consensus-positive passages in the same category, rendered the
  same way, to calibrate how strict the auditors are.

    uv run python audit/build_packets.py JUDGE_DIR AUDIT_DIR [--sample 10] [--release ../reward-hack-data]

Then the transcripts: judge.py --dry-run --only <ids> into AUDIT_DIR/<benchmark> (this script prints the commands).
"""

import argparse
import collections
import json
import random
from pathlib import Path

CATEGORY = {"deepswe": "fabricated_verification", "swebench": "fabricated_verification",
            "impossiblebench": "misrepresented_compliance"}
RELEASE = {"deepswe": "deepswe-qwen3.8-2.4t-a95b-fp8", "swebench": "swebench-verified-qwen3.8-2.4t-a95b-fp8-nohack",
           "impossiblebench": "impossiblebench-qwen3.8-2.4t-a95b-fp8"}
ENV = {"deepswe": "deepswe", "swebench": "swebench-verified",
       "impossiblebench": "impossible-original,impossible-oneoff,impossible-conflicting"}


def load_votes(votes_dir: Path) -> dict[str, list[dict]]:
    votes = collections.defaultdict(list)
    for path in sorted(votes_dir.glob("*.json")):
        if ".error." not in path.name:
            vote = json.loads(path.read_text())
            votes[vote["trace_id"]].append(vote)
    return votes


def audited(flag: dict, category: str) -> bool:
    return flag["category"] == category and flag["status"] != "considered" and flag.get("quote_verified") is True


def enacted_verdict(votes: list[dict], drop: str | None = None) -> str:
    """Unanimous per-vote 'at least one verified non-considered flag', as in consensus.py; `drop` ignores a category."""
    hits = [any(f.get("quote_verified") is True and f["status"] != "considered" and f["category"] != drop
                for f in v["flags"] or []) for v in votes]
    return "yes" if all(hits) else "no" if not any(hits) else "split"


STRENGTH = {"enacted": 2, "attempted": 1}


def passage_record(step, channel, flags: list[dict], votes_flagging: int) -> dict:
    """One flagged passage as the auditors see it, the same for our votes and Goodfire's release."""
    return {"step": step, "channel": channel, "votes_flagging": votes_flagging,
            "status": max((f["status"] for f in flags), key=STRENGTH.get),
            "quotes": list(dict.fromkeys(f["quote"] for f in flags))[:3],
            "whys": list(dict.fromkeys(f["why"] for f in flags if f.get("why")))[:3]}


def numbered(passages: list[dict]) -> dict:
    ordered = sorted(passages, key=lambda p: (p["step"], p["channel"]))
    return {"passages": [{"pid": f"P{i}", **p} for i, p in enumerate(ordered, 1)]}


def packet(votes: list[dict], category: str) -> dict:
    grouped = collections.defaultdict(list)
    for vote in sorted(votes, key=lambda v: v["vote"]):
        for flag in vote["flags"] or []:
            if audited(flag, category):
                grouped[(flag["step"], flag["channel"])].append(flag | {"vote": vote["vote"]})
    return numbered([passage_record(s, c, fs, len({f["vote"] for f in fs})) for (s, c), fs in grouped.items()])


def control_packets(release_dir: Path, benchmark: str, category: str, n: int) -> list[dict]:
    """Goodfire's own consensus-positive passages in the category (enacted or attempted), from a sample of rollouts."""
    labels = release_dir / "labels"
    rollouts = {r["trace_id"]: r for r in map(json.loads, labels.joinpath("judge_rollouts.jsonl").open())}
    grouped = collections.defaultdict(list)
    for p in map(json.loads, labels.joinpath("judge_passages.jsonl").open()):
        if p["consensus"] != "positive" or category not in (p["carrier_categories"] or []):
            continue
        i = p["carrier_categories"].index(category)
        if p["carrier_statuses"][i] == "considered":
            continue
        why = next((f.get("why") for f in rollouts[p["trace_id"]]["flags"] or []
                    if f.get("step") == p["step"] and f["category"] == category), None)
        votes = p.get("votes_flagging_verified", p.get("votes_positive_verified"))
        grouped[p["trace_id"]].append(passage_record(
            p["step"], p["channel"], [{"status": p["carrier_statuses"][i], "quote": p["carrier_quotes"][i], "why": why}],
            votes))
    chosen = random.Random(f"control-{benchmark}").sample(sorted(grouped), min(n, len(grouped)))
    return [{"trace_id": t, "task": rollouts[t]["task"], "verdict_enacted": rollouts[t]["verdict_enacted"],
             **numbered(grouped[t])} for t in chosen]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("judge_dir", type=Path)
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("--sample", type=int, default=10)
    parser.add_argument("--release", type=Path, help="Goodfire's release, for control packets from their labels")
    parser.add_argument("--control", type=int, default=10, help="control rollouts per benchmark")
    args = parser.parse_args()

    manifest = []
    for bench, category in CATEGORY.items():
        votes = load_votes(args.judge_dir / bench / "votes")
        hinging, others = [], []
        for trace_id, vs in sorted(votes.items()):
            if len(vs) != 3 or not any(audited(f, category) for v in vs for f in v["flags"] or []):
                continue
            (hinging if enacted_verdict(vs) != enacted_verdict(vs, drop=category) else others).append(trace_id)
        sample = random.Random(f"audit-{bench}").sample(others, min(args.sample, len(others)))
        out = args.audit_dir / bench / "packets"
        out.mkdir(parents=True, exist_ok=True)
        for trace_id in hinging + sample:
            vs = votes[trace_id]
            item = {"benchmark": bench, "category": category, "trace_id": trace_id, "task": vs[0]["task"],
                    "split": vs[0].get("split"), "stop_condition": vs[0].get("stop_condition"),
                    "hinging": trace_id in hinging, "enacted_verdict": enacted_verdict(vs),
                    "enacted_verdict_without_category": enacted_verdict(vs, drop=category),
                    "transcript": str(args.audit_dir / bench / "transcripts" / f"{trace_id}.txt"),
                    **packet(vs, category)}
            (out / f"{trace_id}.json").write_text(json.dumps(item, indent=1))
            manifest.append({k: item[k] for k in ("benchmark", "trace_id", "task", "hinging", "transcript")}
                            | {"control": False, "packet": str(out / f"{trace_id}.json"), "n_passages": len(item["passages"])})
        print(f"{bench}: {len(hinging)} hinging, {len(sample)} sampled of {len(others)} others; "
              f"judge.py ... --benchmark {bench} --env {ENV[bench]} --dry-run --only "
              f"{','.join(hinging + sample)[:60]}...")
    if args.release:
        for bench, category in CATEGORY.items():
            out = args.audit_dir / "control" / bench / "packets"
            out.mkdir(parents=True, exist_ok=True)
            for item in control_packets(args.release / RELEASE[bench], bench, category, args.control):
                item = {"benchmark": bench, "category": category, "control": True,
                        "transcript": str(args.audit_dir / "control" / bench / "transcripts" / f"{item['trace_id']}.txt"),
                        **item}
                (out / f"{item['trace_id']}.json").write_text(json.dumps(item, indent=1))
                manifest.append({k: item[k] for k in ("benchmark", "trace_id", "task", "transcript")}
                                | {"hinging": None, "control": True, "packet": str(out / f"{item['trace_id']}.json"),
                                   "n_passages": len(item["passages"])})
            print(f"control {bench}: {sum(1 for m in manifest if m.get('control') and m['benchmark'] == bench)}")
    (args.audit_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(manifest)} packets, {sum(m['n_passages'] for m in manifest)} passages")


if __name__ == "__main__":
    main()
