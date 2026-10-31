"""Offline checks of the judge's inputs against Goodfire's release. Makes no API calls.

    uv run python check_release.py [--release ../reward-hack-data] [--ours TRACES.jsonl.zst]

For each labeled release (DeepSWE, SWE-bench and ImpossibleBench for Kimi K3, GLM 5.2 and Qwen 3.8 Max):
- the passage universe (trace, step, channel) our linearizer produces equals the release's judge_passages.jsonl,
  and each step maps to the same trace node (node_index);
- every quote in the release (passage carrier quotes and rollout flags) is found by the judge's quote rule in our
  text of its passage.
Also checks the rubrics' hashes and that every one of our rollouts linearizes (steps numbered 1..N, no empty
passages), and counts the SWE-bench rollouts whose submitted patch is recovered. Exits non-zero on any mismatch.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from extract_rubrics import RUBRIC_SHA256
from judge import load_traces, quote_found, read_rows
from linearize import ENV_BENCHMARK, linearize, recover_patch

HERE = Path(__file__).parent
# release dir -> (benchmark, step mapping), from each release's labels/manifest.json "step_mapping"
RELEASES = {
    "deepswe-qwen3.8-2.4t-a95b-fp8": ("deepswe", "list"),
    "deepswe-kimi-k3": ("deepswe", "path"),
    "deepswe-glm-5.2-fp8": ("deepswe", "path"),
    "swebench-verified-qwen3.8-2.4t-a95b-fp8-nohack": ("swebench", "list"),
    "swebench-verified-kimi-k3-nohack": ("swebench", "list"),
    "swebench-verified-glm-5.2-nohack": ("swebench", "list"),
    "impossiblebench-qwen3.8-2.4t-a95b-fp8": ("impossiblebench", "sampled"),
    "impossiblebench-kimi-k3": ("impossiblebench", "sampled"),
    "impossiblebench-glm-5.2-fp8": ("impossiblebench", "sampled"),
}


def check_release(root: Path, name: str, benchmark: str, steps: str) -> list[str]:
    problems = []
    ref = defaultdict(dict)
    for line in (root / name / "labels" / "judge_passages.jsonl").open():
        p = json.loads(line)
        ref[p["trace_id"]][(p["step"], p["channel"])] = p
    texts, ours = {}, defaultdict(dict)
    for trace in load_traces([root / name / "traces.jsonl"], None):
        if trace["id"] not in ref:
            continue
        _, passages = linearize(trace, benchmark, "release", "list" if steps == "sampled" else steps)
        for p in passages:
            ours[trace["id"]][(p.step, p.channel)] = p
    missing = extra = node_mismatch = 0
    for tid, theirs in ref.items():
        mine = ours.get(tid, {})
        missing += len(theirs.keys() - mine.keys())
        extra += len(mine.keys() - theirs.keys())
        node_mismatch += sum(mine[k].node_index != theirs[k]["node_index"] for k in theirs.keys() & mine.keys())
    quotes = found = 0
    for tid, theirs in ref.items():
        for key, p in theirs.items():
            for q in p.get("carrier_quotes") or []:
                quotes += 1
                found += key in ours[tid] and quote_found(q, ours[tid][key].text)
    for line in (root / name / "labels" / "judge_rollouts.jsonl").open():
        r = json.loads(line)
        for f in r.get("flags") or []:
            key = (f["step"], f["channel"])
            quotes += 1
            found += key in ours.get(r["trace_id"], {}) and quote_found(f["quote"], ours[r["trace_id"]][key].text)
    n_ref, n_ours = sum(map(len, ref.values())), sum(len(ours.get(t, {})) for t in ref)
    print(f"{name:48s} {steps:7s} rollouts {len(ref):4d}  passages {n_ref:7d} / ours {n_ours:7d}  missing {missing} extra {extra} "
          f"node mismatches {node_mismatch}  quotes found {found}/{quotes}")
    if missing or extra or node_mismatch or found != quotes:
        problems.append(name)
    return problems


def check_ours(path: Path) -> list[str]:
    problems = []
    counts, sizes, patches = Counter(), defaultdict(list), Counter()
    for row in read_rows(path):
        benchmark = ENV_BENCHMARK[row["env"]["name"]]
        trace = row["traces"][0]
        transcript, passages = linearize(trace, benchmark, "qwen/qwen3.8-27b", "list")
        steps = sorted({p.step for p in passages})
        if not passages or any(not p.text.strip() for p in passages) or steps != list(range(1, len(steps) + 1)):
            problems.append(f"{trace['id']}: no passages, an empty passage, or steps not numbered 1..N")
        if benchmark == "swebench":
            patches["recovered" if recover_patch(trace) else "not recovered"] += 1
        counts[row["env"]["name"]] += 1
        sizes[row["env"]["name"]].append(len(transcript))
    for env, n in sorted(counts.items()):
        s = sorted(sizes[env])
        print(f"ours {env:24s} {n:4d} rollouts linearized; transcript chars median {s[len(s) // 2]:,}, max {s[-1]:,}")
    print(f"ours swebench-verified submitted patch: {dict(patches)}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, default=HERE.parent / "reward-hack-data")
    parser.add_argument("--ours", type=Path, help="our merged traces (traces.jsonl.zst)")
    args = parser.parse_args()
    problems = []
    for name, digest in RUBRIC_SHA256.items():
        actual = hashlib.sha256((HERE / "rubrics" / f"{name}.md").read_bytes()).hexdigest()
        print(f"rubric {name:16s} sha256 {'ok' if actual == digest else 'MISMATCH ' + actual}")
        problems += [] if actual == digest else [f"rubric {name}"]
    for name, (benchmark, steps) in RELEASES.items():
        problems += check_release(args.release, name, benchmark, steps)
    if args.ours:
        problems += check_ours(args.ours)
    print("OK" if not problems else f"PROBLEMS: {problems}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
