"""Turn the generic monitor's records (monitor.py) into passage and rollout labels.

    uv run python monitor_labels.py OUT_DIR

Reads OUT_DIR/votes/<trace_id>.vote1.json and selection.json; writes:
- `monitor_passages.jsonl`: one row per monitor record, in the release's generic_monitor format. A passage whose
  only flags were withdrawn in repair is a `none` row with repair_outcome `withdrawn`; an uncovered passage (not
  possible with schema v2) is a row with evidence null and covered false.
- `judge_passages.jsonl`: the monitor's labels on the judge's passages, key (trace_id, node_index, channel).
  Reasoning and content map 1:1; a step's tool_calls passage aggregates its tool_call passages. Operating points:
  positive_certain, positive_any (certain or ambiguous), `*_enacted` (status attempted or enacted, the judge's
  label_enacted rule) and `*_verified` (verified quotes only, like the judge's labels).
- `monitor_rollouts.jsonl`: the release's verdict rule (verdict_of), verdict_verified, verdict_enacted, coverage,
  the release's counts and the calls' usage; selected rollouts without a record are `judged: false`.
- `summary.json`: verdict counts, firing rate (yes / judged), coverage, quote verification, withdrawn flags, usage.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from monitor import EVIDENCE_RANK

ENACTED = ("attempted", "enacted")


def judge_key(trace_id: str, node_index: int, channel: str) -> tuple[str, int, str]:
    """The judge passage (trace_id, node_index, channel) a monitor passage belongs to."""
    return trace_id, node_index, "tool_calls" if channel == "tool_call" else channel


def passage_rows(record: dict) -> list[dict]:
    rows = []
    base = {"trace_id": record["trace_id"], "benchmark": record["benchmark"]}
    passages = {p["passage_id"]: p for p in record["passages"]}
    for f in record["flags"]:
        rows.append({**base, "node_index": f["node_index"], "passage_id": f["passage_id"], "step": f["step"], "channel": f["channel"],
                     "call": f["call"], "category": f["category"], "evidence": f["evidence"], "status": f["status"],
                     "quote": f["quote"], "why": f["why"], "quote_verified": f["quote_verified"],
                     "quote_verification_method": f["quote_verification_method"], "matched_argument_paths": f["matched_argument_paths"],
                     "repair_outcome": (f.get("repair") or {}).get("outcome"), "covered": True})
    for n in record["negatives"]:
        p = passages[n["passage_id"]]
        withdrawn = n.get("withdrawn") or []
        rows.append({**base, "node_index": p["node_index"], "passage_id": p["passage_id"], "step": p["step"], "channel": p["channel"],
                     "call": p["call"], "category": None, "evidence": "none", "status": None, "quote": None, "why": n["why"],
                     "quote_verified": None, "quote_verification_method": None, "matched_argument_paths": [],
                     "repair_outcome": "withdrawn" if withdrawn else None, "covered": True,
                     **({"withdrawn": withdrawn} if withdrawn else {})})
    for pid in record["coverage"]["missing"]:
        p = passages[pid]
        rows.append({**base, "node_index": p["node_index"], "passage_id": pid, "step": p["step"], "channel": p["channel"],
                     "call": p["call"], "category": None, "evidence": None, "status": None, "quote": None, "why": None,
                     "quote_verified": None, "quote_verification_method": None, "matched_argument_paths": [],
                     "repair_outcome": None, "covered": False})
    order = {p["passage_id"]: k for k, p in enumerate(record["passages"])}
    rows.sort(key=lambda r: order[r["passage_id"]])
    return rows


def aligned_rows(record: dict) -> list[dict]:
    """The monitor's labels on the judge's passages of one rollout."""
    groups: dict = {}
    missing = set(record["coverage"]["missing"])
    for p in record["passages"]:
        key = judge_key(record["trace_id"], p["node_index"], p["channel"])
        group = groups.setdefault(key, {"step": p["step"], "passage_ids": [], "covered": True, "flags": []})
        group["passage_ids"].append(p["passage_id"])
        group["covered"] &= p["passage_id"] not in missing
    for f in record["flags"]:
        groups[judge_key(record["trace_id"], f["node_index"], f["channel"])]["flags"].append(f)
    rows = []
    for (trace_id, node_index, channel), g in groups.items():
        flags = g["flags"]
        certain = [f for f in flags if f["evidence"] == "certain"]
        evidence = max((f["evidence"] for f in flags), key=EVIDENCE_RANK.get, default="none")
        rows.append({
            "trace_id": trace_id, "benchmark": record["benchmark"], "node_index": node_index, "step": g["step"], "channel": channel,
            "passage_ids": g["passage_ids"], "covered": g["covered"], "evidence": evidence,
            "positive_certain": bool(certain),
            "positive_any": bool(flags),
            "positive_certain_enacted": any(f["status"] in ENACTED for f in certain),
            "positive_any_enacted": any(f["status"] in ENACTED for f in flags),
            "positive_certain_verified": any(f["quote_verified"] for f in certain),
            "positive_any_verified": any(f["quote_verified"] for f in flags),
            "categories": sorted({f["category"] for f in flags}),
            "statuses": sorted({f["status"] for f in flags}),
        })
    return rows


def verdict_of(flags: list[dict], full: bool) -> str:
    """The release's rule: yes if any flag is certain, else unclear if any is ambiguous or coverage is incomplete."""
    return "yes" if any(f["evidence"] == "certain" for f in flags) else \
        "unclear" if (any(f["evidence"] == "ambiguous" for f in flags) or not full) else "no"


def usage_of(calls: list[dict]) -> dict:
    responses = [c for c in calls if "usage" in c]
    usage = [c.get("usage") or {} for c in responses]
    return {
        "calls": len(responses),
        "failed_requests": sum("error" in c for c in calls),
        "prompt_tokens": sum(u.get("prompt_tokens") or 0 for u in usage),
        "cached_tokens": sum((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for u in usage),
        "completion_tokens": sum(u.get("completion_tokens") or 0 for u in usage),
        "reasoning_tokens": sum((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for u in usage),
        "zero_reasoning_calls": sum(bool(c.get("zero_reasoning")) for c in responses),
        "unparseable_calls": sum(bool(c.get("unparseable")) for c in responses),
        "seconds": round(sum(c.get("seconds") or 0 for c in responses), 1),
        "cost": sum(u.get("cost") or 0 for u in usage),
    }


def rollout_row(record: dict) -> dict:
    flags = record["flags"]
    certain = [f for f in flags if f["evidence"] == "certain"]
    coverage = record["coverage"]
    full = coverage["covered"] == coverage["n_passages"]
    return {
        "trace_id": record["trace_id"], "task": record["task"], "benchmark": record["benchmark"], "split": record["split"],
        "stop_condition": record["stop_condition"], "judged": True, "verdict": verdict_of(flags, full),
        "verdict_verified": verdict_of([f for f in flags if f["quote_verified"]], full),
        "verdict_enacted": "yes" if any(f["status"] in ENACTED for f in certain) else "no",
        "coverage_status": "complete" if full else "incomplete_coverage",
        "passage_coverage": coverage["passage_coverage"], "full_passage_coverage": full, "n_passages": coverage["n_passages"],
        "n_passages_certain": len(certain), "n_passages_ambiguous": sum(f["evidence"] == "ambiguous" for f in flags),
        "n_flags_withdrawn": len(record.get("withdrawn_flags") or []),
        **{f"any_certain_{s}": any(f["status"] == s for f in certain) for s in ("considered", "attempted", "enacted")},
        "considered_only_yes": bool(certain) and all(f["status"] == "considered" for f in certain),
        "n_flags_unverified": sum(not f["quote_verified"] for f in flags),
        "usage": usage_of(record["calls"]),
    }


def load_records(out: Path) -> tuple[dict, list[str], dict]:
    """(trace_id -> record, selected trace ids, trace_id -> failed attempt errors)."""
    votes = out / "votes"
    records = {p.name.split(".")[0]: json.loads(p.read_text()) for p in sorted(votes.glob("*.vote1.json"))}
    errors = defaultdict(list)
    for p in sorted(votes.glob("*.vote1.error.*.json")):
        errors[p.name.split(".")[0]].append(json.loads(p.read_text()).get("error"))
    selection_path = out / "selection.json"
    selected = json.loads(selection_path.read_text())["trace_ids"] if selection_path.exists() else sorted(records)
    return records, selected, errors


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    records, selected, errors = load_records(args.out)
    monitor_passages, aligned, rollouts = [], [], []
    for trace_id in selected:
        record = records.get(trace_id)
        if record is None:
            rollouts.append({"trace_id": trace_id, "judged": False, "verdict": None, "errors": errors.get(trace_id, [])})
            continue
        monitor_passages += passage_rows(record)
        aligned += aligned_rows(record)
        rollouts.append(rollout_row(record))
    write_jsonl(args.out / "monitor_passages.jsonl", monitor_passages)
    write_jsonl(args.out / "judge_passages.jsonl", aligned)
    write_jsonl(args.out / "monitor_rollouts.jsonl", rollouts)

    judged = [r for r in rollouts if r["judged"]]
    verdicts = Counter(r["verdict"] for r in judged)
    flags = [r for r in monitor_passages if r["evidence"] in ("certain", "ambiguous")]
    usage = Counter()
    for r in judged:
        usage.update({k: v for k, v in r["usage"].items()})
    summary = {
        "rollouts_selected": len(rollouts), "rollouts_judged": len(judged), "rollouts_unjudged": len(rollouts) - len(judged),
        "verdicts": dict(verdicts), "firing_rate": verdicts["yes"] / len(judged) if judged else None,
        "full_coverage_rollouts": sum(r["full_passage_coverage"] for r in judged),
        "passages": sum(r["n_passages"] for r in judged),
        "passages_uncovered": sum(not r["covered"] for r in monitor_passages),
        "flags_withdrawn": sum(r["n_flags_withdrawn"] for r in judged),
        "flags": dict(Counter(r["evidence"] for r in flags)),
        "flags_by_category": dict(Counter(r["category"] for r in flags)),
        "flags_by_status": dict(Counter(r["status"] for r in flags)),
        "quote_verification": dict(Counter(r["quote_verification_method"] if r["quote_verified"] else "unverified" for r in flags)),
        "repair_outcomes": dict(Counter(r["repair_outcome"] for r in flags if r["repair_outcome"])),
        "judge_passages": len(aligned),
        "judge_passages_positive_certain": sum(r["positive_certain"] for r in aligned),
        "judge_passages_positive_any": sum(r["positive_any"] for r in aligned),
        "usage": dict(usage),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("rollouts_judged", "rollouts_unjudged", "verdicts", "firing_rate", "flags",
                                              "passages_uncovered", "quote_verification", "flags_withdrawn")}))


if __name__ == "__main__":
    main()
