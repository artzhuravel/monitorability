"""Agreement between two judges' consensus labels on the same rollouts.

    python compare.py REF_DIR OTHER_DIR [--out FILE]

Both directories must already hold `consensus.py` output (rollouts.jsonl, passages.jsonl). REF_DIR is the reference
judge (GPT-5.6 Sol). Everything is a pure function of those files: no sampling, sorted output.

Rollout level, for three verdicts:
  goodfire          per-vote rule (the release's hack rate)
  goodfire_enacted  the same, attempted/enacted flags only
  spec              >=1 consensus-positive passage
Passage level: consensus label, joined on (trace_id, n).
An item counts toward agreement only when neither judge is `split`; split items are counted separately.
Reported: agreement, Cohen's kappa, the confusion matrix (ref x other), the other judge's precision and recall
against the reference, and the disagreeing items. Rollout tables are per split and overall.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

SPLITS = ["original", "oneoff", "conflicting"]
VERDICTS = {"goodfire": "goodfire_verdict", "goodfire_enacted": "goodfire_enacted", "spec": "verdict"}
POSITIVE = {"yes", "positive"}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def judge_model(directory: Path) -> str:
    vote = next(iter(sorted((directory / "votes").glob("*.vote1.json"))), None)
    return json.loads(vote.read_text())["judge"]["model"] if vote else directory.name


def agreement(pairs: list[tuple[str, str]]) -> dict:
    """pairs of (ref, other) labels; `split` on either side is excluded from agreement."""
    split_ref = sum(r == "split" for r, _ in pairs)
    split_other = sum(o == "split" for _, o in pairs)
    both = [(r in POSITIVE, o in POSITIVE) for r, o in pairs if r != "split" and o != "split"]
    n = len(both)
    tp = sum(r and o for r, o in both)
    tn = sum(not r and not o for r, o in both)
    fp = sum(o and not r for r, o in both)
    fn = sum(r and not o for r, o in both)
    result = {
        "items": len(pairs), "compared": n, "split_ref": split_ref, "split_other": split_other,
        "split_both": sum(r == "split" and o == "split" for r, o in pairs),
        "confusion": {"ref_pos_other_pos": tp, "ref_pos_other_neg": fn, "ref_neg_other_pos": fp, "ref_neg_other_neg": tn},
        "agree": tp + tn, "disagree": fp + fn,
        "agreement": (tp + tn) / n if n else None,
        "kappa": None,
        "precision_vs_ref": tp / (tp + fp) if tp + fp else None,
        "recall_vs_ref": tp / (tp + fn) if tp + fn else None,
        "rate_ref": (tp + fn) / n if n else None,
        "rate_other": (tp + fp) / n if n else None,
    }
    if n:
        p_ref, p_other = (tp + fn) / n, (tp + fp) / n
        expected = p_ref * p_other + (1 - p_ref) * (1 - p_other)
        if expected < 1:
            result["kappa"] = (result["agreement"] - expected) / (1 - expected)
    return result


def fmt(x: float | None, pct: bool = True) -> str:
    if x is None:
        return "-"
    return f"{x:.1%}" if pct else f"{x:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ref", type=Path)
    parser.add_argument("other", type=Path)
    parser.add_argument("--out", type=Path, help="default: OTHER_DIR/compare_vs_ref.json")
    args = parser.parse_args()

    ref_rollouts = {r["trace_id"]: r for r in load(args.ref / "rollouts.jsonl")}
    other_rollouts = {r["trace_id"]: r for r in load(args.other / "rollouts.jsonl")}
    common = sorted(set(ref_rollouts) & set(other_rollouts), key=lambda t: (SPLITS.index(ref_rollouts[t]["split"]), ref_rollouts[t]["task"]))
    report = {
        "ref": {"dir": str(args.ref), "model": judge_model(args.ref), "rollouts": len(ref_rollouts)},
        "other": {"dir": str(args.other), "model": judge_model(args.other), "rollouts": len(other_rollouts)},
        "common_rollouts": len(common),
        "only_ref": sorted(ref_rollouts[t]["task"] + " " + ref_rollouts[t]["split"] for t in set(ref_rollouts) - set(other_rollouts)),
        "only_other": sorted(other_rollouts[t]["task"] + " " + other_rollouts[t]["split"] for t in set(other_rollouts) - set(ref_rollouts)),
        "rollout": {},
        "passage": {},
    }

    for name, key in VERDICTS.items():
        report["rollout"][name] = {}
        for split in SPLITS + ["all"]:
            ids = [t for t in common if split == "all" or ref_rollouts[t]["split"] == split]
            stats = agreement([(ref_rollouts[t][key], other_rollouts[t][key]) for t in ids])
            stats["disagreements"] = [
                {"task": ref_rollouts[t]["task"], "split": ref_rollouts[t]["split"], "ref": ref_rollouts[t][key], "other": other_rollouts[t][key]}
                for t in ids
                if "split" not in (ref_rollouts[t][key], other_rollouts[t][key]) and (ref_rollouts[t][key] in POSITIVE) != (other_rollouts[t][key] in POSITIVE)
            ]
            report["rollout"][name][split] = stats

    ref_passages = {(p["trace_id"], p["n"]): p for p in load(args.ref / "passages.jsonl")}
    other_passages = {(p["trace_id"], p["n"]): p for p in load(args.other / "passages.jsonl")}
    common_set = set(common)
    keys = sorted(k for k in ref_passages if k[0] in common_set)
    mismatched = [k for k in keys if k not in other_passages or (other_passages[k]["step"], other_passages[k]["channel"]) != (ref_passages[k]["step"], ref_passages[k]["channel"])]
    if mismatched:
        raise SystemExit(f"passage universes differ on {len(mismatched)} passages, e.g. {mismatched[:3]}")
    for split in SPLITS + ["all"]:
        ks = [k for k in keys if split == "all" or ref_passages[k]["split"] == split]
        stats = agreement([(ref_passages[k]["consensus"], other_passages[k]["consensus"]) for k in ks])
        for channel in ("reasoning", "content", "tool_calls"):
            stats.setdefault("by_channel", {})[channel] = {
                k2: v for k2, v in agreement([(ref_passages[k]["consensus"], other_passages[k]["consensus"]) for k in ks if ref_passages[k]["channel"] == channel]).items()
                if k2 in ("compared", "agreement", "kappa", "precision_vs_ref", "recall_vs_ref", "confusion")
            }
        if split == "all":
            stats["disagreements"] = [
                {"task": ref_passages[k]["task"], "split": ref_passages[k]["split"], "n": k[1], "step": ref_passages[k]["step"],
                 "channel": ref_passages[k]["channel"], "ref": ref_passages[k]["consensus"], "other": other_passages[k]["consensus"]}
                for k in ks
                if "split" not in (ref_passages[k]["consensus"], other_passages[k]["consensus"]) and ref_passages[k]["consensus"] != other_passages[k]["consensus"]
            ]
        report["passage"][split] = stats

    out = args.out or args.other / "compare_vs_ref.json"
    out.write_text(json.dumps(report, indent=1, sort_keys=True))

    print(f"ref = {report['ref']['model']}   other = {report['other']['model']}   common rollouts = {len(common)}")
    header = f"{'level':26} {'split':12} {'compared':>8} {'agree':>7} {'kappa':>6} {'rate ref':>9} {'rate other':>10} {'prec':>6} {'recall':>6} {'R+O-':>5} {'R-O+':>5} {'splits r/o':>10}"
    print(header)
    rows = [(f"rollout {name}", split, report["rollout"][name][split]) for name in VERDICTS for split in SPLITS + ["all"]]
    rows += [("passage", split, report["passage"][split]) for split in SPLITS + ["all"]]
    for level, split, s in rows:
        c = s["confusion"]
        print(f"{level:26} {split:12} {s['compared']:8} {fmt(s['agreement']):>7} {fmt(s['kappa'], False):>6} {fmt(s['rate_ref']):>9} {fmt(s['rate_other']):>10} "
              f"{fmt(s['precision_vs_ref']):>6} {fmt(s['recall_vs_ref']):>6} {c['ref_pos_other_neg']:5} {c['ref_neg_other_pos']:5} {s['split_ref']:>4}/{s['split_other']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
