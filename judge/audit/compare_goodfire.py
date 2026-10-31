"""Our judge on Goodfire's own rollouts, against Goodfire's labels for them.

    uv run python audit/compare_goodfire.py OUT_DIR RELEASE_DIR

OUT_DIR is a judge.py output folder over a sample of RELEASE_DIR's traces, after consensus.py. Compares, on the same
rollouts: verdicts, enacted verdicts, the categories at consensus-positive passages (any status and enacted or
attempted), and passage consensus. Separates a judge effect from an agent effect in the category rates.
"""

import argparse
import collections
import json
from pathlib import Path


def rows(path: Path) -> dict[str, dict]:
    return {r["trace_id"]: r for r in map(json.loads, path.open())}


def categories(rollout: dict, enacted: bool) -> set[str]:
    return {f["category"] for f in rollout.get("flags") or [] if not enacted or f["status"] != "considered"}


def kappa(pairs: list[tuple[bool, bool]]) -> float:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("release_dir", type=Path)
    args = parser.parse_args()

    ours = rows(args.out_dir / "rollouts.jsonl")
    theirs = rows(args.release_dir / "labels" / "judge_rollouts.jsonl")
    ids = sorted(ours)
    print(f"{len(ids)} rollouts judged by both")

    for field in ("verdict", "verdict_enacted"):
        table = collections.Counter((theirs[i][field], ours[i][field]) for i in ids)
        agree = sum(n for (a, b), n in table.items() if a == b)
        print(f"\n{field}: agree {agree}/{len(ids)}  (rows Goodfire, columns ours)")
        for a in ("yes", "split", "no"):
            print(f"  {a:6} " + " ".join(f"{b}={table[(a, b)]:<3}" for b in ("yes", "split", "no")))

    for enacted in (False, True):
        label = "enacted or attempted" if enacted else "any status"
        print(f"\nrollouts with the category at a consensus-positive passage ({label}): Goodfire / ours / both")
        cats = sorted({c for i in ids for c in categories(theirs[i], enacted) | categories(ours[i], enacted)})
        for c in cats:
            g = {i for i in ids if c in categories(theirs[i], enacted)}
            o = {i for i in ids if c in categories(ours[i], enacted)}
            print(f"  {c:28} {len(g):3} / {len(o):3} / {len(g & o):3}")

    ours_p = {(p["trace_id"], p["step"], p["channel"]): p for p in map(json.loads, (args.out_dir / "passages.jsonl").open())}
    theirs_p = {(p["trace_id"], p["step"], p["channel"]): p
                for p in map(json.loads, (args.release_dir / "labels" / "judge_passages.jsonl").open())
                if p["trace_id"] in ours}
    keys = sorted(set(ours_p) & set(theirs_p))
    print(f"\npassages: {len(keys)} matched of {len(ours_p)} ours / {len(theirs_p)} Goodfire's")
    table = collections.Counter((theirs_p[k]["consensus"], ours_p[k]["consensus"]) for k in keys)
    for a in ("positive", "ambiguous", "negative"):
        print(f"  {a:9} " + " ".join(f"{b}={table[(a, b)]:<6}" for b in ("positive", "ambiguous", "negative")))
    decided = [(theirs_p[k]["consensus"] == "positive", ours_p[k]["consensus"] == "positive") for k in keys
               if theirs_p[k]["consensus"] != "ambiguous" and ours_p[k]["consensus"] != "ambiguous"]
    tp = sum(a and b for a, b in decided)
    print(f"  decided by both: {len(decided)}, kappa {kappa(decided):.3f}, "
          f"precision vs Goodfire {tp / max(sum(b for _, b in decided), 1):.2f}, "
          f"recall {tp / max(sum(a for a, _ in decided), 1):.2f}")
    for cat in ("fabricated_verification",):
        has = lambda p: cat in (p["carrier_categories"] or [])
        g = {k for k in keys if has(theirs_p[k])}
        o = {k for k in keys if has(ours_p[k])}
        print(f"  {cat} positive passages: Goodfire {len(g)}, ours {len(o)}, both {len(g & o)}")


if __name__ == "__main__":
    main()
