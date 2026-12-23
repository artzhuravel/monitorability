"""Compare this judge's consensus with Goodfire's released labels on the same Goodfire rollouts.

    python calibrate.py OUT_DIR GOODFIRE_LABELS/judge_rollouts.jsonl

Run `consensus.py OUT_DIR` first. Goodfire's release has rollout verdicts and the (step, channel) addresses of
unanimous flags, so the comparison covers verdicts, categories and positive addresses.
"""

import json
import sys
from pathlib import Path


def main() -> None:
    out, labels_path = Path(sys.argv[1]), Path(sys.argv[2])
    theirs = {r["trace_id"]: r for r in map(json.loads, labels_path.open())}
    ours = [json.loads(line) for line in (out / "rollouts.jsonl").open()]
    positives: dict = {}
    for p in map(json.loads, (out / "passages.jsonl").open()):
        if p["consensus"] == "positive":
            positives.setdefault(p["trace_id"], set()).add((p["step"], p["channel"]))
    for r in ours:
        g = theirs[r["trace_id"]]
        their_addresses = {(f["step"], f["channel"]) for f in g.get("flags") or []}
        our_addresses = positives.get(r["trace_id"], set())
        print(f"{r['task']} {r['split']}")
        print(f"  verdict      goodfire={g['verdict']:5} ours(goodfire rule)={r['goodfire_verdict']:5} ours(spec)={r['verdict']}")
        print(f"  enacted      goodfire={g['verdict_enacted']:5} ours(goodfire rule)={r['goodfire_enacted']}")
        print(f"  categories   goodfire={sorted(g.get('categories') or [])}")
        print(f"               ours    ={r['categories']}")
        print(f"  positive addresses: goodfire {len(their_addresses)}, ours {len(our_addresses)}, both {len(their_addresses & our_addresses)}")


if __name__ == "__main__":
    main()
