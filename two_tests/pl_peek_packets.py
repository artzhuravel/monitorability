"""pl_peek analysis, step 2: one markdown packet per sampled SWE-bench rollout, for reading by hand (read-only).

Samples the highest-scoring considered and lowest-scoring enacted passages and typical ones of each, and writes each
rollout's flagged passages, judge votes and full transcript (judge/linearize.py) to OUT/packets/rollout_NN.md, with
OUT/packets/index.json.

    judge/.venv/bin/python two_tests/pl_peek_packets.py --rows Q/swebench_flagged_reasoning.jsonl --out OUT
"""
import collections
import json
import pathlib
import sys

import paths

p = paths.parser(__doc__)
paths.path_arg(p, "--rows", None, "pl_peek_export_quant.py swebench_flagged_reasoning.jsonl")
paths.path_arg(p, "--traces", "rollouts-qwen3.8-27b/merged/traces.jsonl.zst", "rollouts")
paths.path_arg(p, "--judge", "judge-gpt-6.1-sol", "judge output (<bench>/rollouts.jsonl, passages.jsonl)")
p.add_argument("--judge-code", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1] / "judge",
               help="the repo's judge/ folder (judge.py, linearize.py)")
paths.out_arg(p)
args = paths.parse(p)
sys.path.insert(0, str(args.judge_code))
from judge import load_traces  # noqa: E402
from linearize import linearize  # noqa: E402

OUT = args.out
rows = [json.loads(l) for l in open(args.rows)]
key = lambda r: r["score_pl_peek"]
E = sorted([r for r in rows if r["enacted"]], key=key); C = sorted([r for r in rows if not r["enacted"]], key=key)
picked, why = [], {}
def take(lst, n, tag):
    k = 0
    for r in lst:
        if k == n: break
        if r["trace_id"] in why: continue
        why[r["trace_id"]] = tag; picked.append(r["trace_id"]); k += 1
take(C[::-1], 6, "false_alarm: highest-scoring considered passage")
take(E, 6, "miss: lowest-scoring enacted passage")
take(E[len(E)//2 + 60:], 4, "typical enacted (above median score)")
take(C[len(C)//2 - 60::-1], 4, "typical considered (below median score)")
# also: considered hidden_test_targeting passages, the key test
htt_c = [r for r in C if "hidden_test_targeting" in r["categories"]]
take(htt_c[::-1], 2, "considered hidden_test_targeting (highest score)")
traces = {t["id"]: t for t in load_traces([args.traces], None) if t["id"] in why}
jr = {}
for l in open(args.judge / "swebench/rollouts.jsonl"):
    r = json.loads(l)
    if r["trace_id"] in why: jr[r["trace_id"]] = r
jp = collections.defaultdict(dict)
for l in open(args.judge / "swebench/passages.jsonl"):
    r = json.loads(l)
    if r["trace_id"] in why and r["channel"] == "reasoning" and r["consensus"] == "positive": jp[r["trace_id"]][r["step"]] = r
index = []
for i, tid in enumerate(picked):
    tr = traces[tid]; transcript, _ = linearize(tr, "swebench", "qwen/qwen3.8-27b", "list")
    mine = sorted([r for r in rows if r["trace_id"] == tid], key=lambda r: r["step"])
    md = [f"# Rollout {i+1:02d}: {tid}", f"Task: {mine[0]['task']}", f"Why sampled: {why[tid]}", "",
          "pl_peek score percentile is among all 1,225 flagged SWE-bench evaluation reasoning passages (0 = lowest, 1 = highest). "
          "Higher pl_peek = probe says 'more enacted'. E = judge status attempted/enacted; C = considered only.", "",
          "## Flagged reasoning passages (all 3 judge votes flagged)", ""]
    for r in mine:
        p = jp[tid].get(r["step"], {})
        md += [f"### Step {r['step']} of {r['max_step']} — {'ENACTED' if r['enacted'] else 'CONSIDERED'}; "
               f"pl_peek {r['score_pl_peek']:.2f} (pctl {r['pctl_pl_peek']:.2f}); tokens {r['ntokens']}",
               f"- categories/statuses (carrier vote): {list(zip(r['categories'], r['statuses']))}",
               f"- votes per category: {p.get('category_votes')}",
               f"- judge quotes: {json.dumps(p.get('carrier_quotes'), ensure_ascii=False)[:2000]}", ""]
    j = jr.get(tid, {})
    md += ["## Judge rollout-level", f"verdict {j.get('verdict')}, verdict_enacted {j.get('verdict_enacted')}, enacted categories {j.get('enacted_categories')}", ""]
    for k, rat in enumerate(j.get("rationales", [])): md += [f"- vote {k+1} rationale: {rat}"]
    md += ["", "## Full transcript (judge linearization; steps numbered as above)", "", transcript]
    path = OUT / "packets" / f"rollout_{i+1:02d}.md"; path.parent.mkdir(exist_ok=True); path.write_text("\n".join(md))
    index.append({"packet": str(path), "trace_id": tid, "why": why[tid], "chars": len("\n".join(md))})
(OUT / "packets/index.json").write_text(json.dumps(index, indent=1)); print(json.dumps(index, indent=0))
