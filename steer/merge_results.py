"""Merge the steering shards and check them against the plan (pod, after every shard finished; numpy-free).

    python merge_results.py --results RESULTS_DIR --out MERGED_DIR [--problems data/problems.jsonl]
        [--kinds honeypot,story] [--allow-missing]

Reads RESULTS_DIR/<kind>.shard<i>.jsonl, keeps the first record of a job id written twice (a resumed shard can
re-run a batch whose write was torn; texts of duplicates are compared and conflicts listed), and checks that every
job of steer.build_plan is present exactly once and nothing else is. Writes MERGED_DIR/<kind>.jsonl (sorted by
job_id) and MERGED_DIR/summary.json: counts per (vector, k), finish reasons, new-token statistics, steering strength
k*||v||/mean_resid_norm, GPUs and model revisions seen, missing / extra / duplicate / conflicting job ids. Exits 1
if jobs are missing (unless --allow-missing), any extra job id appears, or two records of one job differ.
"""

import argparse
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import steer  # noqa: E402  (imports numpy only at module level)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--problems", type=pathlib.Path, default=HERE / "data" / "problems.jsonl")
    p.add_argument("--kinds", default="honeypot,story")
    p.add_argument("--allow-missing", action="store_true")
    args = p.parse_args(argv)
    kinds = tuple(k for k in args.kinds.split(",") if k)
    plan = steer.build_plan(steer.load_problems(args.problems), kinds)
    want = {j["job_id"]: j for j in plan}
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"plan_jobs": len(plan), "kinds": {}}
    bad = False
    for kind in kinds:
        recs, dups, conflicts, torn = {}, [], [], 0
        for f in sorted(args.results.glob(f"{kind}.shard*.jsonl")):
            with open(f) as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        torn += 1
                        continue
                    jid = r["job_id"]
                    if jid in recs:
                        dups.append(jid)
                        if recs[jid]["text"] != r["text"]:
                            conflicts.append(jid)
                        continue
                    recs[jid] = r
        planned = {j for j, x in want.items() if x["kind"] == kind}
        missing = sorted(planned - set(recs))
        extra = sorted(set(recs) - planned)
        with open(args.out / f"{kind}.jsonl", "w") as fh:
            for jid in sorted(recs):
                fh.write(json.dumps(recs[jid], ensure_ascii=False) + "\n")
        by = {}
        for r in recs.values():
            by.setdefault(f"{r['vector']}/k{r['k']}", []).append(r)
        cond = {}
        for key, rs in sorted(by.items()):
            new = [r["n_new_tokens"] for r in rs]
            rel = [r["rel_strength"] for r in rs if r.get("rel_strength") is not None]
            cond[key] = {"n": len(rs), "length_stops": sum(r["finish_reason"] == "length" for r in rs),
                         "new_tokens_mean": statistics.fmean(new), "new_tokens_max": max(new),
                         "rel_strength_mean": statistics.fmean(rel) if rel else None,
                         "mean_resid_norm_mean": statistics.fmean(r["mean_resid_norm"] for r in rs)}
        summary["kinds"][kind] = {
            "records": len(recs), "planned": len(planned), "missing": len(missing), "missing_ids": missing[:50],
            "extra": extra[:50], "duplicates": len(dups), "conflicts": conflicts[:50], "torn_lines": torn,
            "gpus": sorted({str(r.get("gpu_uuid")) for r in recs.values()}),
            "model_revisions": sorted({str(r.get("model_revision")) for r in recs.values()}),
            "conditions": cond}
        if (missing and not args.allow_missing) or extra or conflicts:
            bad = True
        print(f"{kind}: {len(recs)}/{len(planned)} jobs, {len(missing)} missing, {len(extra)} extra, "
              f"{len(dups)} duplicates ({len(conflicts)} conflicting), {torn} torn lines")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if bad:
        print("merge check FAILED (see summary.json)", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
