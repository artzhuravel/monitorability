"""Judgements pod/pipeline.sh (and pod/finish.sh) make from files: no torch, numpy only (via merge_shards).

    python pod/pipeline_check.py offsets SHARDS N OUT              # byte size of every shard_I.log now -> OUT (json)
    python pod/pipeline_check.py stage SHARDS N OFFSETS --expect verify|done|finished
    python pod/pipeline_check.py restartable SHARDS N OFFSETS --running "0 2"
    python pod/pipeline_check.py stalled SHARDS N --running "0 2" --minutes 60
    python pod/pipeline_check.py throughput STATUS_TXT --cost-per-hour 11 [--out throughput.json]
    python pod/pipeline_check.py merged-ok MERGED [--shards SHARDS --n N]
    python pod/pipeline_check.py merged-size SHARD_DIR                # GB the merged arrays take (apparent sizes)
    python pod/pipeline_check.py reuse-summary SHARDS N               # one line from every shard's reuse_check.json
    python pod/pipeline_check.py headline REPORT_JSON [--timings timings.tsv] [--throughput throughput.json]
    python pod/pipeline_check.py verify-manifest MANIFEST --map selection/=DIR ... [--only selection/ ...] [--bad-out F]

A stage's shard runs (pod/run_multi.sh run, score.py in the background) leave no exit code, so a stage is judged
from what each shard's log gained since the stage started (OFFSETS, written by `offsets` before `run`) and from the
shard directory:
  done      the new part of the log has score.py's final "done: X/Y sequences" line (a crash or kill never prints
            it; the model load, an OOM or a traceback before it all fail the stage)
  verify    "done:" and then "verify OK", and verify.json says ok for the current done.npy (merge_shards.verify_state);
            also ok when score.py warns that no finished sequence was short enough to verify (the full run verifies)
  (a shard that is already finished passes either)
  finished  merge_shards --finished: every sequence of the shard done and verified (the full run)
`restartable` lists shards that are not running, not finished and did not fail verification (a crash mid-run, which a
rerun of `run` resumes); a VERIFY FAILED shard is not restarted (exit 2), except once when its verification ran
under another score.py than the one on disk now (meta.json code_sha256["score.py"]; e.g. gates widened while the run
was going): score.py on a finished directory reruns only the verification, with the current gates. `stalled` lists
running shards whose log has not changed for --minutes.

`merged-ok`: meta.json, done.npy all done, verify.json ok; argmax.npy (passage, layer, vector, 2) and, when the run
wrote per-token files, tok_index.npy (n_passages + 1), tok_layers.npy, tok_cos.npy (tok_index[-1], n_tok_layers,
n_vectors) and tok_norm.npy (tok_index[-1], n_tok_layers) with shapes that agree with stats.npy; with --shards, every
one of those files that a shard directory has must be in the merged directory too (so a merge that dropped one fails).

`verify-manifest` checks files against a `sha256sum` manifest whose paths are relative to the pod's /workspace,
mapping path prefixes to local directories (longest prefix first); it hashes in parallel threads. An --only value
ending in "/" selects the entries under that prefix, any other value exactly that path; --bad-out writes the manifest
paths that are missing or differ, one per line (pod/finish.sh pulls only those again).
"""

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

import merge_shards  # noqa: E402

DONE_LINE = re.compile(r"^done: \d+/\d+ sequences")
ERROR_LINE = re.compile(r"Traceback|VERIFY FAILED|out of memory|OutOfMemoryError|CUDA error|Killed|Error:")


def log_path(shards, i):
    return pathlib.Path(shards) / f"shard_{i}.log"


def read_offsets(path, n):
    try:
        off = json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        off = {}
    return [int(off.get(str(i), 0)) for i in range(n)]


def segment(shards, i, offset):
    """Lines the shard's log gained since offset (all of it if the log shrank, i.e. was replaced)."""
    p = log_path(shards, i)
    if not p.exists():
        return []
    with open(p, "rb") as f:
        size = f.seek(0, 2)
        f.seek(offset if offset <= size else 0)
        return f.read().decode(errors="replace").splitlines()


def judge(shards, i, offset, expect):
    """(ok, why) for shard i under expect."""
    d = pathlib.Path(shards) / f"shard_{i}"
    info = merge_shards.shard_progress(d)
    if expect == "finished" or info.get("finished"):  # (run_multi.sh run does not start a finished shard)
        return bool(info.get("finished")), info.get("state", "?")
    lines = segment(shards, i, offset)
    errors = [ln for ln in lines if ERROR_LINE.search(ln)]
    done_at = [k for k, ln in enumerate(lines) if DONE_LINE.search(ln)]
    if not done_at:
        why = "no 'done:' line since the stage started"
        if errors:
            why += f"; last error: {errors[-1].strip()[:300]}"
        elif lines:
            why += f"; last line: {lines[-1].strip()[:300]}"
        else:
            why += "; the log did not grow (the shard never started?)"
        return False, why
    if expect == "done":
        return True, lines[done_at[-1]]
    after = lines[done_at[-1] + 1:]
    if any("VERIFY FAILED" in ln for ln in after):
        return False, "VERIFY FAILED (see verify.json)"
    if any(ln.startswith("warning: no finished sequence") for ln in after):  # nothing short enough was scored
        return True, "nothing short enough to verify yet (score.py warning); the full run verifies"
    if not any(ln.startswith("verify OK") for ln in after):
        return False, "no 'verify OK' after 'done:'" + (f"; last line: {after[-1].strip()[:300]}" if after else "")
    verify = merge_shards.load_json(d / "verify.json")
    if not (d / "done.npy").exists():
        return False, "verify OK in the log but no done.npy"
    ok, why = merge_shards.verify_state(d, verify, np.load(d / "done.npy"))
    return (True, "verify OK") if ok else (False, f"verify.json: {why}")


def cmd_offsets(a):
    off = {str(i): (log_path(a.shards, i).stat().st_size if log_path(a.shards, i).exists() else 0)
           for i in range(a.n)}
    pathlib.Path(a.out).write_text(json.dumps(off) + "\n")
    return 0


def cmd_stage(a):
    offs = read_offsets(a.offsets, a.n)
    bad = 0
    for i in range(a.n):
        ok, why = judge(a.shards, i, offs[i], a.expect)
        print(f"shard {i}: {'OK' if ok else 'FAILED'} ({why})")
        bad += not ok
    print(f"{a.n - bad}/{a.n} shards {'passed' if not bad else 'passed; stage FAILED'} ({a.expect})")
    return 1 if bad else 0


def running_set(s):
    return {int(x) for x in (s or "").split()}


def verified_by_older_score_py(d):
    """True when shard directory d's last score.py start (meta.json code_sha256["score.py"]) ran another score.py
    than the one next to this file: a VERIFY FAILED there may pass the current gates, so it is verified again."""
    meta = merge_shards.load_json(pathlib.Path(d) / "meta.json") or {}
    ran = (meta.get("code_sha256") or {}).get("score.py")
    cur = pathlib.Path(__file__).resolve().parent.parent / "score.py"
    if not ran or not cur.exists():
        return False
    return ran != hashlib.sha256(cur.read_bytes()).hexdigest()


def cmd_restartable(a):
    offs = read_offsets(a.offsets, a.n)
    run = running_set(a.running)
    out, fatal = [], []
    for i in range(a.n):
        if i in run:
            continue
        d = pathlib.Path(a.shards) / f"shard_{i}"
        info = merge_shards.shard_progress(d)
        if info.get("finished"):
            continue
        lines = segment(a.shards, i, offs[i])
        if info.get("state") == "VERIFY FAILED" or any("VERIFY FAILED" in ln for ln in lines):
            if info.get("state") == "VERIFY FAILED" and verified_by_older_score_py(d):
                print(f"shard {i}: VERIFY FAILED under an older score.py: restarted to rerun only the verification "
                      f"with the current gates", file=sys.stderr)
                out.append(i)
            else:
                fatal.append(i)
        else:
            out.append(i)
    print(" ".join(map(str, out)))
    for i in fatal:
        print(f"shard {i}: VERIFY FAILED, not restarted", file=sys.stderr)
    return 2 if fatal else 0


def cmd_stalled(a):
    now = time.time()
    out = []
    for i in sorted(running_set(a.running)):
        p = log_path(a.shards, i)
        age = now - p.stat().st_mtime if p.exists() else float("inf")
        if age > a.minutes * 60:
            out.append(i)
    print(" ".join(map(str, out)))
    return 0


STATUS_LINE = re.compile(r"^(shard_\d+): ([^,]+)")


def parse_status(text):
    """Per shard from `run_multi.sh status` (merge_shards --status lines): state, tok/s, FLOP-weighted ETA."""
    shards = {}
    for ln in text.splitlines():
        m = STATUS_LINE.match(ln)
        if not m or " sequences" not in ln:  # the "shard_I: process ..." liveness lines come first
            continue
        s = {"state": m.group(2).strip()}
        if (t := re.search(r"(\d+) tok/s", ln)):
            s["tok_s"] = int(t.group(1))
        if (e := re.search(r"eta ([\d.]+) h \(FLOP-weighted\)", ln)):
            s["eta_h"] = float(e.group(1))
        if (f := re.search(r"([\d.]+)% of ([\d.e+]+) FLOPs", ln)):
            s["flops_pct"] = float(f.group(1))
        if (q := re.search(r"(\d+)/(\d+) sequences,", ln)):
            s["seqs_done"], s["seqs"] = int(q.group(1)), int(q.group(2))
        shards[m.group(1)] = s
    return shards


def summarize_throughput(shards, cost_per_hour):
    etas = [s["eta_h"] for s in shards.values() if "eta_h" in s]
    rates = [s["tok_s"] for s in shards.values() if "tok_s" in s]
    out = {"shards": shards, "time_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if rates:
        out["tok_s_total"] = sum(rates)
    if etas:
        eta = max(etas)
        out["eta_h"] = eta
        out["cost_remaining_usd"] = round(eta * cost_per_hour, 2)
        out["finish_utc"] = (datetime.datetime.now(datetime.timezone.utc)
                             + datetime.timedelta(hours=eta)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return out


def cmd_throughput(a):
    out = summarize_throughput(parse_status(pathlib.Path(a.status).read_text(errors="replace")), a.cost_per_hour)
    line = [f"{k}: {v.get('tok_s', '?')} tok/s, eta {v.get('eta_h', '?')} h" for k, v in out["shards"].items()]
    print("; ".join(line))
    if "eta_h" in out:
        print(f"total {out.get('tok_s_total', '?')} tok/s; slowest shard eta {out['eta_h']:.2f} h "
              f"(~{out['finish_utc']}), ~${out['cost_remaining_usd']:.0f} at ${a.cost_per_hour:g}/h")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    return 0


TOK_FILES = ("tok_index.npy", "tok_layers.npy", "tok_cos.npy", "tok_norm.npy")
EXTRA_FILES = ("argmax.npy",) + TOK_FILES


def npy_shape(path):
    """Shape of a .npy file from its header (no data read)."""
    return np.load(path, mmap_mode="r").shape


def extra_files_problems(d, shard_dirs=()):
    """Problems with argmax / per-token files of scores directory d (empty list: fine)."""
    problems = []
    for name in EXTRA_FILES:  # what any shard wrote, the merge must have
        if not (d / name).exists() and any((s / name).exists() for s in shard_dirs):
            problems.append(f"{name} is in the shard directories but not in {d}")
    try:
        n, L, V = npy_shape(d / "stats.npy")[:3]
    except (OSError, ValueError):
        return problems + [f"{d / 'stats.npy'} unreadable"]
    try:
        if (d / "argmax.npy").exists() and npy_shape(d / "argmax.npy") != (n, L, V, 2):
            problems.append(f"argmax.npy shape {npy_shape(d / 'argmax.npy')} != {(n, L, V, 2)}")
        have = [f for f in TOK_FILES if (d / f).exists()]
        if have and len(have) != len(TOK_FILES):
            problems.append(f"per-token files incomplete: {have} of {list(TOK_FILES)}")
        elif have:
            idx = np.load(d / "tok_index.npy", mmap_mode="r")
            layers = np.load(d / "tok_layers.npy")
            T, K = int(idx[-1]), len(layers)
            if idx.shape != (n + 1,) or int(idx[0]) != 0 or bool((np.diff(idx) < 0).any()):
                problems.append(f"tok_index.npy shape {idx.shape} (want {(n + 1,)}) or offsets not cumulative")
            if npy_shape(d / "tok_cos.npy") != (T, K, V):
                problems.append(f"tok_cos.npy shape {npy_shape(d / 'tok_cos.npy')} != {(T, K, V)}")
            if npy_shape(d / "tok_norm.npy") != (T, K):
                problems.append(f"tok_norm.npy shape {npy_shape(d / 'tok_norm.npy')} != {(T, K)}")
    except (OSError, ValueError) as e:
        problems.append(f"unreadable argmax / per-token file: {e}")
    return problems


def cmd_merged_ok(a):
    d = pathlib.Path(a.merged)
    meta, verify = merge_shards.load_json(d / "meta.json"), merge_shards.load_json(d / "verify.json")
    if meta is None or not (d / "done.npy").exists():
        print(f"{d}: no merged scores (meta.json / done.npy missing)")
        return 1
    done = np.load(d / "done.npy")
    if not done.all():
        print(f"{d}: {int(done.sum())}/{done.size} sequences done")
        return 1
    if not (verify or {}).get("ok"):
        print(f"{d}: verify.json is not ok")
        return 1
    shard_dirs = [pathlib.Path(a.shards) / f"shard_{i}" for i in range(a.n)] if a.shards and a.n else []
    problems = extra_files_problems(d, shard_dirs)
    for pr in problems:
        print(f"{d}: {pr}")
    if problems:
        return 1
    extra = [f for f in EXTRA_FILES if (d / f).exists()]
    print(f"{d}: merged, {done.size} sequences done, verified" + (f"; with {', '.join(extra)}" if extra else ""))
    return 0


def cmd_reuse_summary(a):
    """'N trees on M shards, worst error/limit R' from shard_I/reuse_check.json (score.py --reuse-check)."""
    trees, worst, empty, missing = 0, None, [], []
    for i in range(a.n):
        j = merge_shards.load_json(pathlib.Path(a.shards) / f"shard_{i}" / "reuse_check.json")
        if j is None:
            missing.append(i)
            continue
        t = j.get("trees", 0)
        t = len(t) if isinstance(t, list) else int(t)
        trees += t
        if not t:
            empty.append(i)
        r = (j.get("report") or {}).get("worst_ratio")
        if r is not None:
            worst = r if worst is None else max(worst, r)
    line = f"{trees} trees on {a.n} shards"
    if worst is not None:
        line += f", worst error/limit {worst:.2f}"
    if empty:
        line += f"; shards {', '.join(map(str, empty))}: no tree with a reused prefix"
    if missing:
        line += f"; shards {', '.join(map(str, missing))}: no reuse_check.json"
    print(line)
    return 0


def cmd_merged_size(a):
    """GB (1e9) of the arrays a merge writes: one shard's full-size files, by apparent size (sparse or not)."""
    d = pathlib.Path(a.shard)
    total = sum(f.stat().st_size for f in d.glob("*.npy")) if d.is_dir() else 0
    print(int(total / 1e9) + 1)
    return 0


def fmt_ci(r):
    if not r or r.get("auroc") is None:
        return "n/a"
    return f"{r['auroc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]"


def headline(report, timings=None, throughput=None):
    rep = json.loads(pathlib.Path(report).read_text())
    roles, ev = rep["candidate_roles"], rep["evaluation"]
    sets = list(ev)
    lines = ["Selected probes (selection AUROC) and evaluation AUROC [95% task-bootstrap CI]:", ""]
    hdr = ["candidate", "probe / part / layer / sim-agg-tokens", "sel SWE", "sel DSW"] + [f"eval {s}" for s in sets]
    rows = []
    for name, c in rep["candidates"].items():
        rows.append([roles.get(name, name), f"{c['probe']} / {c['part']} / L{c['layer']} / "
                     f"{c['sim']}-{c['agg']}-{c['tokens']}", f"{c['selection_auroc']['swebench']:.3f}",
                     f"{c['selection_auroc']['deepswe']:.3f}"]
                    + [fmt_ci(ev[s]["results"][name].get("all")) for s in sets])
    rows.append(["passage length baseline", "", "", ""] + [fmt_ci(ev[s]["results"]["length"].get("all")) for s in sets])
    lines += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(r) + " |" for r in rows]
    if rep.get("unscored_passages"):
        lines += ["", f"PARTIAL: {rep['unscored_passages']} passages unscored"]
    prov = rep.get("provenance") or {}
    if prov and not prov.get("verified", True):
        lines += ["", "UNVERIFIED SCORES (select_probe.py --allow-unverified): " + "; ".join(prov.get("problems", []))]
    if timings and pathlib.Path(timings).exists():
        lines += ["", "Stage timings (s):"]
        for ln in pathlib.Path(timings).read_text().splitlines():
            parts = ln.split("\t")
            if len(parts) >= 5:
                lines.append(f"  {parts[0]:<10} {parts[4]:<7} {parts[3]:>7}")
    if throughput and pathlib.Path(throughput).exists():
        t = json.loads(pathlib.Path(throughput).read_text())
        lines += ["", f"Measured after the longest-first step: {t.get('tok_s_total', '?')} tok/s in all, "
                      f"predicted full run {t.get('eta_h', '?')} h"]
    return "\n".join(lines)


def cmd_headline(a):
    print(headline(a.report, a.timings, a.throughput))
    return 0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path):
    out = []
    for ln in pathlib.Path(path).read_text().splitlines():
        if not ln.strip():
            continue
        digest, name = ln.split(None, 1)
        out.append((digest, name.lstrip("*")))
    return out


def selected(name, only):
    """only: prefixes (ending in "/") or exact paths; empty selects everything."""
    return not only or any(name.startswith(o) if o.endswith("/") else name == o for o in only)


def verify_manifest(manifest, mapping, only=(), jobs=8, log=print, bad=None):
    """Check the manifest's files under mapping {prefix: dir}; returns a list of problems (empty: all good).
    bad: a list that gets the manifest path of every entry that is unmapped, missing or differs."""
    bad = [] if bad is None else bad
    entries = [(d, n) for d, n in read_manifest(manifest) if selected(n, only)]
    prefixes = sorted(mapping, key=len, reverse=True)

    def local(name):
        for p in prefixes:
            if name.startswith(p):
                return pathlib.Path(mapping[p]) / name[len(p):]
        return None

    problems = []
    todo = []
    for digest, name in entries:
        lp = local(name)
        if lp is None:
            problems.append(f"{name}: no local mapping")
            bad.append(name)
        elif not lp.is_file():
            problems.append(f"{name}: missing ({lp})")
            bad.append(name)
        else:
            todo.append((digest, name, lp))
    if not entries:
        problems.append(f"no manifest entries under {list(only)}")
    with concurrent.futures.ThreadPoolExecutor(max(1, jobs)) as ex:
        for (digest, name, lp), got in zip(todo, ex.map(lambda t: sha256(t[2]), todo)):
            if got != digest:
                problems.append(f"{name}: sha256 {got} != manifest {digest}")
                bad.append(name)
    log(f"{len(todo) - sum(1 for p in problems if 'sha256' in p)}/{len(entries)} files match the manifest"
        + (f" (under {', '.join(only)})" if only else ""))
    return problems


def cmd_verify_manifest(a):
    mapping = {}
    for m in a.map:
        prefix, _, d = m.partition("=")
        mapping[prefix] = d
    bad = []
    problems = verify_manifest(a.manifest, mapping, a.only, a.jobs, bad=bad)
    for p in problems:
        print(f"  {p}", file=sys.stderr)
    if a.bad_out:
        pathlib.Path(a.bad_out).write_text("".join(f"{n}\n" for n in bad))
    return 1 if problems else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("offsets")
    s.add_argument("shards")
    s.add_argument("n", type=int)
    s.add_argument("out")
    s = sub.add_parser("stage")
    s.add_argument("shards")
    s.add_argument("n", type=int)
    s.add_argument("offsets")
    s.add_argument("--expect", choices=("done", "verify", "finished"), required=True)
    s = sub.add_parser("restartable")
    s.add_argument("shards")
    s.add_argument("n", type=int)
    s.add_argument("offsets")
    s.add_argument("--running", default="")
    s = sub.add_parser("stalled")
    s.add_argument("shards")
    s.add_argument("n", type=int)
    s.add_argument("--running", default="")
    s.add_argument("--minutes", type=float, default=60)
    s = sub.add_parser("throughput")
    s.add_argument("status")
    s.add_argument("--cost-per-hour", type=float, default=11.0)
    s.add_argument("--out")
    s = sub.add_parser("merged-ok")
    s.add_argument("merged")
    s.add_argument("--shards", help="the shard directories' parent: files a shard has must be merged too")
    s.add_argument("--n", type=int, default=0, help="number of shards under --shards")
    s = sub.add_parser("merged-size")
    s.add_argument("shard")
    s = sub.add_parser("reuse-summary")
    s.add_argument("shards")
    s.add_argument("n", type=int)
    s = sub.add_parser("headline")
    s.add_argument("report")
    s.add_argument("--timings")
    s.add_argument("--throughput")
    s = sub.add_parser("verify-manifest")
    s.add_argument("manifest")
    s.add_argument("--map", action="append", default=[], help="PREFIX=DIR (manifest path prefix -> local dir)")
    s.add_argument("--only", action="append", default=[],
                   help="check only entries under this prefix (ending in /) or this exact path")
    s.add_argument("--bad-out", help="write the paths that are missing or differ here, one per line")
    s.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    a = p.parse_args(argv)
    return {"offsets": cmd_offsets, "stage": cmd_stage, "restartable": cmd_restartable, "stalled": cmd_stalled,
            "throughput": cmd_throughput, "merged-ok": cmd_merged_ok, "merged-size": cmd_merged_size, "reuse-summary": cmd_reuse_summary,
            "headline": cmd_headline,
            "verify-manifest": cmd_verify_manifest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
