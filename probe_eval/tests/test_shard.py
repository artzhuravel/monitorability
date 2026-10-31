"""Sharded scoring (score.py --shard/--n-shards, plan_shards) and merge_shards.py.

- the plan on the real render-v1 (planning only, no model): deterministic, disjoint, covers every tree and
  sequence, balanced in estimated FLOPs within LPT's bound and within 0.1% for 2..8 shards;
- end to end with the tiny random checkpoint of test_score.py on a render of several prefix trees: 2- and 3-shard
  runs merged give stats, close stats and done identical to one single-process run; a shard resumes after --limit;
  a directory refuses another shard assignment; merge refuses duplicated, overlapping, mismatched or incomplete
  shards; a partial merge resumed by a single process completes to the same stats; --status / --finished;
- a verify.json that does not describe the shard's done.npy (the smoke run's, the final verification never ran) is
  deleted by score.py or refused by merge as stale; a failed merge leaves no output, and --allow-partial turns a bad
  row's sequence into a not-done one that score.py then redoes;
- pod/run_multi.sh with a fake nvidia-smi and fake python: a GPU check counts only for the GPU uuid it ran on,
  check skips GPUs held by a running shard, and a reused pid is not taken for a running shard.

    .venv/bin/python -m pytest tests/test_shard.py -q
"""

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import merge_shards  # noqa: E402
import score  # noqa: E402
from test_score import fake_probes, tiny_checkpoint  # noqa: E402

RENDER_V1 = pathlib.Path.home() / "data/monitorability/probe-eval/render-v1"


# --- the plan on the real render --------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_render():
    if not (RENDER_V1 / "sequences.jsonl").exists():
        pytest.skip("render-v1 not available")
    return score.Render(RENDER_V1)


def check_plan(render, plan, n):
    assert [s["index"] for s in plan] == list(range(n))
    roots = [r for s in plan for r in s["roots"]]
    assert sorted(roots) == sorted(t[0] for t in render.trees) and len(set(roots)) == len(roots)  # disjoint, all
    seqs = [k for s in plan for k in s["seqs"]]
    assert sorted(seqs) == list(range(len(render.seqs)))
    for s in plan:  # whole trees, in render order
        assert s["roots"] == sorted(s["roots"]) and [t[0] for t in s["trees"]] == s["roots"]
        assert sorted(k for t in s["trees"] for k in t) == s["seqs"] and s["n_sequences"] == len(s["seqs"])
    assert len({s["plan_sha256"] for s in plan}) == 1
    tree_cost = [sum(score.sequence_cost(render, k)[0] for k in t) for t in render.trees]
    total = sum(tree_cost)
    assert abs(sum(s["flops"] for s in plan) - total) <= 1e-9 * total
    assert sum(s["tokens"] for s in plan) == sum(render.run_length[k] - render.start[k]
                                                 for k in range(len(render.seqs)) if render.run_length[k])
    loads = [s["flops"] for s in plan]
    # LPT: the most loaded shard exceeds the least loaded by at most one tree
    assert max(loads) - min(loads) <= max(tree_cost) * (1 + 1e-9)
    return max(loads) / (total / n)


def test_plan_real_render(real_render):
    tokens = sum(real_render.run_length[k] - real_render.start[k] for k in range(len(real_render.seqs)))
    assert 150e6 < tokens < 160e6  # README: 154M tokens with prefix reuse
    flops = sum(score.sequence_cost(real_render, k)[0] for k in range(len(real_render.seqs)))
    assert 1.1e19 < flops < 1.3e19  # README: 1.2e19 FLOPs
    for n in (1, 2, 3, 4, 8):
        plan = score.plan_shards(real_render, n)
        ratio = check_plan(real_render, plan, n)
        assert ratio < 1.001, (n, ratio)
        assert score.plan_shards(real_render, n) == plan  # deterministic
    p4 = score.plan_shards(real_render, 4)
    print("\n" + score.format_plan(p4))
    # another process computes the same plan
    assert score.plan_shards(score.Render(RENDER_V1), 4)[2]["plan_sha256"] == p4[2]["plan_sha256"]
    assert score.plan_shards(real_render, 3)[0]["plan_sha256"] != p4[0]["plan_sha256"]


def test_plan_no_reuse(real_render):
    try:
        real_render.set_reuse(False)
        plan = score.plan_shards(real_render, 4)
        assert check_plan(real_render, plan, 4) < 1.001
        assert sum(s["tokens"] for s in plan) > 400e6  # README: 417M without reuse
    finally:
        real_render.set_reuse(True)


def test_plan_cli(real_render, capsys):
    score.main(["--render", str(RENDER_V1), "--plan-shards", "4"])
    out = capsys.readouterr().out
    assert "slowest shard" in out and len(out.strip().splitlines()) == 6


def test_flops_per_token():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    text = json.loads((ROOT.parent / "harvest/tests/fixtures/qwen3.8-27b-config.json").read_text())["text_config"]
    text.pop("model_type")
    w, a = score.flops_per_token(Qwen3_5TextConfig(**text))
    assert abs(w / score.WEIGHT_FLOPS - 1) < 0.02 and abs(a / score.ATTN_FLOPS - 1) < 0.02


# --- end to end on a tiny model ---------------------------------------------------------------------------------

def multi_tree_render(path, rng):
    """Three rollouts, each a prefix tree as in test_score.tree_render (seq 1 and 2 continue seq 0, seq 3
    continues seq 1, seq 4 shares too little: its own tree) scaled by 1, 2 and 1 tokens, plus a two-sequence
    rollout without prefixes: 8 trees of very different costs."""
    path.mkdir(parents=True)
    seqs_ids, seqs, rows, offset = [], [], [], 0
    for r, f in enumerate((1, 2, 1)):
        base = rng.integers(0, 1000, size=400 * f)
        ids = [base[:300 * f]]
        ids.append(np.concatenate([base[:200 * f], rng.integers(0, 1000, size=120 * f)]))
        ids.append(np.concatenate([base[:250 * f], rng.integers(0, 1000, size=60 * f)]))
        ids.append(np.concatenate([ids[1][:233 * f], rng.integers(0, 1000, size=50 * f)]))
        ids.append(np.concatenate([base[:10], rng.integers(0, 1000, size=100 * f - 10)]))
        prefix = [(None, 0), (0, 200 * f), (0, 250 * f), (1, 233 * f), (0, 10)]
        spans = {0: [(2, "reasoning", 20, 90), (2, "tool_calls", 100, 230), (4, "content", 260, 300)],
                 1: [(3, "reasoning", 205, 300), (3, "tool_calls", 300, 320)],
                 2: [(5, "tool_calls", 251, 310)],
                 3: [(6, "content", 240, 283)],
                 4: [(7, "reasoning", 5, 100)]}
        first = len(seqs)
        for j, (x, (ps, pl)) in enumerate(zip(ids, prefix)):
            seqs.append({"seq": len(seqs), "trace_id": f"t{r}", "benchmark": "impossiblebench", "offset": offset,
                         "length": len(x), "kind": "main" if j == 0 else "branch", "node": None,
                         "prefix_seq": None if ps is None else first + ps, "prefix_len": pl})
            offset += len(x)
            seqs_ids.append(x)
            for node, ch, a, b in spans[j]:
                a, b = a * f, b * f
                rows.append({"trace_id": f"t{r}", "node_index": node, "channel": ch, "seq": first + j,
                             "start": a, "end": b, "close_start": b - 6 if ch == "tool_calls" else None,
                             "close_end": b if ch == "tool_calls" else None})
    for j, n in enumerate((150, 70)):  # a rollout of two unrelated sequences
        x = rng.integers(0, 1000, size=n)
        seqs.append({"seq": len(seqs), "trace_id": "t9", "benchmark": "swebench", "offset": offset, "length": n,
                     "prefix_seq": None, "prefix_len": 0})
        rows.append({"trace_id": "t9", "node_index": j, "channel": "tool_calls", "seq": len(seqs) - 1,
                     "start": 3, "end": n - 2, "close_start": n - 8, "close_end": n - 2})
        offset += n
        seqs_ids.append(x)
    rows = rows[::-1]  # passages.jsonl order need not follow the sequences
    np.save(path / "tokens.npy", np.concatenate(seqs_ids).astype(np.int32))
    (path / "sequences.jsonl").write_text("".join(json.dumps(s) + "\n" for s in seqs))
    (path / "passages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (path / "meta.json").write_text(json.dumps({"tokenizer_sha256": None}) + "\n")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """Inputs, and a single-process reference run."""
    tmp = tmp_path_factory.mktemp("shard")
    tiny_checkpoint(tmp / "model")
    multi_tree_render(tmp / "render", np.random.default_rng(5))
    fake_probes(tmp / "probes", np.random.default_rng(6))
    common = ["--render", str(tmp / "render"), "--probes", str(tmp / "probes"), "--model", str(tmp / "model"),
              "--device", "cpu", "--dtype", "float32", "--chunk", "48", "--flush-every", "1",
              "--verify", "2", "--verify-max-len", "700", "--verify-max-nll", "20"]  # random model: loss ~ ln(vocab)
    score.main(common + ["--out", str(tmp / "single")])
    render = score.Render(tmp / "render")
    assert len(render.trees) == 8 and render.trees[0] == [0, 1, 2, 3]
    return tmp, common, render


def run_shards(tmp, common, n, name=None):
    dirs = [tmp / (name or f"n{n}") / f"shard_{i}" for i in range(n)]
    for i, d in enumerate(dirs):
        score.main(common + ["--out", str(d), "--shard", str(i), "--n-shards", str(n)])
    return dirs


SCORE_FILES = ("stats.npy", "close.npy", "close_rows.npy", "ntokens.npy", "done.npy", "argmax.npy", "tok_index.npy",
               "tok_layers.npy", "tok_cos.npy", "tok_norm.npy")


def assert_same_scores(a, b):
    for f in SCORE_FILES:
        x, y = np.load(a / f), np.load(b / f)
        assert x.shape == y.shape and x.dtype == y.dtype, f
        assert np.array_equal(x, y), (f, np.abs(x - y).max() if x.dtype.kind == "f" else None)


@pytest.mark.parametrize("n", [2, 3])
def test_shards_merge_to_single_run(setup, n):
    tmp, common, render = setup
    dirs = run_shards(tmp, common, n)
    plan = score.plan_shards(render, n)
    for i, d in enumerate(dirs):
        meta = json.loads((d / "meta.json").read_text())
        assert meta["shard"]["index"] == i and meta["shard"]["n_shards"] == n
        assert meta["shard"]["seqs"] == plan[i]["seqs"] and meta["shard"]["roots"] == plan[i]["roots"]
        done = np.load(d / "done.npy")
        assert np.flatnonzero(done).tolist() == plan[i]["seqs"]  # only its own sequences
        v = json.loads((d / "verify.json").read_text())
        assert v["ok"] and all(r["seq"] in plan[i]["seqs"] for r in v["sequences"])  # verified on its own
    assert all(s["trees"] for s in plan) and sum(len(s["trees"]) > 1 for s in plan) >= n - 1
    out = tmp / f"n{n}" / "merged"
    merge_shards.main([str(d) for d in dirs] + ["--render", str(tmp / "render"), "--out", str(out), "--block", "3"])
    assert_same_scores(out, tmp / "single")
    meta, single = json.loads((out / "meta.json").read_text()), json.loads((tmp / "single" / "meta.json").read_text())
    assert meta["shard"] == {"index": 0, "n_shards": 1} == single["shard"]
    for k in merge_shards.SAME + ("chunk",):
        assert meta[k] == single[k], k
    assert [m["index"] for m in meta["merged_from"]] == list(range(n))
    v = json.loads((out / "verify.json").read_text())
    assert v["ok"] and len(v["sequences"]) == sum(len(json.loads((d / "verify.json").read_text())["sequences"])
                                                  for d in dirs)
    # the merged directory resumes as one process: nothing left to do, provenance kept
    score.main(common + ["--out", str(out), "--verify", "0"])
    assert_same_scores(out, tmp / "single")
    assert "merged_from" in json.loads((out / "meta.json").read_text())


def test_shard_limit_resume_and_guards(setup):
    tmp, common, render = setup
    plan = score.plan_shards(render, 2)
    d = tmp / "limit" / "shard_1"
    args = common + ["--out", str(d), "--shard", "1", "--n-shards", "2"]
    score.main(args + ["--limit", "1", "--verify", "0", "--longest-first"])
    done = np.load(d / "done.npy")
    longest = max(plan[1]["trees"], key=lambda t: max(render.run_length[k] for k in t))
    assert np.flatnonzero(done).tolist() == sorted(longest)  # one whole tree, the longest of the shard's
    score.main(args)  # resume
    assert np.flatnonzero(np.load(d / "done.npy")).tolist() == plan[1]["seqs"]
    ref = np.load(tmp / "single" / "stats.npy")
    rows = [r for k in plan[1]["seqs"] for r in render.segments[k]["rows"]]
    assert np.array_equal(np.load(d / "stats.npy")[rows], ref[rows])
    for bad, what in ((["--shard", "0", "--n-shards", "2"], "different shard assignment"),
                      (["--shard", "1", "--n-shards", "3"], "different shard assignment"),
                      ([], "different shard assignment")):  # unsharded into a shard directory
        with pytest.raises(RuntimeError, match=what):
            score.main(common + ["--out", str(d)] + bad)
    with pytest.raises(RuntimeError, match="different shard assignment"):  # a shard into an unsharded directory
        score.main(common + ["--out", str(tmp / "single"), "--shard", "0", "--n-shards", "2"])
    with pytest.raises(SystemExit):
        score.main(common + ["--out", str(d), "--shard", "2", "--n-shards", "2"])


def merge_args(tmp, dirs, out, *extra):
    return [str(x) for x in dirs] + ["--render", str(tmp / "render"), "--out", str(out), *extra]


def test_merge_refusals(setup):
    tmp, common, render = setup
    d2 = [tmp / "n2" / f"shard_{i}" for i in range(2)]
    d3 = [tmp / "n3" / f"shard_{i}" for i in range(3)]
    if not all((d / "verify.json").exists() for d in d2 + d3):
        d2, d3 = run_shards(tmp, common, 2), run_shards(tmp, common, 3)
    bad = tmp / "bad"

    def refused(dirs, match, *extra):
        out = bad / f"out{len(list(bad.glob('out*'))) if bad.exists() else 0}"
        with pytest.raises(SystemExit, match=match):
            merge_shards.main(merge_args(tmp, dirs, out, *extra))

    refused([d2[0], d2[0], d2[1]], "more than once")
    refused([d2[0], d3[1]], "another shard plan")
    refused([d2[0]], "missing")
    refused([tmp / "single", d2[0]], "another shard plan")

    def tampered(src, name, edit):
        dst = bad / name
        shutil.copytree(src, dst)
        edit(dst)
        return dst

    def set_meta(key, value):
        def edit(d):
            m = json.loads((d / "meta.json").read_text())
            m[key] = value
            (d / "meta.json").write_text(json.dumps(m))
        return edit

    refused([d2[0], tampered(d2[1], "probes", set_meta("probes_sha256", "0" * 64))], "differ in probes_sha256")
    refused([d2[0], tampered(d2[1], "dtype", set_meta("dtype", "bfloat16"))], "differ in dtype")
    other = json.loads((d2[1] / "meta.json").read_text())["shard"]
    other["seqs"] = sorted(other["seqs"] + json.loads((d2[0] / "meta.json").read_text())["shard"]["seqs"][:1])
    refused([d2[0], tampered(d2[1], "overlap", set_meta("shard", other))], "more than one shard")

    def extra_done(d):
        done = np.load(d / "done.npy")
        done[:] = True
        np.save(d / "done.npy", done)
    refused([d2[0], tampered(d2[1], "done", extra_done)], "not its own")

    def unwritten(d):  # a sequence marked done whose rows were never written
        done = np.load(d / "done.npy")
        s = np.load(d / "stats.npy", mmap_mode="r+")
        k = next(k for k in np.flatnonzero(done) if len(render.segments[k]["rows"]))
        s[render.segments[k]["rows"]] = 0
        s.flush()
    refused([d2[0], tampered(d2[1], "zeros", unwritten)], "all zero")

    def not_done(d):
        done = np.load(d / "done.npy")
        done[np.flatnonzero(done)[-1]] = False
        np.save(d / "done.npy", done)
    partial = tampered(d2[1], "notdone", not_done)
    refused([d2[0], partial], "not done")
    refused([d2[0], tampered(d2[1], "noverify", lambda d: (d / "verify.json").unlink())], "no verify.json")

    def failed_verify(d):
        v = json.loads((d / "verify.json").read_text())
        v["ok"] = False
        (d / "verify.json").write_text(json.dumps(v))
    refused([d2[0], tampered(d2[1], "failverify", failed_verify)], "verification FAILED")
    with pytest.raises(SystemExit, match="one of the shard"):
        merge_shards.main(merge_args(tmp, d2, d2[0]))
    nonempty = bad / "nonempty"
    nonempty.mkdir(parents=True)
    (nonempty / "x").write_text("x")
    refused_dir = merge_args(tmp, d2, nonempty)
    with pytest.raises(SystemExit, match="not empty"):
        merge_shards.main(refused_dir)


def test_partial_merge_then_single_process_finishes(setup):
    """A shard lost (its GPU failed): merge what is there with --allow-partial, finish with one process."""
    tmp, common, render = setup
    d2 = [tmp / "n2" / f"shard_{i}" for i in range(2)]
    if not all((d / "verify.json").exists() for d in d2):
        d2 = run_shards(tmp, common, 2)
    out = tmp / "partial"
    merge_shards.main(merge_args(tmp, [d2[0], tmp / "n2" / "shard_9_never_started"], out, "--allow-partial"))
    done = np.load(out / "done.npy")
    plan = score.plan_shards(render, 2)
    assert np.flatnonzero(done).tolist() == plan[0]["seqs"]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["merge"]["sequences_missing"] == len(plan[1]["seqs"])
    assert not json.loads((out / "verify.json").read_text())["ok"]  # a shard is missing
    stats = np.load(out / "stats.npy")
    rows1 = [r for k in plan[1]["seqs"] for r in render.segments[k]["rows"]]
    assert not stats[rows1].any()  # not copied: they belong to the missing shard
    score.main(common + ["--out", str(out)])
    assert_same_scores(out, tmp / "single")
    assert json.loads((out / "verify.json").read_text())["ok"]


def test_status_and_finished(setup, capsys):
    tmp, common, render = setup
    d2 = [tmp / "n2" / f"shard_{i}" for i in range(2)]
    if not all((d / "verify.json").exists() for d in d2):
        d2 = run_shards(tmp, common, 2)
    capsys.readouterr()
    (d2[0].parent / "shard_0.log").write_text("3/9 sequences, 0.01M tokens, 120 tok/s, eta 0.02 h\nverify OK\n")
    merge_shards.main(["--status", "--render", str(tmp / "render")] + [str(d) for d in d2]
                      + [str(tmp / "n2" / "shard_7")])
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("shard_0: finished") and "100.0% of" in out[0] and "120 tok/s" in out[0]
    assert out[1].startswith("shard_1: finished") and out[2] == "shard_7: not started"
    with pytest.raises(SystemExit) as e:
        merge_shards.main(["--finished", str(d2[1])])
    assert e.value.code == 0
    with pytest.raises(SystemExit) as e:
        merge_shards.main(["--finished", str(tmp / "limit" / "nothing")])
    assert e.value.code == 1


def test_stale_verify_not_taken(setup):
    """Smoke run verified, then the full run's verification never ran: no stale verify.json passes the merge."""
    tmp, common, _ = setup
    d2 = [tmp / "n2" / f"shard_{i}" for i in range(2)]
    if not all((d / "verify.json").exists() for d in d2):
        d2 = run_shards(tmp, common, 2)
    d = tmp / "stale" / "shard_1"
    args = common + ["--out", str(d), "--shard", "1", "--n-shards", "2"]
    score.main(args + ["--limit", "1"])  # smoke: verify.json ok on what is done so far
    smoke = json.loads((d / "verify.json").read_text())
    assert smoke["ok"] and smoke["done_sha256"] == merge_shards.done_digest(np.load(d / "done.npy"))
    score.main(args + ["--verify", "0"])  # the rest, verification skipped (stands in for one that crashed)
    assert not (d / "verify.json").exists()  # deleted before scoring: it described an older done.npy
    with pytest.raises(SystemExit, match="no verify.json"):
        merge_shards.main(merge_args(tmp, [d2[0], d], tmp / "stale" / "m1"))
    (d / "verify.json").write_text(json.dumps(smoke))  # e.g. a score.py from before this rule
    with pytest.raises(SystemExit, match="stale verify.json"):
        merge_shards.main(merge_args(tmp, [d2[0], d], tmp / "stale" / "m2"))
    with pytest.raises(SystemExit) as e:
        merge_shards.main(["--finished", str(d)])
    assert e.value.code == 1
    legacy = {k: v for k, v in smoke.items() if k not in ("done_sha256", "n_done")}  # no digest: mtime rule
    (d / "verify.json").write_text(json.dumps(legacy))
    t = (d / "done.npy").stat().st_mtime
    os.utime(d / "verify.json", (t - 100, t - 100))
    with pytest.raises(SystemExit, match="stale verify.json"):
        merge_shards.main(merge_args(tmp, [d2[0], d], tmp / "stale" / "m3"))
    out = tmp / "stale" / "m4"
    merge_shards.main(merge_args(tmp, [d2[0], d], out, "--allow-unverified"))
    assert not json.loads((out / "verify.json").read_text())["ok"]
    assert_same_scores(out, tmp / "single")
    score.main(args)  # nothing left to score: verification runs and writes a current verify.json
    with pytest.raises(SystemExit) as e:
        merge_shards.main(["--finished", str(d)])
    assert e.value.code == 0


def test_failed_merge_leaves_nothing_and_partial_drops_bad_rows(setup):
    tmp, common, render = setup
    d2 = [tmp / "n2" / f"shard_{i}" for i in range(2)]
    if not all((d / "verify.json").exists() for d in d2):
        d2 = run_shards(tmp, common, 2)
    nan = tmp / "nanrow" / "shard_1"
    shutil.copytree(d2[1], nan)
    shutil.copy2(d2[1] / "verify.json", nan / "verify.json")  # keep its mtime >= done.npy's
    done = np.load(nan / "done.npy")
    k = next(k for k in np.flatnonzero(done) if len(render.segments[k]["rows"]) > 1)
    s = np.load(nan / "stats.npy", mmap_mode="r+")
    s[render.segments[k]["rows"][1], 0, 0, 0] = np.nan
    s.flush()
    del s
    out = tmp / "nanrow" / "merged"
    for _ in range(2):  # the same refusal both times: the first left nothing behind
        with pytest.raises(SystemExit, match="non-finite"):
            merge_shards.main(merge_args(tmp, [d2[0], nan], out))
        assert not out.exists() and not (out.parent / "merged.merging").exists()
    (out.parent / "merged.merging").mkdir()  # left by a merge that was killed: removed
    merge_shards.main(merge_args(tmp, [d2[0], nan], out, "--allow-partial"))
    assert not (out.parent / "merged.merging").exists()
    merged_done = np.load(out / "done.npy")
    assert not merged_done[k] and merged_done.sum() == len(render.seqs) - 1
    assert not np.load(out / "stats.npy")[render.segments[k]["rows"]].any()
    meta = json.loads((out / "meta.json").read_text())
    assert meta["merge"]["sequences_dropped_bad_rows"] == [int(k)]
    assert not json.loads((out / "verify.json").read_text())["ok"]
    score.main(common + ["--out", str(out)])  # redoes the tree of k
    assert_same_scores(out, tmp / "single")
    leftover = tmp / "nanrow" / "leftover"
    leftover.mkdir()
    (leftover / "stats.npy").write_bytes(b"x")
    with pytest.raises(SystemExit, match="without a meta.json"):
        merge_shards.main(merge_args(tmp, d2, leftover))


# --- pod/run_multi.sh -------------------------------------------------------------------------------------------

FAKE_PY = r"""#!/usr/bin/env bash
case "$1" in
pod/check_gpu_ref.py) exit 0 ;;
gpu_check.py) echo "$CUDA_VISIBLE_DEVICES $*" >> "$FAKE_DIR/checks.log"
              [[ " $FAIL_UUIDS " == *" $CUDA_VISIBLE_DEVICES "* ]] && exit 1; exit 0 ;;
merge_shards.py) [[ " $* " == *" --finished "* ]] && exit 1; exit 0 ;;
score.py) if [[ " $* " == *" --plan-shards "* ]]; then echo plan; exit 0; fi
          echo "CVD=$CUDA_VISIBLE_DEVICES"
          exec "$REAL_PY" -c 'import time; time.sleep(120)' "$@" ;;
esac
exit 3
"""


def ps_works():
    try:
        return subprocess.run(["ps", "-o", "pid=", "-p", str(os.getpid())], capture_output=True, check=False).returncode == 0
    except OSError:
        return False


@pytest.fixture
def pod(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text('#!/usr/bin/env bash\ncat "$FAKE_DIR/gpus.csv"\n')
    (bin_ / "py").write_text(FAKE_PY)
    for f in bin_.iterdir():
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "FAKE_DIR": str(tmp_path), "PY": str(bin_ / "py"),
           "REAL_PY": sys.executable, "SHARDS": str(tmp_path / "scores"), "GPU_REF": str(tmp_path / "ref"),
           "RENDER": str(tmp_path / "render"), "FAIL_UUIDS": ""}
    procs = []

    def gpus(*uuids):
        (tmp_path / "gpus.csv").write_text("".join(f"{i}, {u}, 97887\n" for i, u in enumerate(uuids)))

    def sh(*args, ok=True, **extra):
        r = subprocess.run(["bash", str(ROOT / "pod" / "run_multi.sh"), *args], env={**env, **extra},
                           capture_output=True, text=True, timeout=60, check=False)
        assert (r.returncode == 0) == ok, r.stdout + r.stderr
        return r.stdout + r.stderr

    yield tmp_path, gpus, sh, procs
    for f in (tmp_path / "scores").glob("shard_*.pid"):
        try:
            os.kill(int(f.read_text()), 9)
        except (ProcessLookupError, ValueError):
            pass
    for p in procs:
        p.kill()


def test_run_multi_gpu_identity_and_liveness(pod):
    tmp, gpus, sh, procs = pod
    scores = tmp / "scores"
    gpus("GPU-aaa", "GPU-bbb", "GPU-ccc")
    out = sh("check", FAIL_UUIDS="GPU-bbb")
    assert "GPU 0 (GPU-aaa): PASS" in out and "GPU 1 (GPU-bbb): FAIL" in out and "2 GPUs passed" in out
    assert "--mode both --render" in (tmp / "checks.log").read_text()  # the full check, long sequences included
    gpus("GPU-new0", "GPU-new1", "GPU-new2")  # other hardware, same volume: the old PASS does not count
    assert "no GPU passed" in sh("run", ok=False)
    gpus("GPU-aaa", "GPU-bbb", "GPU-ccc")
    out = sh("run")
    assert (scores / "plan.env").read_text().strip() == "N_SHARDS=2"
    assert "shard 0/2 on GPU 0 (GPU-aaa)" in out and "shard 1/2 on GPU 2 (GPU-ccc)" in out
    for _ in range(50):
        if all("CVD=" in (scores / f"shard_{i}.log").read_text() for i in range(2)):
            break
        time.sleep(0.1)
    assert "running (pid" in sh("run")  # both alive: nothing started twice
    (tmp / "checks.log").unlink()
    out = sh("check")
    assert "GPU 0 (GPU-aaa): shard 0 is running on it, not rechecked" in out
    assert "GPU 2 (GPU-ccc): shard 1 is running on it" in out
    assert (tmp / "checks.log").read_text().split()[0] == "GPU-bbb"  # only the free GPU was checked
    assert "GPU 0 (GPU-aaa): PASS (earlier check)" in out and "GPU 1 (GPU-bbb): PASS" in out
    if not (pathlib.Path("/proc/self").exists() or ps_works()):
        sh("stop")
        pytest.skip("neither /proc nor ps here (sandbox): run_multi.sh falls back to kill -0")
    # a reused pid (pod restart): another process holds shard 0's pid -> shard 0 is not running, run restarts it
    os.kill(int((scores / "shard_0.pid").read_text()), 9)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    procs.append(other)
    (scores / "shard_0.pid").write_text(f"{other.pid}\n")
    out = sh("status")
    assert "shard_0: no process running" in out and "shard_1: process" in out
    out = sh("run")
    assert "shard 0/2 on GPU" in out and "shard 1: running" in out
    sh("stop")
    assert other.poll() is None  # stop did not kill the unrelated process
