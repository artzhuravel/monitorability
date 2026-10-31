"""argmax.npy and the per-token outputs (tok_index / tok_layers / tok_cos / tok_norm) of score.py.

- against a brute-force reference (one plain HF forward per full sequence, no cache, no chunks, no prefix reuse;
  argmax = first token of the max, cos / norm per token in float64) on the tiny random checkpoint at chunk 16 with
  branched prefix trees: argmax equal (or a float32 near-tie), tok_cos / tok_norm within float16 rounding;
- a 4-shard run merged (copy and in-place) is bitwise identical to the single-process run, file by file;
- rows not scored are -1 in argmax; the tok files' layout follows the render;
- kill -9 in the middle of a tree, then resume: every output file bitwise identical to an uninterrupted run.

    .venv/bin/python -m pytest tests/test_argmax_tok.py -q
"""

import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import merge_shards  # noqa: E402
import score  # noqa: E402
from test_score import fake_probes, full_hidden_states, tiny_checkpoint  # noqa: E402
from test_shard import SCORE_FILES, assert_same_scores, multi_tree_render  # noqa: E402

TOK = "2,7"  # of the fake probes' layers [0, 2, 3, 7, 8]
CHUNK = "16"


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("argtok")
    tiny_checkpoint(tmp / "model")
    multi_tree_render(tmp / "render", np.random.default_rng(5))
    fake_probes(tmp / "probes", np.random.default_rng(6))
    common = ["--render", str(tmp / "render"), "--probes", str(tmp / "probes"), "--model", str(tmp / "model"),
              "--device", "cpu", "--dtype", "float32", "--chunk", CHUNK, "--flush-every", "1", "--tok-layers", TOK,
              "--verify", "2", "--verify-max-len", "700", "--verify-max-nll", "20"]
    score.main(common + ["--out", str(tmp / "single")])
    return tmp, common, score.Render(tmp / "render")


def brute_force(tmp, render):
    """Per passage row: argmax [dot, cos] (first max, offset in the passage) at every probe layer, and cos / norm
    per token at the tok layers, from one plain forward per full sequence (float64 projections)."""
    model = score.load_model(str(tmp / "model"), "cpu", torch.float32)[0]
    pm = json.loads((tmp / "probes" / "meta.json").read_text())
    P = np.load(tmp / "probes" / "probes.npy").astype(np.float64)
    V = P.transpose(1, 0, 2, 3).reshape(len(pm["layers"]), -1, P.shape[3])
    vn = np.linalg.norm(V, axis=2)
    tok = [int(x) for x in TOK.split(",")]
    out = {}
    with torch.inference_mode():
        for k, s in enumerate(render.seqs):
            rows = render.segments[k]["rows"]
            if not len(rows):
                continue
            ids = torch.as_tensor(np.array(render.tokens[s["offset"]:s["offset"] + s["length"]]), dtype=torch.long)
            hs = full_hidden_states(model, ids)
            for r in rows:
                p = render.passages[r]
                a, b = p["start"], p["end"]
                arg, top2, sc_all, cos_t, norm_t = [], [], [], [], []
                for li, slot in enumerate(pm["layers"]):
                    x = hs[slot][a:b].double().numpy()
                    xn = np.linalg.norm(x, axis=1)
                    d = x @ V[li].T
                    c = d / (xn[:, None] * vn[li][None])
                    sc = np.stack([d, c], -1)  # (len, V, 2)
                    arg.append(sc.argmax(0))
                    srt = np.sort(sc, 0)
                    top2.append(srt[-1] - srt[-2] if len(sc) > 1 else np.full(sc.shape[1:], np.inf))
                    sc_all.append(sc)
                    if slot in tok:
                        cos_t.append(c)
                        norm_t.append(xn)
                out[int(r)] = {"argmax": np.stack(arg), "gap": np.stack(top2), "scores": sc_all,
                               "cos": np.stack(cos_t, 1), "norm": np.stack(norm_t, 1)}
    return out


def test_against_brute_force(setup):
    tmp, common, render = setup
    out = tmp / "single"
    ref = brute_force(tmp, render)
    arg = np.load(out / "argmax.npy")
    ti = np.load(out / "tok_index.npy")
    tc, tn = np.load(out / "tok_cos.npy"), np.load(out / "tok_norm.npy")
    assert ti.tolist() == [0] + np.cumsum(render.ntokens).tolist()
    assert np.load(out / "tok_layers.npy").tolist() == [2, 7] and tc.dtype == np.float16 and tn.dtype == np.float16
    assert tc.shape == (ti[-1], 2, 6) and tn.shape == (ti[-1], 2) and arg.shape == (len(render.passages), 5, 6, 2)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["tok_layers"] == [2, 7] and meta["n_passage_tokens"] == int(ti[-1])
    exact = total = 0
    worst_cos = worst_norm = 0.0
    for r, rf in ref.items():
        g = arg[r].transpose(0, 1, 2)  # (layer, vector, 2)
        same = g == rf["argmax"]
        exact += int(same.sum())
        total += same.size
        for li, v, j in zip(*np.nonzero(~same)):  # only a float32 near-tie may differ
            sc = rf["scores"][li][:, v, j]
            assert sc.max() - sc[g[li, v, j]] <= 1e-5 * max(1.0, abs(sc.max())), (r, li, v, j)
        cos, norm = tc[ti[r]:ti[r + 1]].astype(np.float64), tn[ti[r]:ti[r + 1]].astype(np.float64)
        worst_cos = max(worst_cos, float(np.abs(cos - rf["cos"]).max()))
        worst_norm = max(worst_norm, float((np.abs(norm - rf["norm"]) / rf["norm"]).max()))
    print(f"argmax: {exact}/{total} identical to the brute force; tok_cos worst abs err {worst_cos:.1e}, "
          f"tok_norm worst rel err {worst_norm:.1e} (float16)")
    assert exact / total > 0.999
    assert worst_cos <= 2.5e-4 and worst_norm <= 5e-4  # float16 rounding (half an ulp) plus float32 noise


@pytest.mark.parametrize("mode", ["copy", "in-place"])
def test_four_shards_merge_bitwise(setup, mode):
    tmp, common, render = setup
    base = tmp / f"n4_{mode}"
    dirs = [base / f"shard_{i}" for i in range(4)]
    for i, d in enumerate(dirs):
        score.main(common + ["--out", str(d), "--shard", str(i), "--n-shards", "4"])
    plan = score.plan_shards(render, 4)
    for i, d in enumerate(dirs):  # own rows only: other shards' argmax rows stay 0 (sparse), never -1 or garbage
        a = np.load(d / "argmax.npy")
        own = np.concatenate([render.segments[k]["rows"] for k in plan[i]["seqs"]])
        assert (a[own] >= 0).all()
    merged = base / "merged"
    merge_shards.main([str(d) for d in dirs] + ["--render", str(tmp / "render"), "--out", str(merged),
                                                "--mode", mode, "--block", "3"])
    assert_same_scores(merged, tmp / "single")
    meta = json.loads((merged / "meta.json").read_text())
    assert meta["merge"]["mode"] == mode
    assert len(meta["history"]) == 4 and {h["shard"] for h in meta["history"]} == {0, 1, 2, 3}
    if mode == "in-place":
        moved = [d for d in dirs if (d / merge_shards.MOVED).exists()]
        assert len(moved) == 1 and not (moved[0] / "tok_cos.npy").exists()
        with pytest.raises(SystemExit, match="moved into a merged directory"):  # that shard cannot be merged again
            merge_shards.main([str(d) for d in dirs] + ["--render", str(tmp / "render"), "--out", str(base / "m2")])


def test_in_place_merge_failure_moves_back(setup, monkeypatch):
    """A failed in-place merge (here: a bad row found after the move) puts the moved arrays back."""
    tmp, common, render = setup
    base = tmp / "n2_fail"
    dirs = [base / f"shard_{i}" for i in range(2)]
    for i, d in enumerate(dirs):
        score.main(common + ["--out", str(d), "--shard", str(i), "--n-shards", "2"])
    bad = dirs[1] if (np.load(dirs[0] / "done.npy").sum() > np.load(dirs[1] / "done.npy").sum()) else dirs[0]
    a = np.load(bad / "argmax.npy", mmap_mode="r+")
    k = next(k for k in np.flatnonzero(np.load(bad / "done.npy")) if len(render.segments[k]["rows"]))
    a[render.segments[k]["rows"][0], 0, 0, 0] = 10 ** 6  # outside its passage
    a.flush()
    del a
    before = {d: sorted(p.name for p in d.iterdir()) for d in dirs}
    with pytest.raises(SystemExit, match="argmax.npy: rows"):
        merge_shards.main([str(d) for d in dirs] + ["--render", str(tmp / "render"), "--out", str(base / "m"),
                                                    "--mode", "in-place"])
    assert {d: sorted(p.name for p in d.iterdir()) for d in dirs} == before
    assert not (base / "m").exists() and not (base / "m.merging").exists()


def test_unscored_rows_are_minus_one(setup):
    tmp, common, render = setup
    out = tmp / "limited"
    score.main(common + ["--out", str(out), "--limit", "1", "--verify", "0"])
    done = np.load(out / "done.npy")
    arg = np.load(out / "argmax.npy")
    seq_of = np.array([p["seq"] for p in render.passages])
    assert done.any() and not done.all()
    assert (arg[~done[seq_of]] == -1).all() and (arg[done[seq_of]] >= 0).all()
    tn = np.load(out / "tok_norm.npy")
    ti = np.load(out / "tok_index.npy")
    for r in np.flatnonzero(~done[seq_of]):
        assert not tn[ti[r]:ti[r + 1]].any()


KILLER = r"""
import os, signal, sys
sys.path.insert(0, sys.argv[1])
import score
n = int(sys.argv[2])
calls = [0]
orig = score.run_chunk
def run_chunk(*a, **k):
    calls[0] += 1
    if calls[0] == n:
        os.kill(os.getpid(), signal.SIGKILL)
    return orig(*a, **k)
score.run_chunk = run_chunk
score.main(sys.argv[3:])
"""


def test_kill9_mid_tree_then_resume(setup):
    tmp, common, render = setup
    out = tmp / "killed"
    # the largest tree is the 2x rollout (sequences 5..9): chunk calls before it, then die inside it
    trees = render.trees
    big = max(trees, key=lambda t: sum(render.run_length[k] - render.start[k] for k in t))
    before = 0
    for t in trees:
        if t == big:
            break
        before += sum(len(score.chunk_bounds(render.run_length[k], 16, start=render.start[k],
                                             cuts={render.start[c] for c in render.children[k]})) for k in t)
    args = common + ["--out", str(out), "--verify", "0"]
    r = subprocess.run([sys.executable, "-c", KILLER, str(ROOT), str(before + 25), *args], capture_output=True,
                       text=True, timeout=600, check=False)
    assert r.returncode == -9, r.stdout + r.stderr
    done = np.load(out / "done.npy")
    assert done.any() and not done[big].any(), done
    # the killed tree had already written per-token values of its first sequence (before its done flag)
    ti = np.load(out / "tok_index.npy")
    tn = np.load(out / "tok_norm.npy")
    rows0 = render.segments[big[0]]["rows"]
    assert any(tn[ti[r]:ti[r + 1]].any() for r in rows0)
    score.main(common + ["--out", str(out)])  # resume (and verify)
    for f in SCORE_FILES:
        x, y = np.load(out / f), np.load(tmp / "single" / f)
        assert np.array_equal(x, y), f
    hist = json.loads((out / "meta.json").read_text())["history"]
    assert len(hist) == 2 and hist[0]["n_done_at_start"] == 0 and hist[1]["n_done_at_start"] == int(done.sum())
    assert all(h["code_sha256"]["score.py"] == score.sha256(ROOT / "score.py") for h in hist)
    assert json.loads((out / "verify.json").read_text())["ok"]


def test_provenance(setup):
    tmp, common, render = setup
    meta = json.loads((tmp / "single" / "meta.json").read_text())
    code = meta["code_sha256"]
    assert "score.py" in code and "merge_shards.py" in code and any(k.startswith("pod/") for k in code)
    assert code["score.py"] == score.sha256(ROOT / "score.py")
    assert set(meta["versions"]) >= {"torch", "transformers", "flash-linear-attention"}
    h = meta["history"][-1]
    assert h["pid"] > 0 and h["gpu"]["device"] == "cpu" and h["mode"] == "score" and "--tok-layers" in h["argv"]
    assert "model_revision" in meta


def test_tok_layers_none_and_mismatch(setup):
    tmp, common, render = setup
    out = tmp / "notok"
    args = [a for a in common if a not in ("--tok-layers", TOK)]
    score.main(args + ["--out", str(out), "--tok-layers", "none", "--limit", "1", "--verify", "0"])
    assert not (out / "tok_cos.npy").exists() and (out / "argmax.npy").exists()
    with pytest.raises(RuntimeError, match="tok-layers"):
        score.main(args + ["--out", str(out), "--tok-layers", "2"])
    with pytest.raises(SystemExit, match="not probe layers"):
        score.main(args + ["--out", str(tmp / "badtok"), "--tok-layers", "5"])


def test_tok_write_overhead(setup):
    """Time per token on the tiny model with and without --tok-layers (printed; the overhead must stay modest)."""
    import time

    tmp, common, render = setup
    times = {}
    for name, extra in (("none", ["--tok-layers", "none"]), ("tok", ["--tok-layers", "0,2,3,7"])):
        args = [a for a in common if a not in ("--tok-layers", TOK)] + extra + ["--verify", "0"]
        best = 1e9
        for rep in range(2):
            out = tmp / f"time_{name}_{rep}"
            t0 = time.perf_counter()
            score.main(args + ["--out", str(out)])
            best = min(best, time.perf_counter() - t0)
        times[name] = best
    n = sum(render.run_length[k] - render.start[k] for k in range(len(render.seqs)))
    print(f"tiny model, {n} tokens run: {times['none'] / n * 1e6:.0f} us/token without tok layers, "
          f"{times['tok'] / n * 1e6:.0f} us/token with 4 tok layers (+{(times['tok'] / times['none'] - 1) * 100:.0f}%)")
    assert times["tok"] < 3 * times["none"]
