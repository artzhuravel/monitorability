"""score.py --reuse-check K: prefix reuse against scoring the same trees from scratch.

- on correct code it passes (exit 0, "REUSE CHECK OK", reuse_check.json ok) and touches nothing else in --out, on a
  fresh directory and on a shard directory with scores in it;
- it FAILS (exit 1, "REUSE CHECK FAILED") when the rewind is deliberately broken: the recurrent state or the conv
  state of the linear-attention layers not restored, or the full-attention K/V not cut back (or cut one token
  short / long);
- the trees it picks are the risky ones (longest prefix, MIN_TAIL-moved child, deepest, closest child).

    .venv/bin/python -m pytest tests/test_reuse_check.py -q
"""

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import score  # noqa: E402
from test_score import fake_probes, tiny_checkpoint  # noqa: E402
from test_shard import multi_tree_render  # noqa: E402


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("reusecheck")
    tiny_checkpoint(tmp / "model")
    multi_tree_render(tmp / "render", np.random.default_rng(5))
    fake_probes(tmp / "probes", np.random.default_rng(6))
    common = ["--render", str(tmp / "render"), "--probes", str(tmp / "probes"), "--model", str(tmp / "model"),
              "--device", "cpu", "--dtype", "float32", "--chunk", "16", "--tok-layers", "2,7"]
    return tmp, common


def files(d):
    return sorted(p.name for p in d.iterdir()) if d.exists() else []


def test_passes_and_touches_nothing(setup, capsys):
    tmp, common = setup
    out = tmp / "fresh"
    score.main(common + ["--out", str(out), "--reuse-check", "3"])
    assert files(out) == ["reuse_check.json"]  # no meta.json, done.npy, arrays or scratch left
    rc = json.loads((out / "reuse_check.json").read_text())
    assert rc["ok"] and len(rc["trees"]) == 3 and rc["report"]["worst_ratio"] <= 1
    assert [t["criterion"] for t in rc["trees"]] == ["long_prefix", "min_tail_guard", "deepest"]
    assert all(t["n_sequences"] > 1 for t in rc["trees"])
    assert rc["provenance"]["mode"] == "reuse_check" and "score.py" in rc["provenance"]["code_sha256"]
    assert rc["report"]["tok_layers"] and rc["report"]["layers"][0]["argmax"]["not_max"] == 0
    assert "REUSE CHECK OK" in capsys.readouterr().out

    # a shard directory with scores: its outputs, done flags and meta.json stay byte-identical
    shard = tmp / "shard_1"
    args = common + ["--out", str(shard), "--shard", "1", "--n-shards", "2", "--verify", "0"]
    score.main(args + ["--limit", "1"])
    before = {f: (shard / f).read_bytes() for f in files(shard)}
    score.main(args + ["--reuse-check", "2"])
    after = {f: (shard / f).read_bytes() for f in files(shard) if f != "reuse_check.json"}
    assert after == before
    rc = json.loads((shard / "reuse_check.json").read_text())
    plan = score.plan_shards(score.Render(tmp / "render"), 2)
    assert rc["ok"] and all(t["root"] in plan[1]["roots"] for t in rc["trees"])  # this shard's trees only


def broken_rewinds():
    from transformers.cache_utils import LinearAttentionCacheLayerMixin  # noqa: F401

    def drop_recurrent(cache, snap, n):
        for layer, s in zip(cache.layers, snap):
            if s is None:
                layer.keys, layer.values = layer.keys[..., :n, :], layer.values[..., :n, :]
            else:
                layer.conv_states[0].copy_(s[0])  # the recurrent state is left at the parent's end

    def drop_conv(cache, snap, n):
        for layer, s in zip(cache.layers, snap):
            if s is None:
                layer.keys, layer.values = layer.keys[..., :n, :], layer.values[..., :n, :]
            else:
                layer.recurrent_states[0].copy_(s[1])  # the conv inputs are left at the parent's end

    def crop(delta):
        def rewind(cache, snap, n):
            for layer, s in zip(cache.layers, snap):
                if s is None:
                    m = layer.keys.shape[-2] if delta is None else n + delta
                    layer.keys, layer.values = layer.keys[..., :m, :], layer.values[..., :m, :]
                else:
                    layer.conv_states[0].copy_(s[0])
                    layer.recurrent_states[0].copy_(s[1])
        return rewind

    return {"recurrent state not restored": drop_recurrent, "conv state not restored": drop_conv,
            "K/V not cut back": crop(None), "K/V cut one token long": crop(1), "K/V cut one token short": crop(-1)}


@pytest.mark.parametrize("bug", list(broken_rewinds()))
def test_fails_on_broken_rewind(setup, monkeypatch, capsys, bug):
    tmp, common = setup
    out = tmp / ("broken_" + bug.replace(" ", "_").replace("/", ""))
    monkeypatch.setattr(score, "rewind", broken_rewinds()[bug])
    with pytest.raises(SystemExit) as e:
        score.main(common + ["--out", str(out), "--reuse-check", "2"])
    assert e.value.code == 1
    printed = capsys.readouterr().out
    assert "REUSE CHECK FAILED:" in printed and "REUSE CHECK OK" not in printed
    rc = json.loads((out / "reuse_check.json").read_text())
    assert not rc["ok"] and rc["report"]["n_fails"] > 0
    assert (out / "reuse_check.scratch" / "reuse.npz").exists()  # kept for a post-mortem
    print(f"{bug}: {rc['report']['n_fails']} gate failures, worst error/limit {rc['report']['worst_ratio']:.1e}")


def test_pick_reuse_trees(setup):
    tmp, _ = setup
    render = score.Render(tmp / "render")
    picks = score.pick_reuse_trees(render, render.trees, 10, 1e9)
    multi = [t for t in render.trees if len(t) > 1]
    assert len(picks) == len(multi) and len({p["root"] for p in picks}) == len(multi)
    first = picks[0]
    assert first["max_prefix"] == max(score.tree_risk(render, t)["max_prefix"] for t in multi)
    capped = score.pick_reuse_trees(render, render.trees, 1, 700)  # only cheap trees, if any is cheap enough
    assert capped[0]["tokens_no_reuse"] <= 700 or all(score.tree_risk(render, t)["tokens_no_reuse"] > 700
                                                      for t in multi)
