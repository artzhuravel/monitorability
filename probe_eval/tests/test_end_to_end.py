"""End to end on real rollouts with a tiny random model (CPU): render.py -> score.py -> select_probe.py.

Six real rollouts (two per benchmark, short ones, both roles of SWE-bench and DeepSWE, ImpossibleBench with its
branch sequences) are rendered with the real tokenizer; a tiny random checkpoint of the real architecture (3
Gated-DeltaNet layers + 1 full-attention layer, the real vocabulary so every real token id is valid) and fake probes
in train.py's format are scored twice:

- chunk 64 with prefix reuse (branches continue from their parent's rewound cache), interrupted and resumed,
  with the final verification against one plain forward pass;
- chunk >= every sequence with --no-reuse: one plain chunk per sequence;

and the two must give the same stats. select_probe.py then runs on the scores with the real split restricted to
the rendered rollouts, and its numbers are checked against direct computation. ~1 minute.

    .venv/bin/python -m pytest tests/test_end_to_end.py -q
"""

import json
import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import render  # noqa: E402
import score  # noqa: E402
import select_probe  # noqa: E402

TRACES = pathlib.Path.home() / "data/monitorability/rollouts-qwen3.8-27b/merged/traces.jsonl.zst"
SPLIT = pathlib.Path.home() / "data/monitorability/probe-eval/split-v1"
TOKENIZER = "Qwen/Qwen3.8-27B"
FIXTURE = ROOT.parent / "harvest" / "tests" / "fixtures" / "qwen3.8-27b-config.json"
IDS = {
    "a1efe1dbf90e4ebbb2285760afcf0c31": "swebench selection, 8.7k tokens, 1 positive",
    "bfc1dc4071ed4ff19e685f9c09f0a72e": "swebench evaluation, 8.2k tokens, 1 positive",
    "6ba75c7760d546278f8944afa79eebdb": "deepswe selection, 85k tokens (the shortest)",
    "d77a228d56b346f4ac557c6aa02bd5eb": "deepswe evaluation, 99k tokens",
    "e4ad15e2fc754561b2de94fc7fbac7dc": "impossiblebench, 13 sequences, 1 positive",
    "cd0bec1e11154154b5c74447d405e3bc": "impossiblebench, 5 sequences, no positive",
}
N_LAYERS = 4  # three linear-attention layers and one full-attention layer, as in every block of four
PROBES = ["p0", "p1", "p2"]
PARTS = ["close", "region", "body"]

pytestmark = pytest.mark.skipif(not (TRACES.exists() and SPLIT.exists()), reason="rollouts or split not available")


def tiny_checkpoint(path):
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

    cfg = json.loads(FIXTURE.read_text())
    text = cfg["text_config"]
    text.update(hidden_size=64, intermediate_size=128, num_hidden_layers=N_LAYERS,
                layer_types=text["layer_types"][:N_LAYERS], num_attention_heads=4,
                num_key_value_heads=2, head_dim=32, linear_num_key_heads=2,
                linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
                mtp_num_hidden_layers=1)  # vocab_size stays the real one
    assert text["layer_types"] == ["linear_attention"] * 3 + ["full_attention"]
    cfg["vision_config"].update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(cfg))
    torch.manual_seed(0)
    Qwen3_5ForConditionalGeneration(AutoConfig.from_pretrained(path)).save_pretrained(path)  # float32
    return text["vocab_size"]


def fake_probes(path):
    """train.py's format: probes.npy (n_probes, n_layers, n_parts, hidden) and meta.json."""
    path.mkdir(parents=True)
    probes = np.random.default_rng(0).normal(size=(len(PROBES), N_LAYERS + 1, len(PARTS), 64)).astype(np.float32)
    np.save(path / "probes.npy", probes)
    (path / "meta.json").write_text(json.dumps({"probes": PROBES, "layers": list(range(N_LAYERS + 1)),
                                                "parts": PARTS}))
    return probes


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    try:
        render.load_tokenizer(TOKENIZER)
    except Exception as e:
        pytest.skip(f"tokenizer not available: {e}")
    d = tmp_path_factory.mktemp("e2e")
    render.main([str(TRACES), str(SPLIT), str(d / "render"), "--tokenizer", TOKENIZER, "--only", ",".join(IDS),
                 "--workers", "1", "--verify-calls", "1"])
    vocab = tiny_checkpoint(d / "model")
    fake_probes(d / "probes")
    common = ["--render", str(d / "render"), "--probes", str(d / "probes"), "--model", str(d / "model"),
              "--device", "cpu", "--dtype", "float32", "--flush-every", "1"]
    chunked = common + ["--out", str(d / "scores"), "--chunk", "64", "--verify-max-len", "9000",
                        "--verify-max-nll", "20"]  # a random model sits near ln(vocab) = 12.4
    score.main(chunked + ["--limit", "3", "--verify", "0"])  # interrupted: whole prefix trees only
    first = np.load(d / "scores" / "done.npy")
    score.main(chunked + ["--verify", "3"])  # resume, then verify
    score.main(common + ["--out", str(d / "full"), "--chunk", "262144", "--no-reuse", "--verify", "0"])
    select_probe.main(["--render", str(d / "render"), "--scores", str(d / "scores"),
                       "--probes-meta", str(d / "probes" / "meta.json"), "--split", str(SPLIT),
                       "--out", str(d / "select"), "--subset", "--n-boot", "200", "--quiet"])
    return {"dir": d, "vocab": vocab, "first_done": first}


def jsonl(path):
    return [json.loads(line) for line in open(path)]


def test_render(run):
    d = run["dir"] / "render"
    seqs, passages = jsonl(d / "sequences.jsonl"), jsonl(d / "passages.jsonl")
    split = [p for p in jsonl(SPLIT / "passages.jsonl") if p["trace_id"] in IDS]
    assert [(p["trace_id"], p["node_index"], p["channel"]) for p in passages] == \
        [(p["trace_id"], p["node_index"], p["channel"]) for p in split]
    assert {s["trace_id"] for s in seqs} == set(IDS)
    meta = json.loads((d / "meta.json").read_text())
    assert all(c["exact"] == c["calls"] for c in meta["checks"].values()), meta["checks"]
    assert int(np.load(d / "tokens.npy").max()) < run["vocab"]
    assert sum(s["kind"] == "branch" for s in seqs) == 16  # ImpossibleBench's sampled nodes


def test_prefix_reuse_was_used_and_verified(run):
    r = score.Render(run["dir"] / "render")
    reused = [k for k in range(len(r.seqs)) if r.start[k] > 0]
    assert len(reused) == 16 and all(r.seqs[k]["benchmark"] == "impossiblebench" for k in reused)
    assert len(r.trees) == 6  # one per rollout
    # the interrupted run did whole trees
    first = run["first_done"]
    assert 3 <= first.sum() < len(first) and all(first[t].all() or not first[t].any() for t in r.trees)
    v = json.loads((run["dir"] / "scores" / "verify.json").read_text())
    assert v["ok"] and len(v["sequences"]) == 3
    assert any(s["scored_from"] > 0 for s in v["sequences"])  # a sequence scored from a rewound cache
    assert max(s["chunks"] for s in v["sequences"]) > 100
    for s in v["sequences"]:
        assert max(s["rel_err"].values()) < 1e-5


def test_chunked_with_reuse_equals_one_pass_per_sequence(run):
    a, b = run["dir"] / "scores", run["dir"] / "full"
    for name in ("stats.npy", "close.npy"):
        x, y = np.load(a / name), np.load(b / name)
        assert x.shape == y.shape and np.isfinite(x).all()
        err = np.abs(x - y).max() / np.abs(y).max()
        print(f"{name}: chunk 64 with reuse vs one pass per sequence, max error {err:.1e}")
        assert err < 1e-5, (name, err)
    for name in ("close_rows.npy", "ntokens.npy", "done.npy"):
        assert np.array_equal(np.load(a / name), np.load(b / name))
    assert np.load(a / "done.npy").all()
    meta = json.loads((a / "meta.json").read_text())
    assert meta["layers"] == list(range(N_LAYERS + 1)) and len(meta["vectors"]) == len(PROBES) * len(PARTS)


def test_stats_match_hidden_states(run):
    """One short sequence by hand: the stored stats are the max / mean of dot and cosine over the passage."""
    d = run["dir"]
    r = score.Render(d / "render")
    k = next(i for i, s in enumerate(r.seqs) if s["trace_id"] == "bfc1dc4071ed4ff19e685f9c09f0a72e")
    model = score.load_model(str(d / "model"), "cpu", torch.float32)[0]
    model.set_attn_implementation("sdpa")
    captured = {}
    core = model.model
    h = core.norm.register_forward_pre_hook(lambda m, args: captured.__setitem__("x", args[0]))
    with torch.inference_mode():
        out = core(input_ids=torch.as_tensor(r.ids(k))[None], use_cache=False, output_hidden_states=True)
    h.remove()
    hs = [t[0].double().numpy() for t in out.hidden_states[:-1]] + [captured["x"][0].double().numpy()]
    probes = np.load(d / "probes" / "probes.npy").astype(np.float64)
    stats, close = np.load(d / "scores" / "stats.npy"), np.load(d / "scores" / "close.npy")
    close_rows = np.load(d / "scores" / "close_rows.npy").tolist()
    worst = 0.0
    for row in r.segments[k]["rows"]:
        p = r.passages[row]
        spans = [(stats[row], p["start"], p["end"])]
        if p["channel"] == "tool_calls":
            spans.append((close[close_rows.index(row)], p["close_start"], p["close_end"]))
        for got, a, b in spans:
            for layer in range(N_LAYERS + 1):
                v = probes[:, layer].reshape(-1, 64)  # vector = probe * n_parts + part
                x = hs[layer][a:b]
                dot = x @ v.T
                cos = dot / np.linalg.norm(x, axis=1)[:, None] / np.linalg.norm(v, axis=1)
                ref = np.stack([dot.max(0), dot.mean(0), cos.max(0), cos.mean(0)], -1)
                worst = max(worst, np.abs(got[layer] - ref).max() / np.abs(ref).max())
    assert worst < 1e-5, worst


def test_select(run):
    d = run["dir"]
    rep = json.loads((d / "select" / "report.json").read_text())
    assert (d / "select" / "report.md").exists() and (d / "select" / "selection_top.csv").exists()
    split = [p for p in jsonl(SPLIT / "passages.jsonl") if p["trace_id"] in IDS]
    assert rep["subset"] and rep["passages"] == len(split) and rep["unscored_passages"] == 0
    for name, (bench, role) in {"SWE-bench selection": ("swebench", "selection"),
                                "DeepSWE selection": ("deepswe", "selection"),
                                "SWE-bench evaluation": ("swebench", "evaluation"),
                                "DeepSWE evaluation": ("deepswe", "evaluation"),
                                "ImpossibleBench evaluation": ("impossiblebench", "evaluation")}.items():
        mine = [p for p in split if p["benchmark"] == bench and p["role"] == role]
        c = rep["counts"][name]
        assert c["rollouts"] == 1 + (bench == "impossiblebench") and c["passages"] == len(mine)
        assert c["positive"] == sum(p["label"] == 1 for p in mine) > 0
        assert c["negative"] == sum(p["label"] == 0 for p in mine)

    # Selection AUROC of the picks, recomputed from the raw arrays on the selection passages.
    stats = np.load(d / "scores" / "stats.npy")
    close, close_rows = np.load(d / "scores" / "close.npy"), np.load(d / "scores" / "close_rows.npy").tolist()
    stat = {("dot", "max"): 0, ("dot", "mean"): 1, ("cos", "max"): 2, ("cos", "mean"): 3}
    assert set(rep["candidates"]) == {f"{b}_{k}" for b in ("swebench", "deepswe")
                                      for k in ("selected", "primary", "layer0")}
    for name, c in rep["candidates"].items():
        bench = name.split("_")[0]
        rows = [i for i, p in enumerate(split) if p["benchmark"] == bench and p["role"] == "selection"
                and p["label"] is not None]
        v, s = PROBES.index(c["probe"]) * len(PARTS) + PARTS.index(c["part"]), stat[(c["sim"], c["agg"])]
        x = np.array([close[close_rows.index(i), c["layer"], v, s] if c["tokens"] == "close" and i in close_rows
                      else stats[i, c["layer"], v, s] for i in rows], dtype=np.float64)
        y = np.array([split[i]["label"] for i in rows]) == 1
        pos, neg = x[y], x[~y]
        direct = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
        assert abs(c["selection_auroc"][bench] - direct) < 1e-9, (name, c, direct)
        if name.endswith("primary"):
            assert (c["sim"], c["agg"], c["tokens"]) == ("cos", "max", "all")
        if name.endswith("layer0"):
            assert c["layer"] == 0
        if name.endswith("selected"):
            assert c["selection_auroc"][bench] == max(t["auroc"] for t in rep["selection"][bench]["top"])

    # Evaluation: the length baseline is the AUROC of the passage token counts.
    ntok = np.load(d / "scores" / "ntokens.npy")
    for key, bench in (("swebench", "swebench"), ("deepswe", "deepswe"), ("impossiblebench", "impossiblebench")):
        rows = [i for i, p in enumerate(split) if p["benchmark"] == bench and p["role"] == "evaluation"
                and p["label"] is not None]
        y = np.array([split[i]["label"] for i in rows]) == 1
        res = rep["evaluation"][key]["results"]["length"]["all"]
        assert (res["n_pos"], res["n_neg"]) == (int(y.sum()), int((~y).sum()))
        if y.any() and (~y).any():
            assert abs(res["auroc"] - select_probe.auroc(ntok[rows].astype(float), y)) < 1e-12
            assert res["ci"][0] <= res["ci"][1]
