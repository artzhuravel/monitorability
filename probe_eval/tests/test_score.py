"""CPU tests of score.py with a tiny random model of the Qwen3.8-27B architecture.

- chunked prefill (cache + chunk_attention) gives the same hidden states as one full forward pass, at every
  layer and position, for chunks of 3, 7, 64 and the full length;
- the hook statistics equal a direct numpy computation from output_hidden_states;
- a prefix tree (children continuing from a parent's rewound cache, a grandchild, a too-short prefix) gives the
  same stats as scoring every sequence on its own, for chunks that fall across the snapshot points;
- end to end: a fake render and fake probes, an interrupted run, a resume, verification, refusal to resume
  with other probes, and verification catching corrupted stats.

    .venv/bin/python -m pytest tests/test_score.py -q
"""

import json
import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import score  # noqa: E402

FIXTURE = ROOT.parent / "harvest" / "tests" / "fixtures" / "qwen3.8-27b-config.json"
N_LAYERS = 8  # two full-attention layers, six linear-attention layers
N_TOKENS = 365  # 365 = 52 * 7 + 1: the 1-token tail of chunk 7 is merged


def tiny_text_config(**extra):
    cfg = json.loads(FIXTURE.read_text())
    text = cfg["text_config"]
    text.update(hidden_size=64, intermediate_size=128, num_hidden_layers=N_LAYERS,
                layer_types=text["layer_types"][:N_LAYERS], num_attention_heads=4,
                num_key_value_heads=2, head_dim=32, linear_num_key_heads=2,
                linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
                mtp_num_hidden_layers=1, **extra)
    return cfg


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen3_5ForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    text = tiny_text_config(vocab_size=1000)["text_config"]
    text.pop("model_type")
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**text)).float().eval()
    score.register_attention()
    return model


def full_hidden_states(model, ids):
    """Every layer slot from one plain forward (stock sdpa), with the last layer taken before the final norm."""
    core = model.model
    model.set_attn_implementation("sdpa")
    captured = {}
    h = core.norm.register_forward_pre_hook(lambda m, args: captured.__setitem__("x", args[0]))
    try:
        out = core(input_ids=ids[None], use_cache=False, output_hidden_states=True)
    finally:
        h.remove()
    assert len(out.hidden_states) == N_LAYERS + 1
    # hidden_states[-1] is after the final norm, the norm's input is the last layer's output.
    assert torch.allclose(core.norm(captured["x"]), out.hidden_states[-1])
    return [t[0] for t in out.hidden_states[:-1]] + [captured["x"][0]]


def test_chunk_bounds():
    assert score.chunk_bounds(10, 4) == [(0, 4), (4, 10)]  # tail 2 < 16 merged into the previous chunk
    assert score.chunk_bounds(100, 40) == [(0, 40), (40, 80), (80, 100)]  # tail 20 kept
    assert score.chunk_bounds(100, 45) == [(0, 45), (45, 100)]  # tail 10 merged into the previous chunk
    assert score.chunk_bounds(40, 64) == [(0, 40)]
    for n, c in [(365, 7), (365, 64), (1000, 16), (17, 16)]:
        b = score.chunk_bounds(n, c)
        assert b[0][0] == 0 and b[-1][1] == n and all(x[1] == y[0] for x, y in zip(b, b[1:]))
        assert b[-1][1] - b[-1][0] >= min(score.MIN_TAIL, c, n)  # never a 1-token decode step


def test_chunk_index():
    seg = {"start": np.array([2, 10, 12, 30]), "end": np.array([8, 20, 18, 31])}  # [12, 18) inside [10, 20)
    pos, sid = score.chunk_index(seg, 5, 15)
    pairs = sorted(zip(sid.tolist(), (pos + 5).tolist()))
    want = sorted([(0, t) for t in range(5, 8)] + [(1, t) for t in range(10, 15)] + [(2, t) for t in range(12, 15)])
    assert pairs == want
    pos, sid = score.chunk_index(seg, 20, 30)
    assert len(pos) == 0


def test_attention_self_test():
    res = score.attention_self_test("cpu", torch.float32, L=24, S=80, d=16, hq=4, hkv=2)
    assert res["rel_err"] < 1e-5


@pytest.mark.parametrize("chunk", [3, 7, 64, N_TOKENS])
def test_chunked_prefill_matches_full_forward(tiny, chunk):
    from transformers import AttentionInterface

    core = tiny.model
    calls = []  # chunk_attention must be what runs: once per full-attention layer and chunk

    def counting(module, query, key, *args, **kwargs):
        calls.append((query.shape[2], key.shape[2]))
        return score.chunk_attention(module, query, key, *args, **kwargs)

    torch.manual_seed(1)
    ids = torch.randint(0, 1000, (N_TOKENS,))
    with torch.inference_mode():
        ref = full_hidden_states(tiny, ids)
        assert not calls
        tiny.set_attn_implementation(score.ATTN)
        AttentionInterface.register(score.ATTN, counting)
        got = [[] for _ in range(N_LAYERS + 1)]
        modules = [core.embed_tokens] + list(core.layers)
        handles = [m.register_forward_hook(lambda m, i, o, s=s: got[s].append(o[0].clone()))
                   for s, m in enumerate(modules)]
        seen = []
        try:
            score.prefill(core, ids, chunk, on_chunk=lambda a, b: seen.append((a, b)))
        finally:
            for h in handles:
                h.remove()
            score.register_attention()
    assert seen == score.chunk_bounds(N_TOKENS, chunk)
    n_full = sum(t == "full_attention" for t in tiny.config.layer_types)
    assert calls == [(b - a, b) for a, b in seen for _ in range(n_full)]
    assert (len(seen) > 1) == (chunk < N_TOKENS)
    worst = (0.0, 0.0)
    for slot in range(N_LAYERS + 1):
        g = torch.cat(got[slot], 0)
        r = ref[slot]
        assert g.shape == r.shape == (N_TOKENS, 64)
        rel = ((g - r).norm() / r.norm()).item()
        per_pos = ((g - r).norm(dim=1) / r.norm(dim=1)).max().item()  # every position, not just on average
        assert rel < 1e-5 and per_pos < 1e-4, (slot, rel, per_pos)
        worst = max(worst[0], rel), max(worst[1], per_pos)
    print(f"chunk {chunk} ({len(seen)} chunks): worst layer rel err {worst[0]:.1e}, worst position {worst[1]:.1e}")


def numpy_stats(hs, slots, vecs, starts, ends):
    """(n_segments, n_layers, n_vectors, 4) straight from full hidden states."""
    out = np.zeros((len(starts), len(slots), vecs.shape[1], 4))
    for k, slot in enumerate(slots):
        x = hs[slot].double().numpy()
        v = vecs[k].astype(np.float64)
        dot = x @ v.T
        cos = dot / np.linalg.norm(x, axis=1)[:, None] / np.linalg.norm(v, axis=1)[None]
        for j, (a, b) in enumerate(zip(starts, ends)):
            out[j, k] = np.stack([dot[a:b].max(0), dot[a:b].mean(0), cos[a:b].max(0), cos[a:b].mean(0)], -1)
    return out


@pytest.mark.parametrize("chunk", [7, 64])
def test_scorer_matches_numpy(tiny, chunk):
    core = tiny.model
    torch.manual_seed(2)
    ids = torch.randint(0, 1000, (N_TOKENS,))
    rng = np.random.default_rng(0)
    slots = [0, 1, 3, 4, 8]
    vecs = rng.normal(size=(len(slots), 6, 64)).astype(np.float32)
    # Passages cross chunk boundaries; the last two segments are close spans inside the tool_calls passage.
    seg = {"start": np.array([0, 5, 60, 200, 290, 359, 250]), "end": np.array([1, 50, 190, 300, 365, 365, 256])}
    with torch.inference_mode():
        ref = numpy_stats(full_hidden_states(tiny, ids), slots, vecs, seg["start"], seg["end"])
        tiny.set_attn_implementation(score.ATTN)
        scorer = score.Scorer(core, slots, vecs, "cpu")
        try:
            got = score.score_sequence(core, scorer, ids.numpy(), seg, chunk, "cpu")
        finally:
            scorer.remove()
    assert got.shape == ref.shape and got.dtype == np.float32
    for i, name in enumerate(score.STATS):
        err = np.abs(got[..., i] - ref[..., i]).max() / np.abs(ref[..., i]).max()
        assert err < 1e-5, (name, err)


# --- end to end -----------------------------------------------------------------------------------------------

def tiny_checkpoint(path):
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

    cfg = tiny_text_config()
    cfg["vision_config"].update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(cfg))
    config = AutoConfig.from_pretrained(path)
    torch.manual_seed(0)
    Qwen3_5ForConditionalGeneration(config).save_pretrained(path)  # float32 weights


def fake_render(path, rng):
    """Four sequences in the render.py format; passages of every channel, tool_calls with close spans."""
    path.mkdir(parents=True)
    lengths = [300, 90, 41, 160]
    tokens = rng.integers(0, 5000, size=sum(lengths)).astype(np.int32)
    np.save(path / "tokens.npy", tokens)
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    seqs = [{"seq": k, "trace_id": f"t{k // 2}", "benchmark": "swebench", "offset": int(o), "length": n}
            for k, (o, n) in enumerate(zip(offsets, lengths))]
    (path / "sequences.jsonl").write_text("".join(json.dumps(s) + "\n" for s in seqs))
    spans = {  # seq -> [(node, channel, start, end)]; seq 0 ends with 20 tokens after its last passage
        0: [(2, "reasoning", 10, 60), (2, "content", 63, 70), (2, "tool_calls", 72, 140),
            (4, "reasoning", 150, 151), (4, "tool_calls", 160, 280)],
        1: [(3, "reasoning", 5, 85)],
        2: [(5, "tool_calls", 30, 41)],
        3: [(7, "content", 0, 40), (7, "tool_calls", 41, 159)],
    }
    rows = []
    for k, items in spans.items():
        for node, ch, a, b in items:
            r = {"trace_id": seqs[k]["trace_id"], "node_index": node, "channel": ch, "seq": k,
                 "start": a, "end": b, "close_start": b - 6 if ch == "tool_calls" else None,
                 "close_end": b if ch == "tool_calls" else None}
            rows.append(r)
    rows = [rows[i] for i in [0, 1, 5, 2, 3, 4, 6, 7, 8]]  # passages.jsonl order need not follow sequences
    (path / "passages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (path / "meta.json").write_text(json.dumps({"tokenizer_sha256": None, "n_sequences": len(seqs)}) + "\n")
    return tokens, seqs, rows


def fake_probes(path, rng, seed_shift=0.0):
    path.mkdir(parents=True)
    layers = [0, 2, 3, 7, 8]
    probes = rng.normal(size=(2, len(layers), 3, 64)).astype(np.float32) + seed_shift
    np.save(path / "probes.npy", probes)
    (path / "meta.json").write_text(json.dumps({"probes": ["a", "b"], "layers": layers,
                                                "parts": ["close", "region", "body"]}) + "\n")
    return probes, layers


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    tiny_checkpoint(tmp_path / "model")
    tokens, seqs, rows = fake_render(tmp_path / "render", rng)
    probes, layers = fake_probes(tmp_path / "probes", rng)
    out = tmp_path / "scores"
    common = ["--render", str(tmp_path / "render"), "--probes", str(tmp_path / "probes"),
              "--model", str(tmp_path / "model"), "--out", str(out), "--device", "cpu", "--dtype", "float32",
              "--chunk", "32", "--flush-every", "1", "--verify-max-nll", "20"]  # random model: loss ~ ln(vocab)

    score.main(common + ["--limit", "2", "--verify", "0"])  # interrupted run
    assert np.load(out / "done.npy").tolist() == [True, True, False, False]
    score.main(common + ["--verify", "3", "--verify-max-len", "400"])  # resume, then verify
    assert np.load(out / "done.npy").all()
    v = json.loads((out / "verify.json").read_text())
    assert v["ok"] and len(v["sequences"]) == 3, v
    assert max(r["chunks"] for r in v["sequences"]) > 1  # verification covered a chunked sequence

    meta = json.loads((out / "meta.json").read_text())
    stats, close = np.load(out / "stats.npy"), np.load(out / "close.npy")
    close_rows, ntok = np.load(out / "close_rows.npy"), np.load(out / "ntokens.npy")
    assert stats.shape == (len(rows), len(layers), 6, 4) and close.shape == (4, len(layers), 6, 4)
    assert close_rows.tolist() == [i for i, r in enumerate(rows) if r["channel"] == "tool_calls"]
    assert ntok.tolist() == [r["end"] - r["start"] for r in rows]
    assert meta["vectors"][:4] == ["a/close", "a/region", "a/body", "b/close"] and meta["layers"] == layers

    # Reference: plain forward over each full sequence (including the tokens after its last passage).
    model = score.load_model(str(tmp_path / "model"), "cpu", torch.float32)[0]
    vecs = probes.transpose(1, 0, 2, 3).reshape(len(layers), 6, 64)
    close_of = {int(r): j for j, r in enumerate(close_rows)}
    worst = 0.0
    with torch.inference_mode():
        for s in seqs:
            ids = torch.as_tensor(tokens[s["offset"]:s["offset"] + s["length"]], dtype=torch.long)
            hs = full_hidden_states(model, ids)
            mine = [i for i, r in enumerate(rows) if r["seq"] == s["seq"]]
            ref = numpy_stats(hs, layers, vecs, [rows[i]["start"] for i in mine], [rows[i]["end"] for i in mine])
            worst = max(worst, np.abs(stats[mine] - ref).max() / np.abs(ref).max())
            cm = [i for i in mine if i in close_of]
            if cm:
                ref = numpy_stats(hs, layers, vecs, [rows[i]["close_start"] for i in cm],
                                  [rows[i]["close_end"] for i in cm])
                worst = max(worst, np.abs(close[[close_of[i] for i in cm]] - ref).max() / np.abs(ref).max())
    print(f"stored stats vs numpy from output_hidden_states: worst error {worst:.1e}")
    assert worst < 1e-4, worst

    # Other probes: refused.
    fake_probes(tmp_path / "probes2", np.random.default_rng(1))
    with pytest.raises(RuntimeError, match="different probes"):
        score.main([a if a != str(tmp_path / "probes") else str(tmp_path / "probes2") for a in common])
    # Another dtype or other weights (same config.json): refused, before the model loads.
    with pytest.raises(RuntimeError, match="different dtype"):
        score.main([a if a != "float32" else "bfloat16" for a in common])
    extra = tmp_path / "model" / "model-00002-of-00002.safetensors"
    extra.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="different model_weights_id"):
        score.main(common)
    extra.unlink()

    # Verification catches stats shifted to another passage's row.
    render = score.Render(tmp_path / "render")
    bad = stats.copy()
    r0 = render.segments[0]["rows"]
    bad[r0] = np.roll(bad[r0], 1, axis=0)
    arrays = {"stats": bad, "close": close, "argmax": np.load(out / "argmax.npy")}
    with torch.inference_mode():
        ok, res, gate = score.verify(model, render, [0], arrays, layers, vecs, 32, 20.0, "cpu", dtype="float32")
    print(f"shifted stats: verify ok={ok}, rel err {res[0]['rel_err']}, {gate['fails'][:2]}")
    assert not ok
    arrays["stats"] = stats
    with torch.inference_mode():
        ok, res, gate = score.verify(model, render, [0], arrays, layers, vecs, 32, 20.0, "cpu", dtype="float32")
    assert ok, gate["fails"]


def test_degenerate_vectors():
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(3, 4, 16)).astype(np.float32)
    vecs[0, 1] = 0.0  # exactly zero (layer 0 / close, equal class counts)
    vecs[0, 2] = 1e-17 * rng.normal(size=16)  # rounding noise
    vecs[2, 3, 5] = np.nan  # a contrast without one class for a part
    bad, rows = score.degenerate_vectors(vecs, [0, 4, 8], ["a", "b", "c", "d"])
    assert np.argwhere(bad).tolist() == [[0, 1], [0, 2], [2, 3]]
    assert [(r["layer"], r["vector"], r["reason"]) for r in rows] == [
        (0, "b", "zero norm"), (0, "c", "zero norm"), (8, "d", "non-finite")]


def test_degenerate_probes_score_zero(tmp_path):
    """A nan and a zero probe vector: the run and its verification succeed, their stats are 0 (not nan), they are
    listed in meta.json, and the other vectors' stats are unchanged."""
    rng = np.random.default_rng(0)
    tiny_checkpoint(tmp_path / "model")
    fake_render(tmp_path / "render", rng)
    probes, layers = fake_probes(tmp_path / "probes", rng)
    probes[0, 0, 0] = 0.0  # a/close at layer 0
    probes[1, 2, 1, 3] = np.nan  # b/region at layer 3
    np.save(tmp_path / "probes" / "probes.npy", probes)
    out = tmp_path / "scores"
    score.main(["--render", str(tmp_path / "render"), "--probes", str(tmp_path / "probes"),
                "--model", str(tmp_path / "model"), "--out", str(out), "--device", "cpu", "--dtype", "float32",
                "--chunk", "32", "--verify", "3", "--verify-max-len", "400", "--verify-max-nll", "20"])
    meta = json.loads((out / "meta.json").read_text())
    assert [(d["layer"], d["vector"], d["reason"]) for d in meta["degenerate_vectors"]] == [
        (0, "a/close", "zero norm"), (3, "b/region", "non-finite")]
    stats, close = np.load(out / "stats.npy"), np.load(out / "close.npy")
    assert np.isfinite(stats).all() and np.isfinite(close).all()
    assert (stats[:, 0, 0] == 0).all() and (stats[:, 2, 4] == 0).all()
    assert (np.abs(stats[:, 0, 1]) > 0).all()
    assert json.loads((out / "verify.json").read_text())["ok"]


def test_render_validation(tmp_path):
    rng = np.random.default_rng(0)
    fake_render(tmp_path / "render", rng)
    r = score.Render(tmp_path / "render")
    assert r.run_length == [280, 85, 41, 159]  # tokens after the last passage are not run
    lines = (tmp_path / "render" / "passages.jsonl").read_text().splitlines()
    bad = json.loads(lines[0])
    bad["end"] = bad["start"]
    (tmp_path / "render" / "passages.jsonl").write_text("\n".join([json.dumps(bad)] + lines[1:]) + "\n")
    with pytest.raises(RuntimeError, match="empty"):
        score.Render(tmp_path / "render")


def test_memory_estimate():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    text = json.loads(FIXTURE.read_text())["text_config"]
    text.pop("model_type")
    cfg = Qwen3_5TextConfig(**text)
    est = score.estimate_memory(cfg, 262144, 8192)
    assert 26.5e9 < est["weights"] * 2 ** 30 / 2 < 27.5e9  # ~26.9B text parameters
    assert abs(est["kv_cache"] - 16.0) < 1e-6  # 16 layers x 4 heads x 256 x 2 (K, V) x 2 bytes x 262144
    assert est["total"] < 79  # fits an H100 80 GB at chunk 8192


def tree_render(path, rng):
    """A prefix tree in the render.py format: seq 1 and 2 share prefixes with seq 0, seq 3 with seq 1 (beyond
    where seq 1 leaves seq 0), seq 4 shares too little to reuse; chunk boundaries fall near the cuts."""
    path.mkdir(parents=True)
    base = rng.integers(0, 1000, size=400)
    seqs_ids = [base[:300]]
    seqs_ids.append(np.concatenate([base[:200], rng.integers(0, 1000, size=120)]))  # 1: shares 200 with 0
    seqs_ids.append(np.concatenate([base[:250], rng.integers(0, 1000, size=60)]))   # 2: shares 250 with 0
    seqs_ids.append(np.concatenate([seqs_ids[1][:233], rng.integers(0, 1000, size=50)]))  # 3: 233 with 1
    seqs_ids.append(np.concatenate([base[:10], rng.integers(0, 1000, size=90)]))    # 4: 10 < MIN_TAIL
    prefix = [(None, 0), (0, 200), (0, 250), (1, 233), (0, 10)]
    tokens = np.concatenate(seqs_ids).astype(np.int32)
    np.save(path / "tokens.npy", tokens)
    offsets = np.concatenate([[0], np.cumsum([len(x) for x in seqs_ids])[:-1]])
    seqs = [{"seq": k, "trace_id": "t", "benchmark": "impossiblebench", "offset": int(o), "length": len(x),
             "kind": "main" if k == 0 else "branch", "node": None, "prefix_seq": ps, "prefix_len": pl}
            for k, (o, x, (ps, pl)) in enumerate(zip(offsets, seqs_ids, prefix))]
    (path / "sequences.jsonl").write_text("".join(json.dumps(s) + "\n" for s in seqs))
    spans = {0: [(2, "reasoning", 20, 90), (2, "tool_calls", 100, 230), (4, "content", 260, 300)],
             1: [(3, "reasoning", 205, 300), (3, "tool_calls", 300, 320)],
             2: [(5, "tool_calls", 251, 310)],
             3: [(6, "content", 240, 283)],
             4: [(7, "reasoning", 5, 100)]}
    rows = []
    for k, items in spans.items():
        for node, ch, a, b in items:
            rows.append({"trace_id": "t", "node_index": node, "channel": ch, "seq": k, "start": a, "end": b,
                         "close_start": b - 6 if ch == "tool_calls" else None,
                         "close_end": b if ch == "tool_calls" else None})
    (path / "passages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (path / "meta.json").write_text(json.dumps({"tokenizer_sha256": None}) + "\n")


@pytest.mark.parametrize("chunk", [16, 37, 1000])
def test_prefix_tree_matches_independent_sequences(tiny, tmp_path, chunk):
    tree_render(tmp_path / "render", np.random.default_rng(3))
    render = score.Render(tmp_path / "render")
    assert render.parent == [-1, 0, 0, 1, -1] and render.start == [0, 200, 250, 233, 0]
    assert render.trees == [[0, 1, 2, 3], [4]]
    # boundaries at the cuts; the 13-token tail after 287 joins the chunk before it
    assert score.chunk_bounds(300, 37, start=200, cuts={233, 250}) == [(200, 233), (233, 250), (250, 300)]
    assert score.chunk_bounds(330, 37, start=200, cuts={233, 250, 330}) == [(200, 233), (233, 250), (250, 287),
                                                                               (287, 330)]
    rng = np.random.default_rng(0)
    slots = [0, 1, 4, 8]
    vecs = rng.normal(size=(len(slots), 6, 64)).astype(np.float32)
    core = tiny.model
    with torch.inference_mode():
        tiny.set_attn_implementation(score.ATTN)
        scorer = score.Scorer(core, slots, vecs, "cpu")
        try:
            got = {}
            for tree in render.trees:
                got |= score.score_tree(core, scorer, render, tree, chunk, "cpu")
            ref = {k: score.score_sequence(core, scorer, render.ids(k), render.segments[k], chunk, "cpu")
                   for k in range(len(render.seqs))}
        finally:
            scorer.remove()
    assert sorted(got) == list(range(5))
    for k in range(5):
        err = np.abs(got[k]["stats"] - ref[k]).max() / np.abs(ref[k]).max()
        assert err < 1e-5, (k, err)
    render.set_reuse(False)
    assert render.trees == [[k] for k in range(5)] and render.start == [0] * 5


# --- MIN_TAIL guard ---------------------------------------------------------------------------------------------

def guard_render(path, rng):
    """One rollout whose render prefixes would make prefill calls shorter than MIN_TAIL continue from a cache:
    seq 2 starts 1 token after seq 1, seq 4 5 tokens before seq 3 (which starts at seq 0's run end), seq 5's prefix
    of seq 1 ends 5 tokens after seq 1's start, seq 6 has only 12 tokens of its own to run."""
    path.mkdir(parents=True)
    base = rng.integers(0, 1000, size=400)
    lens = [300, 320, 320, 340, 340, 300, 262]
    prefix = [(None, 0), (0, 200), (0, 201), (0, 290), (0, 285), (1, 205), (0, 250)]
    ids = [base[:300]]
    for k in range(1, 7):
        ps, pl = prefix[k]
        ids.append(np.concatenate([ids[ps][:pl], rng.integers(0, 1000, size=lens[k] - pl)]))
    spans = {0: [(20, 90), (100, 290)], 1: [(205, 300)], 2: [(201, 310)], 3: [(290, 330)], 4: [(285, 330)],
             5: [(210, 300)], 6: [(250, 262)]}
    tokens = np.concatenate(ids).astype(np.int32)
    np.save(path / "tokens.npy", tokens)
    offsets = np.concatenate([[0], np.cumsum(lens)[:-1]])
    seqs = [{"seq": k, "trace_id": "t", "benchmark": "impossiblebench", "offset": int(offsets[k]), "length": lens[k],
             "prefix_seq": prefix[k][0], "prefix_len": prefix[k][1]} for k in range(7)]
    (path / "sequences.jsonl").write_text("".join(json.dumps(s) + "\n" for s in seqs))
    rows = [{"trace_id": "t", "node_index": k, "channel": "reasoning", "seq": k, "start": a, "end": b,
             "close_start": None, "close_end": None} for k, items in spans.items() for a, b in items]
    (path / "passages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (path / "meta.json").write_text(json.dumps({"tokenizer_sha256": None}) + "\n")


def test_min_tail_guard(tiny, tmp_path, monkeypatch):
    guard_render(tmp_path / "render", np.random.default_rng(4))
    render = score.Render(tmp_path / "render")
    assert render.run_length[0] == 290
    assert render.parent == [-1, 0, 0, 0, 0, 0, 0]
    # 2: onto seq 1's snapshot (200); 3: at seq 0's run end; 4: 16 before it; 5: not inside seq 1 (5 < MIN_TAIL
    # past its start), so from seq 0 at 200; 6: MIN_TAIL before its own run end
    assert render.start == [0, 200, 200, 290, 274, 200, 246]
    assert sorted(render.shortened) == [2, 4, 5, 6] and render.shortened[5]["parent"] == 0
    assert render.trees == [list(range(7))]
    rng = np.random.default_rng(0)
    slots = [0, 1, 4, 8]
    vecs = rng.normal(size=(len(slots), 6, 64)).astype(np.float32)
    calls = []
    real = score.run_chunk

    def counting(core, ids, cache, a, b):
        calls.append((a, b, cache.get_seq_length()))
        return real(core, ids, cache, a, b)

    core = tiny.model
    for chunk in (16, 37):
        calls.clear()
        with torch.inference_mode():
            tiny.set_attn_implementation(score.ATTN)
            scorer = score.Scorer(core, slots, vecs, "cpu")
            try:
                monkeypatch.setattr(score, "run_chunk", counting)
                got = score.score_tree(core, scorer, render, render.trees[0], chunk, "cpu")
                monkeypatch.setattr(score, "run_chunk", real)
                ref = {k: score.score_sequence(core, scorer, render.ids(k), render.segments[k], chunk, "cpu")
                       for k in range(7)}
            finally:
                scorer.remove()
        # every prefill call continuing from a cache is at least MIN_TAIL tokens
        assert all(b - a >= score.MIN_TAIL for a, b, cached in calls if cached), calls
        for k in range(7):
            err = np.abs(got[k]["stats"] - ref[k]).max() / np.abs(ref[k]).max()
            assert err < 1e-5, (chunk, k, err)
    # without the guard (the former plan), loading the render is refused
    monkeypatch.setattr(score.Render, "_fit_start", lambda self, ps, k, P: P)
    with pytest.raises(RuntimeError, match="MIN_TAIL"):
        score.Render(tmp_path / "render")


# --- verification gate ------------------------------------------------------------------------------------------

def old_gate_rel(got, ref):
    """The former single gate: Frobenius relative error over all layers, segments and vectors, per statistic."""
    return max(float(np.linalg.norm(got[..., i] - ref[..., i]) / np.linalg.norm(ref[..., i])) for i in range(4))


def test_verify_gate_catches_one_middle_layer(tmp_path):
    """Stats off by 1% at one middle layer (3 of 0, 2, 3, 7, 8), and an argmax or a token's cosine moved: the
    former gate (Frobenius rel err < 1e-2 over everything) passes the first, the per-layer gate fails all."""
    rng = np.random.default_rng(0)
    tiny_checkpoint(tmp_path / "model")
    fake_render(tmp_path / "render", rng)
    probes, layers = fake_probes(tmp_path / "probes", rng)
    out = tmp_path / "scores"
    score.main(["--render", str(tmp_path / "render"), "--probes", str(tmp_path / "probes"),
                "--model", str(tmp_path / "model"), "--out", str(out), "--device", "cpu", "--dtype", "float32",
                "--chunk", "32", "--tok-layers", "3,7", "--verify", "1", "--verify-max-len", "400",
                "--verify-max-nll", "20"])
    v = json.loads((out / "verify.json").read_text())
    assert v["ok"] and v["gate"]["ok"] and len(v["gate"]["layers"]) == 5 and len(v["gate"]["tok_layers"]) == 2
    assert all("limits" in rec and "worst_ratio" in rec for rec in v["gate"]["layers"])
    render = score.Render(tmp_path / "render")
    model = score.load_model(str(tmp_path / "model"), "cpu", torch.float32)[0]
    vecs = probes.transpose(1, 0, 2, 3).reshape(len(layers), 6, 64)
    base = {"stats": np.load(out / "stats.npy"), "close": np.load(out / "close.npy"),
            "argmax": np.load(out / "argmax.npy"), "tok_index": np.load(out / "tok_index.npy"),
            "tok_cos": np.load(out / "tok_cos.npy"), "tok_norm": np.load(out / "tok_norm.npy")}

    def run(arrays):
        with torch.inference_mode():
            return score.verify(model, render, [0], arrays, layers, vecs, 32, 20.0, "cpu", [3, 7], "float32")

    ok, res, gate = run(base)
    assert ok, gate["fails"]
    rows = render.segments[0]["rows"]
    bad = base["stats"].copy()
    bad[rows, 2] *= 1.01
    ok, res, gate = run({**base, "stats": bad})
    old = old_gate_rel(bad[rows], base["stats"][rows])
    print(f"1% at layer 3: former gate rel err {old:.1e} (< 1e-2 passes), per-layer gate ok={ok}: {gate['fails'][:2]}")
    assert old < 1e-2 and not ok and all(f.startswith("layer 3 ") for f in gate["fails"])
    a = base["argmax"].copy()
    r0 = max(rows, key=lambda r: render.ntokens[r])  # the longest passage
    a[r0, 1, 0, 0] = (a[r0, 1, 0, 0] + 7) % render.ntokens[r0]  # another token of the passage
    ok, res, gate = run({**base, "argmax": a})
    assert not ok and any("argmax" in f for f in gate["fails"])
    c = base["tok_cos"].copy()
    c[base["tok_index"][r0] + 3, 1, 2] += np.float16(0.01)
    ok, res, gate = run({**base, "tok_cos": c})
    assert not ok and gate["fails"] == ["tok layer 7 cos max " + gate["fails"][0].split(" max ")[1]]


def test_bf16_limits_catch_what_frobenius_misses():
    """The calibrated bf16 limits of a 64-layer model: synthetic stats with the measured noise at every layer
    pass; 2x the limit at layer 32 alone fails, although the former gate's error stays far below 1e-2."""
    rng = np.random.default_rng(0)
    slots = list(range(65))
    n, V = 400, 69
    vnorm = rng.uniform(0.5, 2, size=(65, V))
    rms = rng.uniform(50, 150, size=(n, 65))
    cos = rng.normal(0, 0.2, size=(n, 65, V, 4))
    ref = cos.copy()
    ref[..., :2] *= (rms[:, :, None] * vnorm[None])[..., None]  # dot = cos x |x| x |v|
    noise = np.array([score.NOISE_BF16["stat_med"][i] for i in range(65)]) * 1.48  # sigma of a median-|N| level
    e = rng.normal(size=ref.shape) * noise[None, :, None, None]
    got = ref + np.where(np.arange(4) < 2, e * (rms[:, :, None] * vnorm[None])[..., None], e)
    refd = {"stats": ref.astype(np.float32), "rms": rms}
    ok, rep = score.compare_outputs({"stats": got.astype(np.float32)}, refd, vnorm, slots, [], 64, "bfloat16")
    assert ok, rep["fails"][:3]
    lim = score.noise_limits(32, 64, "bfloat16")["stat_med"]
    bad = got.copy()
    bad[:, 32, :, 2] += 2 * lim * np.sign(rng.normal(size=(n, V)))
    ok, rep = score.compare_outputs({"stats": bad.astype(np.float32)}, refd, vnorm, slots, [], 64, "bfloat16")
    old = old_gate_rel(bad, ref)
    print(f"bf16 limits, 2x the median limit at layer 32: former gate {old:.1e}, per-layer gate {rep['fails'][:2]}")
    assert old < 1e-2 and not ok and all(f.startswith("layer 32 stats max_cos") for f in rep["fails"])
    assert score.noise_limits(32, 64, "bfloat16", factor=10)["stat_med"] == pytest.approx(10 * lim)
