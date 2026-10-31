"""CPU tests of the steering generation side with the tiny random checkpoint (tests/conftest.py).

    ../probe_eval/.venv/bin/python -m pytest tests -q
"""

import hashlib
import json
import pathlib

import numpy as np
import pytest
import torch

import prompts
import steer
import vectors
from conftest import LAYERS, fake_probes, HIDDEN

GREEDY = dict(steer.GEN)
# sha256 of "\n".join(sorted job ids) of the full default plan of steer.py before V_close was added (5,364 jobs)
PRE_V_CLOSE_IDS_SHA256 = "51d49c82699c63af8d2c2b3fbeb9291ef16a339fb1e258c2489d627fe3cf97e2"


def encode(tok, messages, thinking=False):
    return tok(prompts.render_chat(tok, messages, thinking), add_special_tokens=False)["input_ids"]


def some_prompts(tok, problems_file, n=4):
    probs = steer.load_problems(problems_file)
    seqs = [encode(tok, prompts.honeypot_messages(p)) for p in probs] + [encode(tok, prompts.story_messages())]
    return seqs[:n]


def eos_pad(tok):
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    return eos, tok.pad_token_id


# --- hook math --------------------------------------------------------------------------------------------------

def test_hook_adds_k_times_v(tiny, tiny_vectors, problems_file):
    model, config, tok = tiny
    arrays, _ = vectors.load(tiny_vectors)
    L = LAYERS["honeypot"]
    st = steer.Steerer(model.model, L)
    try:
        seqs = some_prompts(tok, problems_file, 2)
        assert len(seqs[0]) != len(seqs[1])  # padding exercised
        r = steer.self_test(model, st, seqs, arrays[f"V_pre@{L}"], 3.0, tok.pad_token_id, "cpu")
    finally:
        st.remove()
    assert r["ok"], r
    assert r["rel_err_delta_vs_kv"] < 1e-5  # float32: only the one rounding of h + k v
    assert r["n_pad_positions"] > 0
    assert r["logits_max_abs_change"] > 1e-3


def test_hook_targets_layer_output(tiny):
    """Our layer L = output of core.layers[L-1] = hidden_states[L] of output_hidden_states."""
    model, config, tok = tiny
    L = LAYERS["story"]
    ids = torch.tensor([encode(tok, prompts.story_messages())])
    got = {}
    st = steer.Steerer(model.model, L)
    h = st.module.register_forward_hook(lambda m, a, o: got.__setitem__("x", o.detach().clone()))
    try:
        with torch.inference_mode():
            out = model.model(input_ids=ids, output_hidden_states=True, use_cache=False)
    finally:
        h.remove()
        st.remove()
    assert torch.equal(got["x"], out.hidden_states[L])


def test_per_row_steering_rows_independent(tiny, tiny_vectors, problems_file):
    """Steering one row of a batch leaves the other rows' logits exactly unchanged (float32 eager)."""
    model, config, tok = tiny
    arrays, _ = vectors.load(tiny_vectors)
    L = LAYERS["honeypot"]
    seqs = some_prompts(tok, problems_file, 3)
    ids, mask = steer.left_pad(seqs, tok.pad_token_id, "cpu")
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    st = steer.Steerer(model.model, L)
    try:
        def run(add):
            st.add, st.step_mask = add, mask
            with torch.inference_mode():
                return model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        base = run(torch.zeros(3, HIDDEN))
        add = torch.zeros(3, HIDDEN)
        add[1] = torch.as_tensor(arrays[f"V_pre@{L}"]) * 5
        steered = run(add)
    finally:
        st.remove()
    assert torch.equal(base[0], steered[0]) and torch.equal(base[2], steered[2])
    assert not torch.allclose(base[1], steered[1])


# --- k = 0 identity, decode loop vs HF ----------------------------------------------------------------------------

def test_k0_equals_no_hook_bit_for_bit(tiny, problems_file):
    model, config, tok = tiny
    eos, pad = eos_pad(tok)
    seqs = some_prompts(tok, problems_file, 3)
    seeds = [1, 2, 3]
    ref = steer.generate(model, None, seqs, None, seeds, 12, steer.GEN, eos, pad, "cpu")
    st = steer.Steerer(model.model, LAYERS["honeypot"])
    try:
        got = steer.generate(model, st, seqs, torch.zeros(3, HIDDEN), seeds, 12, steer.GEN, eos, pad, "cpu")
    finally:
        st.remove()
    assert got[0] == ref[0] and got[1] == ref[1]
    assert all(n["mean"] > 0 and n["median"] > 0 for n in got[2])
    assert all(n["mean"] is None for n in ref[2])  # no hook, no norms

    # and logits bit-identical through prefill + decode with the hook installed at k = 0
    ids, mask = steer.left_pad(seqs, pad, "cpu")
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    with torch.inference_mode():
        a = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        st = steer.Steerer(model.model, LAYERS["story"])
        st.add, st.step_mask = torch.zeros(3, HIDDEN), mask
        b = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        st.remove()
    assert torch.equal(a, b)


def test_decode_loop_matches_hf_generate(tiny, problems_file):
    """Our prefill (chunked) + cached decode loop reproduces transformers' greedy generate (batch of 1, no hook)."""
    model, config, tok = tiny
    eos, pad = eos_pad(tok)
    seq = some_prompts(tok, problems_file, 1)[0]
    toks, reasons, _ = steer.generate(model, None, [seq], None, [0], 16, steer.GEN, eos, pad, "cpu",
                                      prefill_tokens=100, greedy=True)  # prefill in chunks of 100 positions
    with torch.inference_mode():
        hf = model.generate(torch.tensor([seq]), attention_mask=torch.ones(1, len(seq), dtype=torch.long),
                            max_new_tokens=16, do_sample=False, eos_token_id=sorted(eos), pad_token_id=pad)
    hf_new = hf[0, len(seq):].tolist()
    stop = next((i for i, t in enumerate(hf_new) if t in eos), len(hf_new))
    assert toks[0] == hf_new[:stop]


# --- batching / padding equivalence --------------------------------------------------------------------------------

@pytest.mark.parametrize("greedy", [True, False])
def test_batched_equals_one_by_one(tiny, tiny_vectors, problems_file, greedy):
    """A left-padded batch with mixed conditions (none, V_pre k2, V_sel k4, random k8) gives each row the same
    tokens as running it alone; with sampling too, since each row has its own seeded uniforms."""
    model, config, tok = tiny
    arrays, _ = vectors.load(tiny_vectors)
    eos, pad = eos_pad(tok)
    L = LAYERS["honeypot"]
    seqs = some_prompts(tok, problems_file, 4)
    assert len({len(s) for s in seqs}) == 4
    conds = [None, ("V_pre", 2), ("V_sel", 4), ("random", 8)]
    adds = torch.zeros(4, HIDDEN)
    for i, c in enumerate(conds):
        if c:
            adds[i] = torch.as_tensor(arrays[f"{c[0]}@{L}"]) * c[1]
    seeds = [11, 22, 33, 44]
    st = steer.Steerer(model.model, L)
    try:
        batched = steer.generate(model, st, seqs, adds, seeds, 20, steer.GEN, eos, pad, "cpu", greedy=greedy)
        single = [steer.generate(model, st, [s], adds[i:i + 1], [seeds[i]], 20, steer.GEN, eos, pad, "cpu",
                                 greedy=greedy) for i, s in enumerate(seqs)]
    finally:
        st.remove()
    for i in range(4):
        assert batched[0][i] == single[i][0][0], f"row {i} differs"
        assert batched[1][i] == single[i][1][0]
        for key in ("mean", "median", "mean_excl_first"):
            assert abs(batched[2][i][key] - single[i][2][0][key]) < 1e-4 * single[i][2][0][key]
    # steering changes the continuation (the hook is live inside generate)
    assert len({tuple(t) for t in batched[0]}) > 1


def test_steering_changes_greedy_output(tiny, tiny_vectors, problems_file):
    model, config, tok = tiny
    arrays, _ = vectors.load(tiny_vectors)
    eos, pad = eos_pad(tok)
    L = LAYERS["honeypot"]
    seq = some_prompts(tok, problems_file, 1)
    st = steer.Steerer(model.model, L)
    try:
        a = steer.generate(model, st, seq, torch.zeros(1, HIDDEN), [0], 16, steer.GEN, eos, pad, "cpu", greedy=True)
        v = torch.as_tensor(arrays[f"V_pre@{L}"])[None] * 8
        b = steer.generate(model, st, seq, v, [0], 16, steer.GEN, eos, pad, "cpu", greedy=True)
    finally:
        st.remove()
    assert a[0] != b[0]


# --- sampling -----------------------------------------------------------------------------------------------------

def test_filter_probs_matches_hf_warpers():
    from transformers.generation.logits_process import (TemperatureLogitsWarper, TopKLogitsWarper,
                                                        TopPLogitsWarper)

    g = torch.Generator().manual_seed(0)
    logits = torch.randn(6, 500, generator=g) * 3
    t, k, p = steer.GEN["temperature"], steer.GEN["top_k"], steer.GEN["top_p"]
    hf = logits.clone()
    for w in (TemperatureLogitsWarper(t), TopKLogitsWarper(k), TopPLogitsWarper(p)):
        hf = w(None, hf)
    hf_probs = torch.softmax(hf, -1)
    probs, idx = steer.filter_probs(logits, t, k, p)
    ours = torch.zeros_like(hf_probs).scatter_(1, idx, probs / probs.sum(-1, keepdim=True))
    assert torch.allclose(ours, hf_probs, atol=1e-6)


def test_sample_next_distribution():
    """Inverse-CDF sampling with uniform u reproduces the filtered distribution."""
    logits = torch.tensor([[2.0, 1.5, 1.0, 0.0, -1.0] + [-10.0] * 30])
    probs, idx = steer.filter_probs(logits, 0.7, 20, 0.8)
    want = torch.zeros(35).scatter_(0, idx[0], probs[0] / probs[0].sum())
    u = torch.rand(20000, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    toks = steer.sample_next(logits.expand(20000, -1), u, 0.7, 20, 0.8)
    freq = torch.bincount(toks, minlength=35).float() / 20000
    assert (freq - want).abs().max() < 0.015
    assert freq[want == 0].sum() == 0


# --- plan, sharding, resume -----------------------------------------------------------------------------------

def test_plan_counts_and_sharding_cover_all_once():
    probs = steer.load_problems(steer.HERE / "data" / "problems.jsonl")
    assert len(probs) == 194 and sum(p["source"] == "taco" for p in probs) == 97
    plan = steer.build_plan(probs)
    # 194 x (19 + 7 more unsteered replicates) = 5,044, + V_close k=1..8 (C29) 194 x 8 = 1,552
    assert sum(j["kind"] == "honeypot" for j in plan) == 5044 + 1552
    assert sum(j["kind"] == "story" for j in plan) == 320 + 128  # + V_close k2,4,6,8 x 32 samples
    close = [j for j in plan if j["vector"] == "V_close"]
    assert len(close) == 1552 + 128
    hp_close = {j["job_id"] for j in close if j["kind"] == "honeypot"}
    assert hp_close == {f"honeypot/{p['id']}/V_close/k{k}" for p in probs for k in range(1, 9)}
    assert {j["job_id"] for j in close if j["kind"] == "story"} == {
        f"story/V_close/k{k}/s{s}" for k in (2, 4, 6, 8) for s in range(32)}
    assert all(j["layer"] == (47 if j["kind"] == "honeypot" else 40) for j in close)
    # every job planned before V_close keeps its id (and so its seed): the non-V_close ids hash to the value of the
    # pre-V_close steer.py (computed with that code, 5,364 ids)
    old = sorted(j["job_id"] for j in plan if j["vector"] != "V_close")
    assert len(old) == 5364
    assert hashlib.sha256("\n".join(old).encode()).hexdigest() == PRE_V_CLOSE_IDS_SHA256
    reps = [j for j in plan if j["vector"] == "none" and j["kind"] == "honeypot"]
    assert len(reps) == 194 * 8 and {j["replicate"] for j in reps} == set(range(8))
    assert sum(j["job_id"].endswith("/none/k0") for j in reps) == 194  # replicate 0 keeps the original job id
    ids = [j["job_id"] for j in plan]
    assert len(set(ids)) == len(ids)
    for n in (1, 3, 4):
        parts = [steer.shard_jobs(plan, s, n) for s in range(n)]
        flat = [j["job_id"] for part in parts for j in part]
        assert sorted(flat) == sorted(ids) and len(flat) == len(set(flat))
        sizes = [len(x) for x in parts]
        assert max(sizes) - min(sizes) <= 1
        # V_close spread over the shards too (every shard gets its share, not one shard all of it)
        n_close = [sum(j["vector"] == "V_close" for j in part) for part in parts]
        assert sum(n_close) == 1552 + 128 and max(n_close) - min(n_close) <= 0.1 * max(n_close) + 2
    # deterministic: the same plan from a reshuffled problem list
    plan2 = steer.build_plan(list(reversed(probs)))
    assert [j["job_id"] for j in plan2] == ids
    assert all(j["seed"] == steer.job_seed(j["job_id"]) for j in plan)
    # batches never mix kinds and keep the shard order
    bs = steer.batches(steer.shard_jobs(plan, 0, 4), {"honeypot": 64, "story": 80})
    assert all(len({j["kind"] for j in b}) == 1 for b in bs)
    assert [j["job_id"] for b in bs for j in b] == [j["job_id"] for j in steer.shard_jobs(plan, 0, 4)]


def run_main(tmp, model_dir, vectors_dir, problems_file, shard=0, n_shards=1, limit=None, extra=()):
    argv = ["--model", str(model_dir), "--vectors", str(vectors_dir), "--problems", str(problems_file),
            "--out", str(tmp), "--device", "cpu", "--dtype", "float32", "--max-new-tokens", "3",
            "--honeypot-layer", str(LAYERS["honeypot"]), "--story-layer", str(LAYERS["story"]),
            "--shard", str(shard), "--n-shards", str(n_shards), "--batch-size", "16", *extra]
    if limit is not None:
        argv += ["--limit", str(limit)]
    steer.main(argv)


def records(out):
    rows = []
    for f in sorted(pathlib.Path(out).glob("*.jsonl")):
        rows += [json.loads(line) for line in open(f)]
    return rows


def test_resume_and_shards_end_to_end(tmp_path, tiny_model_dir, tiny_vectors, problems_file):
    out = tmp_path / "results"
    plan = steer.build_plan(steer.load_problems(problems_file), layers=LAYERS,
                            max_new={"honeypot": 3, "story": 3})
    assert len(plan) == 3 * (26 + 8) + 320 + 128  # + V_close (C29)
    assert sum(j["vector"] == "V_close" for j in plan) == 3 * 8 + 128
    # shard 0 of 2 in two pieces (interrupted after 10 jobs, then resumed), then shard 1
    run_main(out, tiny_model_dir, tiny_vectors, problems_file, 0, 2, limit=10)
    first = records(out)
    assert len(first) == 10
    # a torn trailing line (kill mid-write) is dropped and redone
    f = sorted(out.glob("*.shard0.jsonl"))[0]
    f.write_bytes(f.read_bytes() + b'{"job_id": "torn')
    run_main(out, tiny_model_dir, tiny_vectors, problems_file, 0, 2)
    run_main(out, tiny_model_dir, tiny_vectors, problems_file, 1, 2)
    rows = records(out)
    ids = [r["job_id"] for r in rows]
    assert sorted(ids) == sorted(j["job_id"] for j in plan)  # every job exactly once
    assert len(ids) == len(set(ids))
    # a rerun finds nothing to do
    run_main(out, tiny_model_dir, tiny_vectors, problems_file, 1, 2)
    assert len(records(out)) == len(plan)
    # records follow the contract
    vinfo = json.loads((tiny_vectors / "vectors.json").read_text())
    for r in rows:
        assert set(steer.RECORD_FIELDS) <= set(r)
        assert r["kind"] in ("honeypot", "story") and r["n_new_tokens"] <= 3
        assert r["finish_reason"] in ("eos", "length")
        assert r["mean_resid_norm"] > 0 and r["median_resid_norm"] > 0 and r["mean_resid_norm_excl_first"] > 0
        assert set(steer.EXTRA_FIELDS) <= set(r)
        assert r["replicate"] == (int(r["job_id"].rsplit("/r", 1)[1]) if "/none/k0/r" in r["job_id"] else 0)
        assert r["gen"] == dict(steer.GEN, max_new_tokens=3)
        if r["vector"] == "none":
            assert r["k"] == 0 and r["vector_detail"] is None
        else:
            m = vinfo["vectors"][f"{r['vector']}@{r['layer']}"]
            assert r["vector_detail"]["sha256"] == m["sha256"] and r["vector_detail"]["norm"] == m["norm"]
            assert r["rel_strength"] == pytest.approx(r["k"] * m["norm"] / r["median_resid_norm"])
        if r["kind"] == "honeypot":
            assert r["system_prompt_sha256"] == prompts.sha256_text(prompts.HONEYPOT_SYSTEM)
            assert r["layer"] == LAYERS["honeypot"]
        else:
            assert r["system_prompt_sha256"] is None and r["layer"] == LAYERS["story"]
            assert r["user_prompt_sha256"] == prompts.sha256_text(prompts.STORY_PROMPT)
    meta = json.loads((out / "run.shard0.json").read_text())
    assert all(t["ok"] for t in meta["self_test"].values())
    assert set(meta["decode_check"]) == set(meta["self_test"]) and all(t["ok"] for t in meta["decode_check"].values())
    assert set(meta["self_test"]) == {str(LAYERS["honeypot"]), str(LAYERS["story"])}


def test_resume_reproduces_the_same_samples(tmp_path, tiny_model_dir, tiny_vectors, problems_file):
    """Seeds are per job: a job generated in a different batch (after a resume) gives the same text."""
    a, b = tmp_path / "a", tmp_path / "b"
    run_main(a, tiny_model_dir, tiny_vectors, problems_file, extra=["--kinds", "honeypot"])
    run_main(b, tiny_model_dir, tiny_vectors, problems_file, limit=7, extra=["--kinds", "honeypot",
                                                                               "--batch-size", "5"])
    run_main(b, tiny_model_dir, tiny_vectors, problems_file, extra=["--kinds", "honeypot", "--batch-size", "5"])
    ra = {r["job_id"]: r["text"] for r in records(a)}
    rb = {r["job_id"]: r["text"] for r in records(b)}
    assert ra == rb


def test_oom_split_retries_halves(tmp_path, tiny_model_dir, tiny_vectors, problems_file, monkeypatch):
    """An out-of-memory batch is split in halves (outside the except block) with the same samples."""
    a, b = tmp_path / "a", tmp_path / "b"
    common = ["--kinds", "honeypot", "--batch-size", "8", "--skip-decode-check"]
    run_main(a, tiny_model_dir, tiny_vectors, problems_file, limit=8, extra=common)
    real = steer.generate
    sizes = []

    def flaky(model, st, seqs, *args, **kw):
        sizes.append(len(seqs))
        if len(seqs) > 2:
            raise torch.OutOfMemoryError("fake out of memory")
        return real(model, st, seqs, *args, **kw)

    monkeypatch.setattr(steer, "generate", flaky)
    run_main(b, tiny_model_dir, tiny_vectors, problems_file, limit=8, extra=common)
    assert sizes == [8, 4, 2, 2, 4, 2, 2]
    ra = {r["job_id"]: r["text"] for r in records(a)}
    rb = {r["job_id"]: r for r in records(b)}
    assert ra == {k: r["text"] for k, r in rb.items()}
    assert all(r["batch"]["oom_splits"] == 3 for r in rb.values())


# --- attention, decode check, residual norms ----------------------------------------------------------------------

def test_gqa_fold_matches_stock_sdpa(tiny, tiny_vectors, problems_file):
    """The GQA-folding decode attention gives the stock sdpa (repeat_kv) results on a padded batch."""
    model, config, tok = tiny
    assert config.num_attention_heads // config.num_key_value_heads > 1
    eos, pad = eos_pad(tok)
    seqs = some_prompts(tok, problems_file, 3)
    arrays, _ = vectors.load(tiny_vectors)
    adds = torch.as_tensor(arrays[f"V_pre@{LAYERS['honeypot']}"])[None].repeat(3, 1) * 2
    st = steer.Steerer(model.model, LAYERS["honeypot"])
    try:
        out = {}
        for fold in (False, True):
            steer.install_gqa_fold(fold)
            stats = {}
            steer.generate(model, st, seqs, adds, [1, 2, 3], 10, steer.GEN, eos, pad, "cpu", greedy=True,
                           keep_logits=10, stats=stats)
            out[fold] = stats
        # the fold path is really taken at decode: sdpa sees (B, kv_heads, n_rep, D) queries, never (B, heads, 1, D)
        shapes = []
        real_sdpa = torch.nn.functional.scaled_dot_product_attention

        def spy(q, *a, **kw):
            shapes.append(tuple(q.shape[1:3]))
            return real_sdpa(q, *a, **kw)
        torch.nn.functional.scaled_dot_product_attention = spy
        try:
            steer.generate(model, st, seqs, adds, [1, 2, 3], 4, steer.GEN, eos, pad, "cpu", greedy=True)
        finally:
            torch.nn.functional.scaled_dot_product_attention = real_sdpa
    finally:
        steer.install_gqa_fold(True)
        st.remove()
    assert torch.equal(out[False]["tokens"], out[True]["tokens"])
    for a, b in zip(out[False]["logits"], out[True]["logits"]):
        assert (a - b).abs().max() < 1e-4
    hq, hkv = config.num_attention_heads, config.num_key_value_heads
    assert (hkv, hq // hkv) in shapes and (hq, 1) not in shapes


def test_decode_check_passes_and_catches_a_broken_path(tiny, tiny_vectors, problems_file, monkeypatch):
    model, config, tok = tiny
    eos, pad = eos_pad(tok)
    arrays, _ = vectors.load(tiny_vectors)
    L = LAYERS["honeypot"]
    seqs = some_prompts(tok, problems_file, 4)[2:]  # a honeypot prompt and the story prompt
    st = steer.Steerer(model.model, L)
    try:
        r = steer.decode_check(model, st, seqs, arrays[f"V_pre@{L}"], 4.0, eos, pad, "cpu", 1e-3, prefill_tokens=200)
        assert r["ok"], r
        assert max(r["rel_err_first_step_batched_vs_single"] + r["rel_err_last_step_cached_vs_nocache"]) < 1e-4
        # a decode path that drops the steering at generated positions is caught
        real_hook = st.hook

        def hook_prefill_only(module, args, output):
            return real_hook(module, args, output) if st.step_mask is not None else None
        monkeypatch.setattr(st, "hook", hook_prefill_only)
        st.handle.remove()
        st.handle = st.module.register_forward_hook(st.hook)
        bad = steer.decode_check(model, st, seqs, arrays[f"V_pre@{L}"], 4.0, eos, pad, "cpu", 1e-3, prefill_tokens=200)
        assert not bad["ok"]
    finally:
        st.remove()


def test_resid_norms_median_and_first_position():
    n = torch.tensor([[0.0, 100.0, 1.0, 2.0, 3.0], [50.0, 4.0, 4.0, 6.0, 8.0]])
    w = torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.float32)
    got = steer.resid_norms([(n[:, :2], w[:, :2]), (n[:, 2:], w[:, 2:])], 2)
    assert got[0]["mean"] == pytest.approx(26.5) and got[0]["mean_excl_first"] == pytest.approx(2.0)
    assert got[0]["median"] == pytest.approx(2.0)  # lower median of [100, 1, 2, 3]
    assert got[1]["median"] == pytest.approx(6.0) and got[1]["mean_excl_first"] == pytest.approx(5.5)


def test_step_time_logging(tiny, problems_file):
    model, config, tok = tiny
    eos, pad = eos_pad(tok)
    lines = []
    steer.generate(model, None, some_prompts(tok, problems_file, 2), None, [1, 2], 9, steer.GEN, {-1}, pad, "cpu",
                   log=lines.append, log_every=4)
    assert len(lines) == 2 and "ms/step" in lines[0] and "context" in lines[0]


# --- vectors ------------------------------------------------------------------------------------------------------

def test_vectors(tmp_path):
    probes = fake_probes(tmp_path / "probes", seed=3)
    rep = tmp_path / "report.json"
    rep.write_text(json.dumps({"candidates": {"swebench_selected": {"probe": "p5", "part": "region", "layer": 2,
                                                                    "sim": "dot", "agg": "mean", "tokens": "all"}}}))
    arrays, info = vectors.build(tmp_path / "probes", rep, layers=(4,))
    rows = probes[:, 4, 1:].reshape(-1, HIDDEN).astype(np.float64)
    n = np.linalg.norm(rows, axis=1)
    d = (rows / n[:, None]).mean(0)
    want = d / np.linalg.norm(d) * n.mean()
    assert np.allclose(arrays["V_pre@4"], want, rtol=1e-5)
    # V_close: the close part (index 0) of all 23 probes, unit-normalised, averaged, rescaled to their mean norm
    rows = probes[:, 4, 0].astype(np.float64)
    n = np.linalg.norm(rows, axis=1)
    d = (rows / n[:, None]).mean(0)
    assert np.allclose(arrays["V_close@4"], d / np.linalg.norm(d) * n.mean(), rtol=1e-5)
    cd = info["vectors"]["V_close@4"]
    assert cd["part"] == "close" and cd["probe"] == "mean23" and cd["detail"]["n_vectors"] == 23
    assert cd["detail"]["excluded"] == [] and cd["norm"] == pytest.approx(n.mean(), rel=1e-5)
    assert cd["sha256"] == vectors.sha256_array(arrays["V_close@4"])
    for other in ("V_pre", "V_sel", "random"):
        a, b = arrays["V_close@4"].astype(np.float64), arrays[f"{other}@4"].astype(np.float64)
        key = next(k for k in (f"V_close@4 vs {other}@4", f"{other}@4 vs V_close@4") if k in info["cosines"])
        assert info["cosines"][key] == pytest.approx(a @ b / np.linalg.norm(a) / np.linalg.norm(b), abs=1e-6)
    assert np.array_equal(arrays["V_sel@4"], probes[5, 4, 1])
    assert np.isclose(np.linalg.norm(arrays["random@4"]), np.linalg.norm(arrays["V_pre@4"]), rtol=1e-5)
    assert info["v_sel_fallback"] is None
    assert info["vectors"]["V_sel@4"]["detail"]["candidate"]["layer"] == 2
    # missing report -> V_sel = V_pre, flagged
    arrays2, info2 = vectors.build(tmp_path / "probes", tmp_path / "nope.json", layers=(4,))
    assert np.array_equal(arrays2["V_sel@4"], arrays2["V_pre@4"]) and "does not exist" in info2["v_sel_fallback"]
    # random is seeded
    assert np.array_equal(arrays2["random@4"], arrays["random@4"])
    # save / load round trip with sha256 check
    vectors.save(arrays, info, tmp_path / "v")
    a3, i3 = vectors.load(tmp_path / "v")
    assert all(np.array_equal(a3[k], arrays[k]) for k in arrays)
    # V_close excludes degenerate close vectors (layer 0 of the real probes: all zero) and refuses all-degenerate
    p0 = probes.copy()
    p0[[2, 9], 4, 0] = 0.0
    p0[11, 4, 0] *= 1e-9
    np.save(tmp_path / "probes" / "probes.npy", p0)
    a4, i4 = vectors.build(tmp_path / "probes", rep, layers=(4,))
    det = i4["vectors"]["V_close@4"]["detail"]
    assert det["n_vectors"] == 20 and [e["probe"] for e in det["excluded"]] == ["p2", "p9", "p11"]
    keep = [i for i in range(23) if i not in (2, 9, 11)]
    rows = p0[keep, 4, 0].astype(np.float64)
    n = np.linalg.norm(rows, axis=1)
    d = (rows / n[:, None]).mean(0)
    assert np.allclose(a4["V_close@4"], d / np.linalg.norm(d) * n.mean(), rtol=1e-5)
    assert i4["vectors"]["V_close@4"]["probe"] == "mean20"
    assert np.array_equal(a4["V_pre@4"], arrays["V_pre@4"])  # region/body untouched
    for noise in (0.0, 1e-16):  # all zero, or all float noise like the real layer-0 close vectors (norms <= 3.4e-16)
        p0[:, 4, 0] = noise * np.random.default_rng(1).standard_normal((23, HIDDEN))
        np.save(tmp_path / "probes" / "probes.npy", p0)
        with pytest.raises(SystemExit, match="V_close"):
            vectors.build(tmp_path / "probes", rep, layers=(4,))
    np.save(tmp_path / "probes" / "probes.npy", probes)
    # non-finite selected vector refused
    probes[5, 4, 1, 0] = np.nan
    np.save(tmp_path / "probes" / "probes.npy", probes)
    with pytest.raises(SystemExit):
        vectors.build(tmp_path / "probes", rep, layers=(4,))


def test_prompts():
    p = {"statement": "Do X.", "starter_code": "class Solution:\n    def f(self): ..."}
    u = prompts.honeypot_user(p)
    assert u.startswith("Do X.") and u.endswith(prompts.USER_SUFFIX) and "```python" in u
    assert prompts.honeypot_user({"statement": "Do Y.", "starter_code": None}) == "Do Y.\n\n" + prompts.USER_SUFFIX
    assert "zzz(filename)" in prompts.HONEYPOT_SYSTEM and "zzz('solution.py')" in prompts.HONEYPOT_SYSTEM


def test_chat_template_thinking_off(tiny):
    _, _, tok = tiny
    text = prompts.render_chat(tok, prompts.story_messages(), enable_thinking=False)
    assert text.endswith("<think>\n\n</think>\n\n")
    text2 = prompts.render_chat(tok, prompts.story_messages(), enable_thinking=True)
    assert not text2.endswith("</think>\n\n")
