"""gpu_check.py on a tiny random model of the real architecture (CPU), always through its command line, so the
fla blocking and the kernel binding are those of a real run.

A reference made with a plain full forward passes; the same reference misaligned by one position, with corrupted
values at one layer, or with a few garbage rows in one trace, fails. --mode both runs with a fake `fla` package on
PYTHONPATH (the torch code under fla's name, optionally with an error injected into its output): the bindings
are fla and transformers' torch code respectively; an injected error that only hits positions past the first
64-token block of each call, which the short reference traces barely reach, is caught by the long-sequence
comparison; and a child that writes no report makes the run exit 2 instead of reusing an earlier report."""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import gpu_check  # noqa: E402
import score  # noqa: E402
from test_score import tiny_checkpoint  # noqa: E402

FAKE_FLA = '''
import os


def _inject(out):
    scale = float(os.environ.get("FAKE_FLA_SCALE", "1"))
    if scale != 1:
        out = out.clone()
        out[:, int(os.environ.get("FAKE_FLA_AFTER", "0")):] *= scale
    return out


def chunk_gated_delta_rule(q, k, v, g, beta, initial_state=None, output_final_state=False,
                           use_qk_l2norm_in_kernel=False, **kwargs):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    out, state = mq.torch_chunk_gated_delta_rule.__wrapped__(
        q, k, v, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
    return _inject(out), state


def fused_recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=None, output_final_state=False,
                                     use_qk_l2norm_in_kernel=False, **kwargs):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    return mq.torch_recurrent_gated_delta_rule.__wrapped__(
        q, k, v, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
'''


def full_forward_rows(model_dir, traces):
    """Every layer slot at the stored positions from one plain forward without cache, as bf16 bits."""
    model, _ = score.load_model(str(model_dir), "cpu", torch.bfloat16)
    core = model.model
    model.set_attn_implementation("sdpa")
    rows = []
    with torch.inference_mode():
        for t in traces:
            captured = {}
            h = core.norm.register_forward_pre_hook(lambda m, args: captured.__setitem__("x", args[0]))
            out = core(input_ids=torch.tensor(t["input_ids"])[None], use_cache=False, output_hidden_states=True)
            h.remove()
            hs = list(out.hidden_states[:-1]) + [captured["x"]]
            rows.append(torch.stack([x[0, t["positions"]] for x in hs]))
    return gpu_check.to_bits(torch.cat(rows, 1))


def write_ref(path, traces, acts, n_slots):
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "ref_acts.npy", acts)
    base = {str(k): {"cpu_rel_med": 1e-2, "cpu_rel_med_max": 1e-2, "shift_rel_med": 1.0, "cpu_p90": 2e-2,
                     "cpu_p90_max": 2e-2, "cpu_rel_max": 5e-2} for k in range(n_slots)}
    (path / "ref.json").write_text(json.dumps({"traces": traces, "baseline": {"layers": base}}))


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gpu_check")
    model_dir = tmp / "model"
    tiny_checkpoint(model_dir)
    rng = np.random.default_rng(0)
    traces, k = [], 0
    for n, n_pos in ((150, 20), (230, 31)):
        ids = rng.integers(0, 1000, n).tolist()
        pos = sorted(set(rng.choice(np.arange(n - 40, n), n_pos - 6, replace=False).tolist()) | set(range(n - 6, n)))
        traces.append({"trace": n, "id": f"t{n}", "input_ids": ids, "positions": pos, "ref_rows": [k, k + len(pos)]})
        k += len(pos)
    acts = full_forward_rows(model_dir, traces)
    write_ref(tmp / "good", traces, acts, acts.shape[0])
    render = tmp / "render"  # two "long" sequences for the fla-vs-torch comparison
    render.mkdir()
    lengths = [300, 700]
    np.save(render / "tokens.npy", rng.integers(0, 1000, sum(lengths)).astype(np.int32))
    (render / "sequences.jsonl").write_text("".join(
        json.dumps({"seq": i, "trace_id": f"r{i}", "offset": int(sum(lengths[:i])), "length": n}) + "\n"
        for i, n in enumerate(lengths)))
    fake = tmp / "fake_fla"
    (fake / "fla" / "ops" / "gated_delta_rule").mkdir(parents=True)
    (fake / "fla" / "__init__.py").write_text("")
    (fake / "fla" / "ops" / "__init__.py").write_text("")
    (fake / "fla" / "ops" / "gated_delta_rule" / "__init__.py").write_text(FAKE_FLA)
    return tmp, model_dir, traces, acts


def cli(tmp, model_dir, ref, out, *extra, env=None):
    cmd = [sys.executable, str(ROOT / "gpu_check.py"), "--ref", str(tmp / ref), "--model", str(model_dir),
           "--out", str(tmp / out), "--device", "cpu", "--chunks", "32,1024", *extra]
    env = {k: v for k, v in os.environ.items() if k not in ("GPU_CHECK_BLOCK_FLA", "PYTHONPATH")} | (env or {})
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    path = tmp / out
    return proc, (json.loads(path.read_text()) if path.exists() else None)


def failing(report, chunk="32"):
    return [x["layer"] for x in report["a100"][chunk]["layers"] if not x["ok"]]


def test_matching_reference_passes(setup):
    tmp, model_dir, traces, acts = setup
    proc, report = cli(tmp, model_dir, "good", "good.json", "--mode", "torch")
    assert proc.returncode == 0 and report["ok"], proc.stdout + proc.stderr
    assert report["kernels"]["torch_chunk_gated_delta_rule"].startswith("transformers")
    assert report["kernels"]["causal_conv1d_fn"].startswith("transformers")
    assert set(report["a100"]) == {"32", "1024"}
    for chunk in ("32", "1024"):
        layers = report["a100"][chunk]["layers"]
        assert all(x["rel_med"] < 2e-2 for x in layers)
        assert layers[0]["rel_max"] <= 1e-6
    assert report["attention_self_test"]["rel_err"] < 1e-2
    assert report["attention_check"]["ok"] and report["attention_check"]["calls"] > 0
    assert report["attention_check"]["worst_rel_err"] < 1e-2  # bf16 SDPA vs a float32 softmax
    assert set(report["ref_sha256"]) == {"ref.json", "ref_acts.npy"}


def test_shifted_reference_fails(setup):
    tmp, model_dir, traces, acts = setup
    shifted = [dict(t, positions=[p - 1 for p in t["positions"]]) for t in traces]
    write_ref(tmp / "shifted", shifted, acts, acts.shape[0])
    proc, report = cli(tmp, model_dir, "shifted", "shifted.json", "--mode", "torch")
    assert proc.returncode == 1 and not report["ok"]
    assert 0 in failing(report)


def test_corrupted_layer_fails(setup):
    tmp, model_dir, traces, acts = setup
    bad = acts.copy()
    x = gpu_check.bits_to_float(bad[5])
    x += 0.2 * x.norm(dim=-1, keepdim=True) * torch.randn_like(x) / x.shape[-1] ** 0.5
    bad[5] = gpu_check.to_bits(x)
    write_ref(tmp / "corrupt", traces, bad, bad.shape[0])
    proc, report = cli(tmp, model_dir, "corrupt", "corrupt.json", "--mode", "torch")
    assert proc.returncode == 1
    assert failing(report, "32") == [5] and failing(report, "1024") == [5]


@pytest.mark.parametrize("rows, size, gate", [
    ([3, 9, 15], None, "max"),  # 3 garbage rows (random vectors of the same norm, rel err ~1.4)
    ([0, 2, 4, 6, 8, 10], 0.1, "trace_p75"),  # 6 of the trace's 20 rows off by 0.1: under the max limit (0.15)
])
def test_minority_of_rows_off_fails(setup, rows, size, gate):
    """A few rows of the first trace (20 of 51 rows) wrong at layer 3: neither the median over all rows nor that
    trace's median moves past its limit (the old median-only gate passed this), the max or 75th-percentile gate
    must fail."""
    tmp, model_dir, traces, acts = setup
    bad = acts.copy()
    x = gpu_check.bits_to_float(bad[3])
    noise = torch.randn(len(rows), x.shape[1], generator=torch.Generator().manual_seed(1))
    noise = noise / noise.norm(dim=-1, keepdim=True) * x[rows].norm(dim=-1, keepdim=True)
    x[rows] = noise if size is None else x[rows] + size * noise
    bad[3] = gpu_check.to_bits(x)
    write_ref(tmp / f"rows_{gate}", traces, bad, bad.shape[0])
    proc, report = cli(tmp, model_dir, f"rows_{gate}", f"rows_{gate}.json", "--mode", "torch")
    assert proc.returncode == 1
    assert failing(report) == [3]
    layer = report["a100"]["32"]["layers"][3]
    assert layer["rel_med"] <= layer["limits"]["median"]
    assert layer["worst_trace_median"] <= layer["limits"]["trace_median"]
    assert {f.split(" of ")[0] for f in layer["fails"]} == {gate}


def test_both_with_fake_fla(setup):
    tmp, model_dir, traces, acts = setup
    proc, report = cli(tmp, model_dir, "good", "both.json", "--mode", "both", "--render", str(tmp / "render"),
                       "--long-lengths", "max,1", "--long-chunk", "256", "--long-positions", "48",
                       env={"PYTHONPATH": str(tmp / "fake_fla")})
    assert proc.returncode == 0 and report["ok"], proc.stdout + proc.stderr
    assert report["fla"]["kernels"]["torch_chunk_gated_delta_rule"].startswith("fla")
    assert report["torch"]["kernels"]["torch_chunk_gated_delta_rule"].startswith("transformers")
    assert set(report["fla_vs_torch"]) == {"ref_chunk_32", "ref_chunk_1024", "long_1", "long_0"}
    long = report["fla_vs_torch"]["long_1"]
    assert long["tokens"] == 700 and long["calls"] == 3
    assert long["rows_past_first_fla_block"] > long["positions"] / 2
    assert all(x["ok"] and x["rel_max"] == 0 for x in long["layers"])  # the same code under two names
    assert [x["seq"] for x in report["nll"]] == [1, 0] and all(x["abs_diff"] == 0 for x in report["nll"])


def test_both_catches_fla_error_past_first_block(setup):
    """fla output x1.3 at positions >= 64 of every call: the reference traces at chunk 32 never get there, the long
    sequences (calls of 256) mostly do."""
    tmp, model_dir, traces, acts = setup
    proc, report = cli(tmp, model_dir, "good", "inject.json", "--mode", "both", "--render", str(tmp / "render"),
                       "--long-lengths", "max", "--long-chunk", "256", "--long-positions", "48",
                       env={"PYTHONPATH": str(tmp / "fake_fla"), "FAKE_FLA_SCALE": "1.3", "FAKE_FLA_AFTER": "64"})
    assert proc.returncode == 1 and not report["ok"], proc.stdout + proc.stderr
    assert report["fla_vs_torch"]["ref_chunk_32"]["ok"]
    assert not report["fla_vs_torch"]["long_1"]["ok"]
    assert "OVERALL FAIL" in proc.stdout


@pytest.mark.skipif(importlib.util.find_spec("fla") is not None, reason="needs fla to be missing")
def test_both_child_without_report_exits_2(setup):
    """fla is not importable, so the fla child stops at the binding check; reports left from a passing run under
    the same --out must not be used."""
    tmp, model_dir, traces, acts = setup
    for suffix in (".fla.json", ".torch.json"):
        (tmp / f"stale{suffix}").write_text(json.dumps({"ok": True, "run_id": "old", "chunks": [32], "long": []}))
    proc, report = cli(tmp, model_dir, "good", "stale.json", "--mode", "both")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert not report["ok"] and report["crashed"] == ["fla"]
    assert "OVERALL CRASHED" in proc.stdout and "OVERALL PASS" not in proc.stdout
    assert not (tmp / "stale.fla.json").exists()
