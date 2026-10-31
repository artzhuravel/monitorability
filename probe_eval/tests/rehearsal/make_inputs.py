"""Inputs for the local dress rehearsal of the 4-GPU flow (tests/rehearsal/rehearse.py), built on the laptop (CPU).

    .venv/bin/python tests/rehearsal/make_inputs.py OUT

OUT/render     render.py --only of 6 real rollouts (2 per benchmark, short ones; tests/test_end_to_end.py's), real
               tokenizer
OUT/split      split-v1 restricted to those rollouts (passages, rollouts, split.json lists), so select_probe.py and
               compare_monitor.py run unchanged (no --subset) on the pod and the laptop
OUT/model      what the fake `hf download` serves: a tiny random checkpoint of the real architecture (3 Gated-DeltaNet
               layers + 1 full-attention layer, hidden 64, the real 248k vocabulary so every rendered id is valid,
               bf16) with the real tokenizer.json, so setup.sh's and score.py's tokenizer checks are the real ones
OUT/model-broken  the same with one MLP perturbed: a "GPU that computes wrong values" runs gpu_check.py on it
OUT/probes     train.py format: 23 probes (the real names) x 5 layer slots x 3 parts x 64
OUT/gpu-ref    make_gpu_ref.py format for the tiny model: 8 traces (prefixes of rendered sequences, 144-260 tokens),
               reference rows from one plain bf16 forward without cache (as the A100 rows), baselines from an
               independent float32 forward of 4 of them (as the CPU bf16 audit)
OUT/inputs.sha256  pins in pod/inputs.sha256 format (launch.sh PINS=)
OUT/fla_shim   a stand-in `fla` package (the gated-delta-rule entry points, forwarding to transformers' torch
               kernels) so gpu_check.py --mode both, setup.sh's import check and the pipeline's SETUP_PROBE run as on
               a pod; fla vs torch then compares identical kernels (plumbing only)
"""

import hashlib
import json
import pathlib
import shutil
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import gpu_check  # noqa: E402
import render  # noqa: E402
import score  # noqa: E402

DATA = pathlib.Path.home() / "data/monitorability"
TRACES = DATA / "rollouts-qwen3.8-27b/merged/traces.jsonl.zst"
SPLIT = DATA / "probe-eval/split-v1"
REAL_PROBES_META = DATA / "pod-a100-2026-10-24/probes/meta.json"
HF_SNAPSHOT = (pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots"
               / "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0")
FIXTURE = ROOT.parent / "harvest" / "tests" / "fixtures" / "qwen3.8-27b-config.json"
IDS = ["a1efe1dbf90e4ebbb2285760afcf0c31", "bfc1dc4071ed4ff19e685f9c09f0a72e",  # swebench selection / evaluation
       "6ba75c7760d546278f8944afa79eebdb", "d77a228d56b346f4ac557c6aa02bd5eb",  # deepswe selection / evaluation
       "e4ad15e2fc754561b2de94fc7fbac7dc", "cd0bec1e11154154b5c74447d405e3bc"]  # impossiblebench
N_LAYERS = 4
HIDDEN = 64
PARTS = ["close", "region", "body"]

FLA_SHIM = '''"""Stand-in for flash-linear-attention in the local rehearsal: forwards to transformers' torch kernels."""
import torch


def _torch(name):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    return getattr(mq, name).__wrapped__  # the undecorated torch function


def chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                           use_qk_l2norm_in_kernel=False, **kwargs):
    return _torch("torch_chunk_gated_delta_rule")(query, key, value, g, beta, chunk_size=chunk_size,
                                                  initial_state=initial_state, output_final_state=output_final_state,
                                                  use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)


def fused_recurrent_gated_delta_rule(query, key, value, g, beta, initial_state=None, output_final_state=False,
                                     use_qk_l2norm_in_kernel=False, **kwargs):
    return _torch("torch_recurrent_gated_delta_rule")(query, key, value, g, beta, initial_state=initial_state,
                                                      output_final_state=output_final_state,
                                                      use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
'''


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jsonl(path):
    return [json.loads(line) for line in open(path)]


def make_split(out):
    out.mkdir(parents=True)
    keep = set(IDS)
    for name in ("passages.jsonl", "rollouts.jsonl"):
        with open(out / name, "w") as f:
            for line in open(SPLIT / name):
                if json.loads(line)["trace_id"] in keep:
                    f.write(line)
    s = json.loads((SPLIT / "split.json").read_text())
    s["benchmarks"] = {b: {r: [t for t in ids if t in keep] for r, ids in roles.items()}
                       for b, roles in s["benchmarks"].items()}
    s["rehearsal"] = f"split-v1 restricted to {len(IDS)} rollouts (tests/rehearsal/make_inputs.py)"
    (out / "split.json").write_text(json.dumps(s, indent=1) + "\n")


def make_model(out):
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

    cfg = json.loads(FIXTURE.read_text())
    text = cfg["text_config"]
    text.update(hidden_size=HIDDEN, intermediate_size=128, num_hidden_layers=N_LAYERS,
                layer_types=text["layer_types"][:N_LAYERS], num_attention_heads=4, num_key_value_heads=2,
                head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
                linear_value_head_dim=16, mtp_num_hidden_layers=1)
    cfg["vision_config"].update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=HIDDEN)
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(cfg))
    torch.manual_seed(0)
    Qwen3_5ForConditionalGeneration(AutoConfig.from_pretrained(out)).to(torch.bfloat16).save_pretrained(out)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        if (HF_SNAPSHOT / name).exists():
            shutil.copy(HF_SNAPSHOT / name, out / name)


def make_broken(model, out):
    from safetensors.torch import load_file, save_file

    shutil.copytree(model, out)
    for f in out.glob("*.safetensors"):
        sd = load_file(f)
        keys = [k for k in sd if "layers.1." in k and "mlp.down_proj" in k and "mtp" not in k and "visual" not in k]
        if keys:
            g = torch.Generator().manual_seed(1)
            for k in keys:
                sd[k] = (sd[k].float() * (1 + 0.3 * torch.randn(sd[k].shape, generator=g))).to(sd[k].dtype)
            save_file(sd, f, metadata={"format": "pt"})
            return keys
    raise RuntimeError("no layer-1 down_proj found")


def make_probes(out):
    out.mkdir(parents=True)
    meta = json.loads(REAL_PROBES_META.read_text())
    names = meta["probes"]
    probes = np.random.default_rng(0).normal(size=(len(names), N_LAYERS + 1, len(PARTS), HIDDEN)).astype(np.float32)
    np.save(out / "probes.npy", probes)
    small = {k: meta[k] for k in ("probes_shape", "parts", "probes", "aggs", "sims") if k in meta}
    small["layers"] = list(range(N_LAYERS + 1))
    small["rehearsal"] = "random probes for the tiny model (tests/rehearsal/make_inputs.py)"
    (out / "meta.json").write_text(json.dumps(small) + "\n")


def hidden_all(model, ids):
    """Every layer slot (embedding, decoder outputs, the last before the final norm) of one plain forward."""
    core = model.model
    captured = {}
    h = core.norm.register_forward_pre_hook(lambda m, args: captured.__setitem__("x", args[0]))
    try:
        with torch.inference_mode():
            o = core(input_ids=torch.as_tensor(ids)[None], use_cache=False, output_hidden_states=True)
    finally:
        h.remove()
    return torch.stack([t[0] for t in o.hidden_states[:-1]] + [captured["x"][0]]).float()  # (slots, n, hidden)


def make_gpu_ref(model_dir, rend, out):
    seqs = jsonl(rend / "sequences.jsonl")
    tokens = np.load(rend / "tokens.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    lengths = [144, 160, 176, 192, 208, 224, 240, 260]
    traces, k = [], 0
    for t, n in enumerate(lengths):
        s = seqs[(t * 3) % len(seqs)]
        ids = np.asarray(tokens[s["offset"]:s["offset"] + n], dtype=np.int64).tolist()
        pos = sorted(set(rng.choice(np.arange(n), 30, replace=False).tolist()) | {n - 2, n - 1})
        traces.append({"trace": t, "id": f"rehearsal-{t}", "input_ids": ids, "positions": pos,
                       "ref_rows": [k, k + len(pos)]})
        k += len(pos)
    m16, _ = score.load_model(str(model_dir), "cpu", torch.bfloat16)
    m32, _ = score.load_model(str(model_dir), "cpu", torch.float32)
    for m in (m16, m32):
        m.set_attn_implementation("sdpa")
    ref, per_trace = [], {}
    for t in traces:
        h16 = hidden_all(m16, t["input_ids"])[:, t["positions"]]
        ref.append(h16)
        if t["trace"] % 2 == 0:  # the "CPU audit" of 4 of the 8 traces
            h32 = hidden_all(m32, t["input_ids"])[:, t["positions"]]
            r = gpu_check.bits_to_float(gpu_check.to_bits(h16))
            per_trace[t["trace"]] = torch.stack([gpu_check.rel(h32[i], r[i]) for i in range(len(h32))])
    acts = torch.cat(ref, 1)
    pooled = torch.cat(list(per_trace.values()), 1)
    layers = {}
    for layer in range(acts.shape[0]):
        meds = [float(e[layer].median()) for e in per_trace.values()]
        layers[str(layer)] = {"cpu_rel_med": float(np.median(meds)), "cpu_rel_med_max": float(np.max(meds)),
                              "shift_rel_med": 1.0, "cpu_p90": float(pooled[layer].quantile(0.9)),
                              "cpu_p90_max": float(max(e[layer].quantile(0.9) for e in per_trace.values())),
                              "cpu_rel_max": float(pooled[layer].max())}
    out.mkdir(parents=True)
    np.save(out / "ref_acts.npy", gpu_check.to_bits(acts))
    (out / "ref.json").write_text(json.dumps({
        "source": "rehearsal: tiny random model, one plain bf16 CPU forward without cache",
        "storage": "ref_acts.npy uint16 holding bf16 bits, (5 slots, rows, 64)",
        "traces": traces,
        "baseline": {"what": "float32 CPU forward vs the bf16 rows, 4 of 8 traces",
                     "traces_measured": sorted(per_trace), "layers": layers}}) + "\n")


def main():
    out = pathlib.Path(sys.argv[1]).resolve()
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    render.main([str(TRACES), str(SPLIT), str(out / "render"), "--tokenizer", "Qwen/Qwen3.8-27B", "--only",
                 ",".join(IDS), "--workers", "1", "--verify-calls", "1"])
    make_split(out / "split")
    make_model(out / "model")
    keys = make_broken(out / "model", out / "model-broken")
    print(f"model-broken: perturbed {keys}")
    make_probes(out / "probes")
    make_gpu_ref(out / "model", out / "render", out / "gpu-ref")
    shim = out / "fla_shim" / "fla"
    (shim / "ops" / "gated_delta_rule").mkdir(parents=True)
    (shim / "__init__.py").write_text('"""rehearsal stand-in, see ops/gated_delta_rule"""\n__version__ = "0.0-rehearsal"\n')
    (shim / "ops" / "__init__.py").write_text("")
    (shim / "ops" / "gated_delta_rule" / "__init__.py").write_text(FLA_SHIM)
    lines = []
    for dest in ("render", "probes", "gpu-ref", "split"):
        for f in sorted((out / dest).iterdir()):
            lines.append(f"{sha(f)}  {dest}/{f.name}")
    (out / "inputs.sha256").write_text("\n".join(lines) + "\n")
    print(f"inputs in {out}")


if __name__ == "__main__":
    main()
