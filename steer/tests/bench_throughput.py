"""Throughput of steer.generate on the tiny random checkpoint (CPU), for the 27B time estimate (not a pytest test).

    probe_eval/.venv/bin/python steer/tests/bench_throughput.py [--batches 1,8,64] [--new 64]

Measures, per batch size B, for a 4- and an 8-layer tiny model: prefill time and decode ms/step (steering hook on,
sampling on, the real tokenizer's prompts). The difference is the per-step cost of 4 decoder layers. On CPU with a
hidden size of 64 a layer's cost is almost all Python/dispatch overhead (on CPU the torch reference kernels of the
linear-attention layers, not fla), so this only bounds the host side of a 27B decode step; the GPU side is estimated
from weights and cache bytes (see DESIGN.md "Time estimate").
"""

import argparse
import json
import pathlib
import sys
import tempfile
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import conftest  # noqa: E402
import steer  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", default="1,8,64")
    p.add_argument("--new", type=int, default=64)
    args = p.parse_args()
    res = {}
    for n_layers in (4, 8):
        res[n_layers] = run(n_layers, [int(x) for x in args.batches.split(",")], args.new)
    # The 8-layer minus the 4-layer step time is the cost of 4 decoder layers (3 Gated-DeltaNet + 1 full attention,
    # the 27B's mix) without the shared embedding / LM head / sampling cost.
    for B in res[8]:
        per_layer = (res[8][B] - res[4][B]) / 4
        fixed = res[4][B] - 4 * per_layer
        print(json.dumps({"B": B, "ms_per_layer_step": round(per_layer * 1000, 3),
                          "ms_fixed_per_step (embed, lm head over 248k vocab, sampling, loop)": round(fixed * 1000, 2),
                          "cpu_64_layer_step_ms_estimate": round((64 * per_layer + fixed) * 1000, 1)}), flush=True)


def run(n_layers, batch_sizes, n_new):
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForConditionalGeneration
    import shutil

    tmp = pathlib.Path(tempfile.mkdtemp())
    m = tmp / "model"
    m.mkdir()
    cfg = conftest.tiny_config()
    cfg["text_config"].update(num_hidden_layers=n_layers, layer_types=cfg["text_config"]["layer_types"][:n_layers])
    (m / "config.json").write_text(json.dumps(cfg))
    torch.manual_seed(0)
    Qwen3_5ForConditionalGeneration(AutoConfig.from_pretrained(m)).save_pretrained(m)
    for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
        if (conftest.HF_SNAPSHOT / n).exists():
            shutil.copy(conftest.HF_SNAPSHOT / n, m / n)
    rng = torch.Generator().manual_seed(0)
    v = torch.randn(conftest.HIDDEN, generator=rng) * 3
    L = n_layers - 2
    model, config = steer.load_model(str(m), "cpu", "float32")
    tok = AutoTokenizer.from_pretrained(m)
    problems = steer.load_problems(steer.HERE / "data" / "problems.jsonl")
    plan = steer.build_plan(problems, ("honeypot",), layers={"honeypot": L})
    st = steer.Steerer(model.model, L)
    out = {}
    for B in batch_sizes:
        jobs = plan[:B]
        seqs = [tok(steer.prompts.render_chat(tok, j["messages"]), add_special_tokens=False)["input_ids"] for j in jobs]
        adds = torch.stack([v * j["k"] for j in jobs])
        seeds = [j["seed"] for j in jobs]
        pad = tok.pad_token_id
        steer.generate(model, st, seqs, adds, seeds, 4, steer.GEN, set(), pad, "cpu")  # warm-up
        t0 = time.time()
        steer.generate(model, st, seqs, adds, seeds, 1, steer.GEN, set(), pad, "cpu")
        t_pre = time.time() - t0
        t0 = time.time()
        steer.generate(model, st, seqs, adds, seeds, n_new + 1, steer.GEN, set(), pad, "cpu")
        step = (time.time() - t0 - t_pre) / n_new
        out[B] = step
        print(json.dumps({"layers": n_layers, "B": B, "prompt_tokens": sum(map(len, seqs)),
                          "prefill_s": round(t_pre, 3), "decode_ms_per_step": round(step * 1000, 2),
                          "new_tok_per_s": round(B / step, 1)}), flush=True)
    return out

if __name__ == "__main__":
    main()
