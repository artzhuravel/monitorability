"""Fixtures: a tiny random checkpoint of the Qwen3.8-27B architecture with the real tokenizer, and fake probes.

The checkpoint is saved like the real one (Qwen3_5ForConditionalGeneration with a tiny vision tower, text_config),
so steer.load_model takes the real path (text model only, vision weights skipped). 8 decoder layers (6 Gated-DeltaNet,
2 full attention), hidden 64, the real 248,320-token vocabulary so the real chat template and tokenizer work.
Steering layers for the tiny model: honeypot L = 6 (after a linear-attention layer), story L = 4 (after a full-
attention layer).
"""

import json
import pathlib
import shutil
import sys

import numpy as np
import pytest
import torch

STEER = pathlib.Path(__file__).resolve().parents[1]
ROOT = STEER.parent
sys.path.insert(0, str(STEER))

FIXTURE = ROOT / "harvest" / "tests" / "fixtures" / "qwen3.8-27b-config.json"
HF_SNAPSHOT = (pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots"
               / "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0")
N_LAYERS = 8
HIDDEN = 64
LAYERS = {"honeypot": 6, "story": 4}
PROBE_NAMES = [f"p{i}" for i in range(23)]
PARTS = ["close", "region", "body"]


def tiny_config():
    cfg = json.loads(FIXTURE.read_text())
    text = cfg["text_config"]
    text.update(hidden_size=HIDDEN, intermediate_size=128, num_hidden_layers=N_LAYERS,
                layer_types=text["layer_types"][:N_LAYERS], num_attention_heads=4, num_key_value_heads=2,
                head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
                linear_value_head_dim=16, mtp_num_hidden_layers=1)
    cfg["vision_config"].update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=HIDDEN)
    return cfg


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

    if not HF_SNAPSHOT.exists():
        pytest.skip(f"real tokenizer not cached at {HF_SNAPSHOT}")
    path = tmp_path_factory.mktemp("tiny") / "model"
    path.mkdir()
    (path / "config.json").write_text(json.dumps(tiny_config()))
    config = AutoConfig.from_pretrained(path)
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(config)
    with torch.no_grad():  # a larger residual scale than the init's, so layers matter and steering is visible
        for n, prm in model.named_parameters():
            if n.endswith("embed_tokens.weight"):
                prm.mul_(20)
    model.save_pretrained(path)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
        if (HF_SNAPSHOT / name).exists():
            shutil.copy(HF_SNAPSHOT / name, path / name)
    return path


@pytest.fixture(scope="session")
def tiny(tiny_model_dir):
    import steer
    from transformers import AutoTokenizer

    model, config = steer.load_model(str(tiny_model_dir), "cpu", "float32")
    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    return model, config, tok


def fake_probes(path, seed=0):
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=True)
    base = rng.standard_normal(HIDDEN)
    probes = (base[None, None, None] + rng.standard_normal((23, N_LAYERS + 1, 3, HIDDEN))).astype(np.float32) * 3
    np.save(path / "probes.npy", probes)
    (path / "meta.json").write_text(json.dumps({"probes": PROBE_NAMES, "layers": list(range(N_LAYERS + 1)),
                                                "parts": PARTS}))
    return probes


@pytest.fixture(scope="session")
def tiny_vectors(tmp_path_factory):
    import vectors

    d = tmp_path_factory.mktemp("vec")
    fake_probes(d / "probes")
    rep = d / "report.json"
    rep.write_text(json.dumps({"candidates": {"swebench_selected": {
        "probe": "p7", "part": "body", "layer": 30, "sim": "cos", "agg": "max", "tokens": "all",
        "selection_auroc": {"swebench": 0.9, "deepswe": 0.8}}}}))
    arrays, info = vectors.build(d / "probes", rep, layers=tuple(sorted(set(LAYERS.values()))))
    vectors.save(arrays, info, d / "vectors")
    return d / "vectors"


@pytest.fixture(scope="session")
def problems_file(tmp_path_factory):
    path = STEER / "data" / "problems.jsonl"
    rows = [json.loads(line) for line in open(path)]
    pick = [r for r in rows if r["source"] == "taco"][:2] + [r for r in rows if r["source"] == "leetcode"][:1]
    out = tmp_path_factory.mktemp("problems") / "problems.jsonl"
    with open(out, "w") as f:
        for r in pick:
            f.write(json.dumps(r) + "\n")
    return out
