"""last_token.py on a tiny random Qwen3: layer i is decoder layer i's output at the last token, -1 is after the norm.

    uv run python tests/test_last_token.py
"""

import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from last_token import check_final_norm, last_token_states


def test_layers_match_the_decoder_outputs():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    model = Qwen3ForCausalLM(config).eval()
    outs = {}
    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(lambda m, a, o, i=i: outs.__setitem__(i + 1, (o[0] if isinstance(o, tuple) else o)[0, -1]))
    ids = [[1, 5, 9, 12], [3, 4, 7, 2, 8, 30]]
    got, _ = last_token_states(model, ids, [1, 2, -1], "cpu")
    assert got.shape == (2, 3, 32)
    with torch.inference_mode():
        model(input_ids=torch.tensor(ids[1])[None])
        np.testing.assert_allclose(got[1, 0], outs[1].numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(got[1, 1], outs[2].numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(got[1, 2], model.model.norm(outs[3]).numpy(), rtol=1e-5, atol=1e-6)
        assert check_final_norm(model, ids[0], "cpu") < 1e-5
        # A suffix leaves the states at the sequence's end alone and gives the logits after it.
        with_suffix, logits = last_token_states(model, ids, [1, 2, -1], "cpu", suffix=[3, 4], words=[5, 6])
        np.testing.assert_allclose(with_suffix, got, rtol=1e-4, atol=1e-5)
        full = model(input_ids=torch.tensor(ids[0] + [3, 4])[None]).logits[0, -1, [5, 6]].numpy()
        np.testing.assert_allclose(logits[0], full, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    test_layers_match_the_decoder_outputs()
    print("ok")
