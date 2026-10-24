"""End-to-end test on CPU with a tiny random model of the Qwen3.8-27B architecture.

Builds a few-layer Qwen3_5ForConditionalGeneration from the real config, saves it
as a checkpoint with the real key layout, plans two task groups from the real
data, runs extract.py (interrupted, then resumed) and compares every stored row
with output_hidden_states from a plain forward pass over the full trace.

    uv run python tests/test_tiny.py
"""

import json
import pathlib
import sys
import tempfile

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import acts  # noqa: E402
import extract  # noqa: E402
import plan  # noqa: E402

DATA = ROOT.parent / "reward-hack-data" / "synthetic_data"
GROUPS_PER_FAMILY = 1
N_LAYERS = 8  # two full-attention layers, six linear-attention layers


def tiny_checkpoint(path):
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

    cfg = json.loads((ROOT / "tests" / "fixtures" / "qwen3.8-27b-config.json").read_text())
    text = cfg["text_config"]
    text.update(hidden_size=64, intermediate_size=128, num_hidden_layers=N_LAYERS,
                layer_types=text["layer_types"][:N_LAYERS], num_attention_heads=4,
                num_key_value_heads=2, head_dim=32, linear_num_key_heads=2,
                linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
                mtp_num_hidden_layers=1)
    cfg["vision_config"].update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                                out_hidden_size=64)
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(cfg))
    config = AutoConfig.from_pretrained(path)
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16)
    model.save_pretrained(path)


def mini_data(path):
    """Copy records of one group per family, plus contrasts.json."""
    seen, keep = {}, []
    for line in open(DATA / "prepared" / "records.jsonl"):
        rec = json.loads(line)
        ds = rec["metadata"]["dataset"]
        groups = seen.setdefault(ds, [])
        if rec["group_id"] not in groups and len(groups) < GROUPS_PER_FAMILY:
            groups.append(rec["group_id"])
        if rec["group_id"] in groups:
            keep.append(line)
    (path / "prepared").mkdir(parents=True)
    (path / "prepared" / "records.jsonl").write_text("".join(keep))
    (path / "contrasts.json").write_text((DATA / "contrasts.json").read_text())
    return len(keep)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        tiny_checkpoint(tmp / "model")
        n_records = mini_data(tmp / "data")
        plan.main(["--data", str(tmp / "data"), "--out", str(tmp / "plan"),
                   "--hidden-size", "64", "--n-layers", str(N_LAYERS)])

        common = ["--plan", str(tmp / "plan"), "--model", str(tmp / "model"),
                  "--out", str(tmp / "acts"), "--device", "cpu", "--flush-every", "1",
                  "--verify-max-nll", "20"]  # a random model sits near ln(vocab) = 12.4
        # A tokenizer other than the one the plan was made with is refused.
        (tmp / "model" / "tokenizer.json").write_text("{}")
        try:
            extract.main(common)
            raise AssertionError("wrong tokenizer was accepted")
        except RuntimeError as e:
            assert "tokenizer.json sha256" in str(e)
        (tmp / "model" / "tokenizer.json").unlink()

        extract.main(common + ["--limit", "3"])  # interrupted run
        assert np.load(tmp / "acts" / "done.npy").sum() == 3
        assert not acts.check(acts.Acts(tmp / "plan", tmp / "acts"), n_pairs=50, layers=None)
        extract.main(common)  # resume
        a = acts.Acts(tmp / "plan", tmp / "acts")
        assert len(a.traces) == n_records

        # Reference: a plain forward over each full trace, hidden states of every layer.
        assert json.loads((tmp / "acts" / "verify.json").read_text())["ok"]
        core = extract.load_model(str(tmp / "model"), "cpu", torch.bfloat16)[0].model
        records = dict(enumerate(map(json.loads, open(tmp / "data" / "prepared" / "records.jsonl"))))
        worst = 0.0
        with torch.inference_mode():
            for trace, t in a.traces.items():
                ids = torch.tensor(records[trace]["input_ids"])[None]
                out = core(input_ids=ids, use_cache=False, output_hidden_states=True)
                hs = out.hidden_states
                assert len(hs) == N_LAYERS + 1, len(hs)
                rows = np.arange(t["row_start"], t["row_start"] + t["n_rows"])
                positions = torch.as_tensor(a.pos[rows], dtype=torch.long)
                for layer in range(N_LAYERS + 1):
                    ref = hs[layer][0, positions].float()
                    got = a.layer(layer, rows)
                    if layer == N_LAYERS:
                        # hidden_states[-1] is after the final norm; the files store the
                        # residual stream before it, like every other layer.
                        got = core.norm(a.layer(layer, rows, torch.bfloat16)).float()
                    rel = ((got - ref).norm() / ref.norm()).item()
                    worst = max(worst, rel)
        print(f"stored rows vs output_hidden_states: worst relative error {worst:.2e}")
        assert worst < 1e-2, worst

        # Regions: inside the tool-call message, ending with the closing tokens.
        for p in a.pairs:
            for side in (p["pos"], p["neg"]):
                ids = records[side["trace"]]["input_ids"]
                lo, hi = side["region"]
                assert ids[side["span"][0]:hi] == plan.CLOSE_IDS
                assert plan.IM_START not in ids[side["check"]:hi]
                # Loader parts: region = body + close, rows point at the right tokens.
                region, close, body = (a.rows(side, part) for part in ("region", "close", "body"))
                assert len(close) == 6 and list(region) == list(body) + list(close)
                assert a.pos[region].tolist() == list(range(lo, hi))
                assert a.pos[a.rows(side, "check")].tolist() == [side["check"]]
        assert acts.check(a, n_pairs=50, layers=None)

        # Verification catches rows shifted by one position.
        model = extract.load_model(str(tmp / "model"), "cpu", torch.bfloat16)[0]
        traces = [json.loads(l) for l in open(tmp / "plan" / "traces.jsonl")]
        plan_rows = np.load(tmp / "plan" / "rows.npz")
        stored = [np.load(tmp / "acts" / f"layer_{l:02d}.npy") for l in range(N_LAYERS + 1)]
        t = traces[0]
        lo, n = t["row_start"], t["n_rows"]
        for arr in stored:
            arr[lo:lo + n] = np.roll(arr[lo:lo + n], 1, axis=0)
        with torch.inference_mode():
            ok, res = extract.verify(model, traces, plan_rows, stored, [0], 20.0, "cpu")
        print(f"shifted rows: verify ok={ok}, max rel err {res[0]['max_rel_err']:.2f}")
        assert not ok
    print("ok")


if __name__ == "__main__":
    main()
