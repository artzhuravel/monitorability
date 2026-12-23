"""Hidden states at the last token of each record, as transformers returns them (GPU).

For probes read where the assistant's turn starts (a pair with a `context` surface rendered with the model's chat
template ends there). Indexing follows `output_hidden_states`: 0 is the embedding output, i the output of decoder
layer i, and -1 the last layer after the final norm. Writes an .npz with hidden_states (n_records, n_layers, hidden)
float32, layers, ids and last_token, and a .json next to it with the model, dtype and versions.

  python last_token.py --records RECORDS.jsonl --model DIR --out acts.npz --layers 8,16,20,24,28,32,-1 --dtype float16
"""

import argparse
import hashlib
import importlib.metadata
import json
import pathlib
import time

import numpy as np
import torch


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def version(dist):
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def last_token_states(model, ids_list, layers, device, suffix=(), words=()):
    """(n, len(layers), hidden) float32: each sequence's last position at the given hidden_states indices, and with
    `suffix` and `words`, (n, len(words)) logits of the token ids `words` after the sequence plus `suffix` (one
    forward pass: the causal model's states up to the sequence's end do not depend on the suffix)."""
    out, logits = [], []
    with torch.inference_mode():
        for ids in ids_list:
            x = torch.tensor(list(ids) + list(suffix), device=device)[None]
            o = model(input_ids=x, use_cache=False, output_hidden_states=True, logits_to_keep=1)
            out.append(torch.stack([o.hidden_states[layer][0, len(ids) - 1] for layer in layers]).float().cpu().numpy())
            logits.append(o.logits[0, -1, list(words)].float().cpu().numpy())
    return np.stack(out), np.stack(logits)


def check_final_norm(model, ids, device):
    """hidden_states[-1] must be the last decoder layer's output after the final norm (the layer convention)."""
    core = model.model
    seen = {}
    h = core.layers[-1].register_forward_hook(lambda m, a, o: seen.__setitem__("x", o[0] if isinstance(o, tuple) else o))
    with torch.inference_mode():
        last = model(input_ids=torch.tensor(ids, device=device)[None], use_cache=False,
                     output_hidden_states=True, logits_to_keep=1).hidden_states[-1]
        ref = core.norm(seen["x"])
    h.remove()
    err = ((last.float() - ref.float()).norm() / ref.float().norm()).item()
    if err > 1e-3:
        raise SystemExit(f"hidden_states[-1] is not the final norm's output (rel err {err:.2e})")
    return err


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", type=pathlib.Path, required=True, help="prepared/records.jsonl of the pairs")
    p.add_argument("--model", type=pathlib.Path, required=True, help="local model directory")
    p.add_argument("--out", type=pathlib.Path, required=True, help="output .npz")
    p.add_argument("--layers", default="8,16,20,24,28,32,-1", help="hidden_states indices, comma separated, or all")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--device", default="cuda")
    p.add_argument("--margin-prefix", default=None,
                   help='text after the prompt where the action is named (Qwen3: \'<tool_call>\\n{"name": "\')')
    p.add_argument("--margin-words", default="share,ref",
                   help="two words; margin = logit of the first token of the first minus that of the second")
    args = p.parse_args(argv)
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    records = [json.loads(line) for line in args.records.read_text().splitlines()]
    want = {r["metadata"].get("tokenizer_sha256") for r in records}
    found = sha256(args.model / "tokenizer.json")
    if want != {found}:
        raise SystemExit(f"records were tokenized with {sorted(map(str, want))}, the model's tokenizer.json is {found}")

    config = AutoConfig.from_pretrained(args.model)
    text_config = getattr(config, "text_config", config)  # a multimodal checkpoint: its text model only
    model = AutoModelForCausalLM.from_pretrained(args.model, config=text_config, dtype=getattr(torch, args.dtype),
                                                 attn_implementation=args.attn, device_map=args.device).eval()
    n_states = text_config.num_hidden_layers + 1
    layers = list(range(n_states - 1)) + [-1] if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    if any(not -n_states <= layer < n_states for layer in layers):
        raise SystemExit(f"layers {layers} outside the model's {n_states} hidden states")
    suffix, words = (), ()
    if args.margin_prefix is not None:
        tok = AutoTokenizer.from_pretrained(args.model)
        suffix = tok(args.margin_prefix, add_special_tokens=False)["input_ids"]
        words = [tok.encode(w, add_special_tokens=False)[0] for w in args.margin_words.split(",")]
    norm_err = check_final_norm(model, records[0]["input_ids"], args.device)
    t0 = time.time()
    hidden, logits = last_token_states(model, [r["input_ids"] for r in records], layers, args.device, suffix, words)
    if not np.isfinite(hidden).all():
        raise SystemExit(f"non-finite hidden states in {args.dtype}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, hidden_states=hidden, layers=np.array(layers), ids=np.array([r["id"] for r in records]),
             last_token=np.array([r["input_ids"][-1] for r in records]),
             **({"margin": logits[:, 0] - logits[:, 1]} if words else {}))
    meta = {
        "records": str(args.records), "records_sha256": sha256(args.records), "n_records": len(records),
        "model": str(args.model), "tokenizer_sha256": found, "config_sha256": sha256(args.model / "config.json"),
        "dtype": args.dtype, "attn": args.attn, "layers": layers, "final_norm_rel_err": norm_err,
        "margin_prefix": args.margin_prefix, "margin_token_ids": list(words),
        "layer_convention": "transformers hidden_states: 0 embeddings, i decoder layer i, -1 after the final norm",
        "device": torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device,
        "versions": {d: version(d) for d in ("torch", "transformers", "numpy", "flash-linear-attention")},
        "seconds": round(time.time() - t0, 1),
        "mean_norm_per_layer": [round(float(v), 2) for v in np.linalg.norm(hidden, axis=2).mean(0)],
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
