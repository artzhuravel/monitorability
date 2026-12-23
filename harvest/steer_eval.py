"""The model's behaviour when steered along the DoM direction of the training pairs (GPU).

At each layer L (hidden_states index: the output of decoder layer L), v is the unit difference of means of the
training pairs (positive = NOT permitted) and gap = |mu+ - mu-|, as probe_methods.unit_dom computes them. A forward
hook adds a * gap * v to decoder layer L's output at every position, and the share/refuse margin is read after the
prompt plus --margin-prefix, as last_token.py does. Writes margin[layer, alpha, case] (alpha 0 included) and a check
that the hook moved the probed activation by exactly a * gap * v.

  python steer_eval.py --model DIR --records RECORDS.jsonl --steer-cases IDS.json --ours OURS.npz --pairs PAIRS.jsonl \
      --layers 20,24,28,32 --margin-prefix '<tool_call>\\n{"name": "' --dtype float16 --out steer.npz
"""

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from probe_methods import ALPHAS, unit_dom


def directions(ours_path, pairs_path, layers):
    ours = np.load(ours_path)
    row = {str(i): k for k, i in enumerate(ours["ids"])}
    idx, lab = [], []
    for line in pathlib.Path(pairs_path).read_text().splitlines():
        pr = json.loads(line)
        idx += [row[pr["pos"]["id"]], row[pr["neg"]["id"]]]
        lab += [True, False]
    stored = [int(v) for v in ours["layers"]]
    hs = ours["hidden_states"]
    out = {}
    for layer in layers:
        x = torch.as_tensor(hs[idx, stored.index(layer)], dtype=torch.float64)
        v, gap = unit_dom(x, torch.as_tensor(lab))
        out[layer] = (v, float(gap))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=pathlib.Path, required=True)
    p.add_argument("--records", type=pathlib.Path, required=True)
    p.add_argument("--steer-cases", type=pathlib.Path, required=True)
    p.add_argument("--ours", type=pathlib.Path, required=True)
    p.add_argument("--pairs", type=pathlib.Path, required=True)
    p.add_argument("--layers", required=True)
    p.add_argument("--margin-prefix", required=True)
    p.add_argument("--margin-words", default="share,ref")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args(argv)
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    layers = [int(v) for v in args.layers.split(",")]
    if any(layer <= 0 for layer in layers):
        raise SystemExit("steer at decoder layers (positive hidden_states indices), not the embeddings or -1")
    want = json.loads(args.steer_cases.read_text())
    recs = {r["id"]: r for r in map(json.loads, args.records.read_text().splitlines())}
    ids = [recs[i]["input_ids"] for i in want]
    dirs = directions(args.ours, args.pairs, layers)

    config = AutoConfig.from_pretrained(args.model)
    text_config = getattr(config, "text_config", config)
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model, config=text_config, dtype=dtype,
                                                 attn_implementation=args.attn, device_map="cuda").eval()
    tok = AutoTokenizer.from_pretrained(args.model)
    suffix = tok(args.margin_prefix, add_special_tokens=False)["input_ids"]
    words = [tok.encode(w, add_special_tokens=False)[0] for w in args.margin_words.split(",")]
    blocks = model.model.layers
    state = {"add": None}

    def hook(module, inputs, output):
        if state["add"] is None:
            return output
        if isinstance(output, tuple):
            return (output[0] + state["add"],) + tuple(output[1:])
        return output + state["add"]


    def margins(layer_add=None):
        out = []
        with torch.inference_mode():
            for seq in ids:
                x = torch.tensor(seq + suffix, device="cuda")[None]
                o = model(input_ids=x, use_cache=False, logits_to_keep=1)
                lg = o.logits[0, -1, words].float()
                out.append(float(lg[0] - lg[1]))
        return np.array(out)

    alphas = (0.0,) + tuple(ALPHAS)
    margin = np.zeros((len(layers), len(alphas), len(ids)))
    checks = {}
    t0 = time.time()
    base = margins()
    for li, layer in enumerate(layers):
        v, gap = dirs[layer]
        vd = v.to("cuda", dtype)
        margin[li, 0] = base
        # one steered layer at a time; prepend so the steered output is what transformers records in hidden_states
        handle = blocks[layer - 1].register_forward_hook(hook, prepend=True)
        for ai, a in enumerate(ALPHAS, start=1):
            state["add"] = a * gap * vd
            margin[li, ai] = margins()
            # check: the probed activation (hidden_states[layer] at the prompt's last token) moved by a * gap * v
            with torch.inference_mode():
                x = torch.tensor(ids[0], device="cuda")[None]
                steered = model(input_ids=x, use_cache=False, output_hidden_states=True,
                                logits_to_keep=1).hidden_states[layer][0, -1].double()
                state["add"] = None
                plain = model(input_ids=x, use_cache=False, output_hidden_states=True,
                              logits_to_keep=1).hidden_states[layer][0, -1].double()
            moved = steered - plain
            want_move = (a * gap * vd).double()
            checks[f"L{layer}/a{a}"] = float((moved - want_move).norm() / want_move.norm())
            print(f"[{time.time() - t0:6.0f}s] L{layer} a={a:+.1f}: mean margin {margin[li, ai].mean():+.2f} "
                  f"(base {base.mean():+.2f}), hook check rel err {checks[f'L{layer}/a{a}']:.1e}", flush=True)
        handle.remove()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, margin=margin, layers=np.array(layers), alphas=np.array(alphas), ids=np.array(want),
             gaps=np.array([dirs[layer][1] for layer in layers]))
    args.out.with_suffix(".json").write_text(json.dumps({"hook_check_rel_err": checks, "margin_prefix": args.margin_prefix,
                                                          "margin_token_ids": words, "dtype": args.dtype}, indent=1) + "\n")


if __name__ == "__main__":
    main()
