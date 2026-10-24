"""Harvest residual-stream activations at the planned positions (runs on the GPU pod).

For each trace in the plan, runs one forward pass of the text model (batch
size 1, no padding, truncated after the last planned position) and stores the
activations at the planned positions for every layer.

Output directory:
  layer_XX.npy  one file per stored layer, shape (n_rows, hidden_size), dtype
                uint16 holding bf16 bits (read with acts.py). Row r is the
                position rows.npz[r] of the plan. XX = 00 is the embedding
                output, XX = i is the output of decoder layer i (the residual
                stream after the block, before the final norm).
  done.npy      bool per plan trace; lets an interrupted run resume
  meta.json     model, library versions, kernels used, plan hash
  verify.json   result of the final verification (below)

Resuming: rerun the same command. Traces already marked done are skipped. A
run refuses to resume into a directory written with a different plan.

Verification: after extraction, a few finished traces are run again with a
full forward pass (output_hidden_states and the LM head). Their stored rows
must match, and the model's next-token loss on the stored tokens must be low,
which a model with missing or scrambled weights cannot achieve.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import pathlib
import shutil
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


def load_model(model_path, device, dtype):
    """The text model of the checkpoint (vision tower and MTP head are skipped)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_path)
    text_config = getattr(config, "text_config", config)
    model, info = AutoModelForCausalLM.from_pretrained(
        model_path, config=text_config, dtype=dtype, device_map=device, output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"weights did not load cleanly: missing={sorted(map(str, info['missing_keys']))[:10]} "
                           f"mismatched={sorted(map(str, info['mismatched_keys']))[:10]}")
    return model.eval(), text_config


class Capture:
    """Forward hooks that keep only the planned positions of every layer."""

    def __init__(self, core):
        self.index = None
        self.out = [None] * (len(core.layers) + 1)
        self.handles = [core.embed_tokens.register_forward_hook(self._hook(0))]
        for i, layer in enumerate(core.layers):
            self.handles.append(layer.register_forward_hook(self._hook(i + 1)))

    def _hook(self, slot):
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            self.out[slot] = hidden[0].index_select(0, self.index)
        return hook

    def stacked(self):
        return torch.stack(self.out)  # (n_layers + 1, n_positions, hidden)

    def remove(self):
        for h in self.handles:
            h.remove()


def to_bits(t):
    """bf16 tensor -> uint16 numpy array with the same bits."""
    return t.contiguous().view(torch.int16).numpy().view(np.uint16)


def open_layers(out, n_layers, n_rows, hidden):
    arrays = []
    for layer in range(n_layers):
        path = out / f"layer_{layer:02d}.npy"
        if path.exists():
            arr = np.load(path, mmap_mode="r+")
            if arr.shape != (n_rows, hidden) or arr.dtype != np.uint16:
                raise RuntimeError(f"{path} has shape {arr.shape} {arr.dtype}, expected {(n_rows, hidden)} uint16")
        else:
            arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint16, shape=(n_rows, hidden))
        arrays.append(arr)
    return arrays


def require_fla():
    """transformers silently falls back to slow torch kernels if fla fails to import."""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
    except Exception as e:
        raise RuntimeError("flash-linear-attention does not import; install it (uv sync --extra kernels) "
                           "or pass --allow-torch-fallback to run the slow torch path") from e


def verify(model, traces, rows, layers, pick, max_nll, device):
    """Recompute a few finished traces with a plain forward pass and compare."""
    core = model.model
    results = []
    for i in pick:
        tr = traces[i]
        lo, n = tr["row_start"], tr["n_rows"]
        positions = torch.as_tensor(rows["pos"][lo:lo + n], dtype=torch.long, device=device)
        ids = torch.tensor(tr["input_ids"], device=device)[None]
        out = core(input_ids=ids, use_cache=False, output_hidden_states=True)
        hs = out.hidden_states
        worst = 0.0
        for layer, arr in enumerate(layers):
            stored = torch.from_numpy(np.ascontiguousarray(arr[lo:lo + n]).view(np.int16)).view(torch.bfloat16)
            stored = stored.to(device)
            if layer == len(layers) - 1:  # hidden_states[-1] is after the final norm
                stored = core.norm(stored)
            ref = hs[layer][0, positions]
            worst = max(worst, ((stored.float() - ref.float()).norm() / ref.float().norm()).item())
        # Next-token loss at the stored positions that have a next token.
        p = positions[positions + 1 < ids.shape[1]]
        logits = model.lm_head(out.last_hidden_state[0, p]).float()
        nll = torch.nn.functional.cross_entropy(logits, ids[0, p + 1]).item()
        results.append({"trace": tr["trace"], "id": tr["id"], "max_rel_err": worst, "nll": nll})
        print(f"verify trace {tr['trace']}: stored vs recomputed max rel err {worst:.2e}, "
              f"next-token loss {nll:.3f} nats", flush=True)
    ok = all(r["max_rel_err"] < 1e-2 and r["nll"] < max_nll for r in results)
    return ok, results


def save_done(out, done):
    tmp = out / "done.tmp.npy"
    np.save(tmp, done)
    os.replace(tmp, out / "done.npy")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", type=pathlib.Path, required=True)
    p.add_argument("--model", required=True, help="local model directory or HF repo id")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16"],
                   help="model dtype; stored activations are always bf16")
    p.add_argument("--limit", type=int, default=None, help="process only the first N pending traces")
    p.add_argument("--flush-every", type=int, default=100)
    p.add_argument("--skip-tokenizer-check", action="store_true")
    p.add_argument("--allow-torch-fallback", action="store_true",
                   help="run without flash-linear-attention (correct, much slower)")
    p.add_argument("--verify", type=int, default=5, help="finished traces to recompute at the end (0: skip)")
    p.add_argument("--verify-max-nll", type=float, default=3.0,
                   help="max mean next-token loss in nats; a model with broken weights is near ln(vocab)=12.4")
    args = p.parse_args(argv)

    meta = json.loads((args.plan / "meta.json").read_text())
    traces = [json.loads(line) for line in open(args.plan / "traces.jsonl")]
    rows = np.load(args.plan / "rows.npz")
    n_rows, hidden, n_layers = meta["n_rows"], meta["hidden_size"], meta["n_stored_layers"]

    tok_path = pathlib.Path(args.model) / "tokenizer.json"
    if tok_path.exists() and not args.skip_tokenizer_check:
        found = sha256(tok_path)
        if found != meta["tokenizer_sha256"]:
            raise RuntimeError(f"tokenizer.json sha256 {found} != {meta['tokenizer_sha256']} "
                               "(the plan's input_ids were made with that tokenizer)")

    plan_sha = sha256(args.plan / "meta.json")
    if (args.out / "meta.json").exists():
        previous = json.loads((args.out / "meta.json").read_text()).get("plan_meta_sha256")
        if previous != plan_sha:
            raise RuntimeError(f"{args.out} was written with a different plan; use a fresh --out")
    if args.device.startswith("cuda") and not args.allow_torch_fallback:
        require_fla()

    args.out.mkdir(parents=True, exist_ok=True)
    done_path = args.out / "done.npy"
    done = np.load(done_path) if done_path.exists() else np.zeros(len(traces), dtype=bool)
    if len(done) != len(traces):
        raise RuntimeError("done.npy does not match this plan; use a fresh --out")
    # Layer files are sparse and fill as rows are written: running out of disk would only
    # show up later, as a crash, so check up front.
    need = sum(t["n_rows"] for t, d in zip(traces, done) if not d) * hidden * 2 * n_layers
    free = shutil.disk_usage(args.out).free
    if free < need * 1.02:
        raise RuntimeError(f"{free / 1e9:.0f} GB free in {args.out}, {need / 1e9:.0f} GB needed")

    model, config = load_model(args.model, args.device, getattr(torch, args.dtype))
    core = model.model
    if config.hidden_size != hidden or config.num_hidden_layers + 1 != n_layers:
        raise RuntimeError(f"model has hidden {config.hidden_size} and {config.num_hidden_layers} layers; "
                           f"plan expects {hidden} and {n_layers - 1}")
    capture = Capture(core)

    layers = open_layers(args.out, n_layers, n_rows, hidden)

    run_meta = {
        "model": str(args.model),
        "model_config_sha256": sha256(pathlib.Path(args.model) / "config.json")
        if (pathlib.Path(args.model) / "config.json").exists() else None,
        "plan_meta_sha256": plan_sha,
        "dtype": args.dtype,
        "device": torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device,
        "versions": {d: version(d) for d in ("torch", "transformers", "flash-linear-attention",
                                             "causal-conv1d", "numpy")},
        "n_rows": n_rows,
        "n_stored_layers": n_layers,
        "layer_convention": meta["layer_convention"],
        "storage": "uint16 holding bf16 bits",
    }
    (args.out / "meta.json").write_text(json.dumps(run_meta, indent=2) + "\n")
    print(json.dumps(run_meta["versions"]))
    if run_meta["versions"]["flash-linear-attention"] is None:
        print("warning: flash-linear-attention is not installed; linear-attention layers use the slow torch path")

    pending = [i for i in range(len(traces)) if not done[i]]
    if args.limit is not None:
        pending = pending[:args.limit]
    print(f"{len(pending)} of {len(traces)} traces to process")

    t0, n_tok = time.time(), 0
    with torch.inference_mode():
        for k, i in enumerate(pending, 1):
            tr = traces[i]
            lo, n = tr["row_start"], tr["n_rows"]
            positions = rows["pos"][lo:lo + n]
            if not (rows["trace"][lo:lo + n] == tr["trace"]).all():
                raise RuntimeError(f"rows.npz does not match traces.jsonl at trace {tr['trace']}")
            ids = torch.tensor(tr["input_ids"], device=args.device)[None]
            capture.index = torch.as_tensor(positions, dtype=torch.long, device=args.device)
            core(input_ids=ids, use_cache=False)
            acts = to_bits(capture.stacked().to(torch.bfloat16).cpu())
            for layer in range(n_layers):
                layers[layer][lo:lo + n] = acts[layer]
            done[i] = True
            n_tok += ids.shape[1]

            if k % args.flush_every == 0 or k == len(pending):
                for arr in layers:
                    arr.flush()
                save_done(args.out, done)
                dt = time.time() - t0
                print(f"{k}/{len(pending)} traces, {n_tok / dt:.0f} tok/s, "
                      f"eta {dt / k * (len(pending) - k) / 60:.1f} min", flush=True)

    print(f"done: {int(done.sum())}/{len(traces)} traces")

    capture.remove()  # verification must not depend on the hooks it checks
    finished = np.flatnonzero(done)
    if args.verify and len(finished):
        pick = finished[np.linspace(0, len(finished) - 1, min(args.verify, len(finished))).astype(int)]
        with torch.inference_mode():
            ok, results = verify(model, traces, rows, layers, sorted(set(pick.tolist())),
                                 args.verify_max_nll, args.device)
        (args.out / "verify.json").write_text(json.dumps({"ok": ok, "traces": results}, indent=2) + "\n")
        if not ok:
            raise SystemExit(f"VERIFY FAILED: see {args.out / 'verify.json'}")
        print("verify OK")


if __name__ == "__main__":
    main()
