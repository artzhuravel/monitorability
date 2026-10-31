"""Check a new GPU against the A100 activations, and fla against torch on long sequences, before scoring on it.

score.py's own verification reruns the same kernels as the scored run, so it cannot catch a kernel that computes
wrong values on this GPU (flash-linear-attention has had silent wrong-output bugs on Blackwell). This runs the
production path of score.py (load_model with the chunked attention, the startup attention self-test, prefill with
the cache) and checks it three ways:

  1. A100 reference. The 8 short reference traces (144-260 tokens) at every --chunks size, compared at every layer
     and stored position with the rows harvested on an A100 by harvest/extract.py on Oct 24 (fla kernels, one full
     forward without cache, bf16). Chunk 64 runs several calls through the cache (the recurrent state handed
     between calls), but only 4 of the 255 rows lie past the first of fla's 64-token blocks of their call; at the
     production chunk each trace is one call and all 255 rows lie past it (2-5 iterations of the in-kernel
     recurrence across blocks, chunk_gated_delta_rule_fwd_h). Neither reaches the 128 iterations per call, the
     many chained calls or the long context of production: that is part 3.
  2. fla vs torch on this GPU (--mode both). The same captures with transformers' torch kernels (fla and
     causal-conv1d blocked before transformers is imported). Same GPU, same GEMMs: only the linear-attention
     kernels differ, so this is the comparison most sensitive to an fla miscompute.
  3. Long sequences (--render, with --mode both). Real rollouts of the render (default: the ones closest to 32k and
     128k tokens and the longest) prefilled at the production chunk, ~512 positions per sequence sampled over every
     call and every offset inside fla's 64-token blocks (so almost all depend on the multi-block recurrence and on
     the recurrent state carried across calls), compared fla vs torch at every layer, plus the mean next-token loss
     over every token. Every full-attention call is also spot-checked against an explicit float32 softmax at 4
     query rows (the chunked SDPA over contexts up to 262k is the same in both modes, so this is its independent
     check).

    python gpu_check.py --ref /workspace/gpu-ref --model /workspace/models/Qwen3.8-27B \
        --render /workspace/render --chunks 64,8192 --mode both --out /workspace/gpu_check.json

--mode fla uses the flash-linear-attention kernels, as score.py does; --mode torch blocks fla and causal-conv1d so
transformers binds its torch kernels (checked); --mode both (the default) runs each in a subprocess (each writes
<out>.<mode>.json and <out>.<mode>.npz with the captured activations as bf16 bits) and compares the two. A child
that crashes, or exits without writing its report, makes the run exit 2.

Reference (built on the laptop by make_gpu_ref.py from the A100 audit slice; see its docstring):
  ref.json      traces (id, input_ids, stored positions, rows in ref_acts.npy) and, per layer, the error of an
                independent CPU bf16 forward (torch kernels) against the same A100 rows, measured on 4 of the 8
                traces: per-trace median (cpu_rel_med = median over traces, cpu_rel_med_max = max), per-position
                90th percentile (cpu_p90 pooled, cpu_p90_max = max over traces) and max (cpu_rel_max)
  ref_acts.npy  uint16 holding bf16 bits, (65, n_rows, 5120); layer 0 = embedding output, layer i = decoder layer i
                output before the final norm

Gates, per layer (relative error |x - ref| / |ref| per position; f = 3 against the A100 rows, 2 for fla vs torch,
--between-factor):
  median over all rows        <= max(f x cpu_rel_med, 1e-3)
  median of each trace        <= max(f x cpu_rel_med_max, 1e-3)
  75th percentile, all rows   <= max(f x cpu_p90, 2e-3)
  75th percentile, each trace <= max(f x cpu_p90_max, 2e-3)    (a quarter of a trace's rows off)
  max over rows               <= max(f x cpu_rel_max, 0.05)     (a gross error at any one row)
  long sequences, also the median of each prefill call <= max(f x cpu_p90_max, 2e-3)
The 75th percentiles are held to a limit made from the CPU's 90th percentiles because the per-position errors are
heavy-tailed (at layer 1 most rows are ~5e-4 and a few ~5e-3): a 90th percentile of a 14-50 row trace sits on that
cliff. Drawing the 255 rows' errors at random from the 135 measured CPU rows, a per-trace 90th-percentile gate at
3x failed ~20% of simulated runs at the CPU noise level; these gates failed 0 of 200 at that level, 2% at 1.5x and
10% at 2x it (f = 3), and 10% at 1x with f = 1.5, hence f = 2 for fla vs torch. Garbage in fewer than a quarter of
one trace's rows is caught by the max gate where the layer's legitimate maximum allows it (all layers but 43-51
for 4 garbage rows; there single CPU rows already reach 0.3-0.67), and at any earlier layer it propagates from.
Layer 0 (the embedding) must match to 1e-6. Any non-finite value fails. A one-position-shift error is printed as
a diagnostic (it is 9-150x the median limit at every layer; misalignment is caught by the exact layer-0 match).
Also: the attention spot check (rel err <= 2e-2 per call), and with long sequences the mean next-token loss of fla
and torch must agree within --nll-tol (0.02 nats). The report lists every layer with the ratio of its worst
statistic to its limit.
"""

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import uuid

if os.environ.get("GPU_CHECK_BLOCK_FLA"):  # torch reference kernels: must happen before transformers is imported
    for name in ("fla", "causal_conv1d"):
        sys.modules[name] = None

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import score  # noqa: E402

CHUNKS = "64,8192"  # several calls through the cache; production (pod/run.sh on a 96 GB GPU)
NOISE_FACTOR = 3.0
BETWEEN_FACTOR = 2.0  # same GPU: only the linear-attention kernels differ (docstring)
MED_FLOOR = 1e-3
P75_FLOOR = 2e-3
MAX_FLOOR = 0.05
EMBED_TOL = 1e-6
ATTN_TOL = 2e-2
NLL_TOL = 0.02
LONG_LENGTHS = "32768,131072,max"
LONG_POSITIONS = 512
FLA_BLOCK = 64  # fla's internal chunk (BT) in chunk_gated_delta_rule


def bits_to_float(a):
    return torch.from_numpy(np.array(a).view(np.int16)).view(torch.bfloat16).float()  # a copy: a may be a memmap


def to_bits(x):
    return x.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)


def rel(x, y):
    return (x - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-12)


# --- capture ---------------------------------------------------------------------------------------------------

class AttentionCheck:
    """score.chunk_attention, plus an explicit float32 softmax reference at a few query rows of every call."""

    def __init__(self):
        self.worst, self.calls, self.max_queries, self.max_keys = 0.0, 0, 0, 0

    def __call__(self, module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        out, weights = score.chunk_attention(module, query, key, value, attention_mask, dropout=dropout,
                                             scaling=scaling, **kwargs)
        L, S = query.shape[2], key.shape[2]
        dev = query.device
        idx = torch.tensor(sorted({0, L // 3, (2 * L) // 3, L - 1}), device=dev)
        scale = query.shape[-1] ** -0.5 if scaling is None else scaling
        n_kv = key.shape[1]
        rep = query.shape[1] // n_kv
        hide = torch.arange(S, device=dev)[None, :] > (S - L + idx)[:, None]  # query i sits at S - L + i
        got_rows = out[0].index_select(0, idx).float()  # (m, Hq, d)
        num = den = 0.0
        for g in range(n_kv):
            q = query[0, g * rep:(g + 1) * rep].index_select(1, idx).float()  # (rep, m, d)
            s = (q @ key[0, g].float().T) * scale  # (rep, m, S)
            ref = s.masked_fill(hide, float("-inf")).softmax(-1) @ value[0, g].float()
            got = got_rows[:, g * rep:(g + 1) * rep].transpose(0, 1)
            num += float((got - ref).pow(2).sum())
            den += float(ref.pow(2).sum())
        err = (num / max(den, 1e-30)) ** 0.5
        self.worst = float("nan") if math.isnan(err) else max(self.worst, err)
        self.calls += 1
        self.max_queries, self.max_keys = max(self.max_queries, L), max(self.max_keys, S)
        return out, weights

    def report(self):
        ok = self.calls > 0 and self.worst <= ATTN_TOL
        return {"ok": bool(ok), "worst_rel_err": self.worst, "tol": ATTN_TOL, "calls": self.calls,
                "max_queries": self.max_queries, "max_keys": self.max_keys}


def capture(model, ids, positions, chunk, device):
    """Hidden states of every layer slot at `positions` (bf16, (n_slots, n_pos, hidden)) from chunked prefill with
    the cache, and the mean next-token loss over every token of `ids`."""
    core = model.model
    modules = [core.embed_tokens] + list(core.layers)
    ids_t = torch.as_tensor(np.asarray(ids, dtype=np.int64), device=device)
    n = len(ids_t)
    pos = torch.as_tensor(np.asarray(positions, dtype=np.int64), device=device)
    out = torch.zeros(len(modules), len(pos), core.config.hidden_size, dtype=torch.bfloat16, device=device)
    filled = torch.zeros(len(modules), len(pos), dtype=torch.bool, device=device)
    nll = torch.zeros((), dtype=torch.float64, device=device)
    window = {}

    def hook(k):
        def f(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            a, b = window["a"], window["b"]
            m = (pos >= a) & (pos < b)
            out[k, m] = hidden[0, pos[m] - a].to(torch.bfloat16)
            filled[k, m] = True
        return f

    def loss(module, inputs, output):  # output: the final norm of this chunk; position t predicts token t + 1
        nonlocal nll
        a, b = window["a"], window["b"]
        for i in range(0, min(b, n - 1) - a, 512):
            j = min(i + 512, min(b, n - 1) - a)
            logits = model.lm_head(output[0, i:j]).float()
            nll = nll + F.cross_entropy(logits, ids_t[a + i + 1:a + j + 1], reduction="sum").double()

    handles = [m.register_forward_hook(hook(k)) for k, m in enumerate(modules)]
    handles.append(core.norm.register_forward_hook(loss))
    try:
        score.prefill(core, ids_t, chunk, on_chunk=lambda a, b: window.update(a=a, b=b))
    finally:
        for h in handles:
            h.remove()
    if not bool(filled.all()):
        raise RuntimeError("some positions were not captured")
    return out.cpu(), float(nll) / max(n - 1, 1)


def block_depth(positions, n, chunk):
    """Per position: how many of fla's 64-token blocks precede it inside its own prefill call (0: the first)."""
    bounds = score.chunk_bounds(n, chunk)
    starts = np.array([a for a, _ in bounds])
    p = np.asarray(positions)
    return (p - starts[np.searchsorted(starts, p, side="right") - 1]) // FLA_BLOCK


def sample_positions(n, chunk, per_seq, seed):
    """~per_seq positions spread over every prefill call of an n-token sequence: each call's first, second and
    last token, the tokens on both sides of its first fla block boundary, and random ones (any block offset)."""
    rng = np.random.default_rng(seed)
    bounds = score.chunk_bounds(n, chunk)
    per_call = max(8, per_seq // len(bounds))
    pos = set()
    for a, b in bounds:
        pos |= {a, a + 1, b - 1, min(a + FLA_BLOCK - 1, b - 1), min(a + FLA_BLOCK, b - 1)}
        pos |= set(rng.choice(np.arange(a, b), min(per_call, b - a), replace=False).tolist())
    return sorted(int(p) for p in pos if 0 <= p < n)


def long_sequences(render, spec):
    """[(seq, trace_id, ids)] of the render: for each entry of spec ("max" or a token count), the longest sequence
    or the one closest to that length, each sequence at most once."""
    seqs = [json.loads(line) for line in open(render / "sequences.jsonl")]
    tokens = np.load(render / "tokens.npy", mmap_mode="r")
    lengths = np.array([s["length"] for s in seqs], dtype=np.int64)
    taken, out = set(), []
    for want in [w.strip() for w in spec.split(",") if w.strip()]:
        free = [k for k in range(len(seqs)) if k not in taken]
        if not free:
            break
        k = max(free, key=lambda k: (lengths[k], -k)) if want == "max" else \
            min(free, key=lambda k: (abs(lengths[k] - int(want)), k))
        taken.add(k)
        s = seqs[k]
        out.append((k, s.get("trace_id"), np.asarray(tokens[s["offset"]:s["offset"] + s["length"]], dtype=np.int64)))
    return out


# --- gates -----------------------------------------------------------------------------------------------------

def q75(x):
    return float(torch.quantile(x, 0.75)) if len(x) else float("nan")


def gate_layer(err, layer, base, factor, traces, calls=()):
    """Gate one layer's per-row relative errors. traces / calls: [(name, row index array)]."""
    if layer == 0:
        mx = float(err.max())
        ok = bool(torch.isfinite(err).all()) and mx <= EMBED_TOL
        return {"layer": 0, "rel_med": float(err.median()), "rel_p75": q75(err), "rel_max": mx,
                "fails": [] if ok else [f"embedding max {mx:.2e} > {EMBED_TOL:.0e}"], "ok": ok,
                "ratio": float("inf") if math.isnan(mx) else mx / EMBED_TOL}
    lim = {"median": max(factor * base["cpu_rel_med"], MED_FLOOR),
           "trace_median": max(factor * base["cpu_rel_med_max"], MED_FLOOR),
           "p75": max(factor * base["cpu_p90"], P75_FLOOR),
           "trace_p75": max(factor * base["cpu_p90_max"], P75_FLOOR),
           "max": max(factor * base["cpu_rel_max"], MAX_FLOOR)}
    lim["call_median"] = lim["trace_p75"]
    checks = [("median", "all rows", float(err.median())), ("p75", "all rows", q75(err)),
              ("max", "all rows", float(err.max()))]
    for name, rows in traces:
        e = err[torch.as_tensor(rows)]
        checks += [("trace_median", name, float(e.median())), ("trace_p75", name, q75(e))]
    for name, rows in calls:
        checks.append(("call_median", name, float(err[torch.as_tensor(rows)].median())))
    fails, ratio = [], 0.0
    for kind, where, v in checks:
        r = float("inf") if math.isnan(v) else v / lim[kind]
        ratio = max(ratio, r)
        if not r <= 1:
            fails.append(f"{kind} of {where} {v:.2e} > {lim[kind]:.2e}")
    ok = bool(torch.isfinite(err).all()) and not fails
    worst = lambda kind: max((v for k, _, v in checks if k == kind), default=float("nan"))  # noqa: E731
    return {"layer": layer, "rel_med": checks[0][2], "rel_p75": checks[1][2], "rel_max": checks[2][2],
            "worst_trace_median": worst("trace_median"), "worst_trace_p75": worst("trace_p75"),
            "worst_call_median": worst("call_median"), "limits": lim, "ratio": ratio, "fails": fails, "ok": ok}


def compare(got, ref, meta, factor, ref_is_bits=True):
    """Per layer gates of got (n_slots, n_rows, hidden) float against ref over the reference traces, plus the
    one-position-shift diagnostic."""
    traces = [(str(t.get("trace", t["id"])), np.arange(*t["ref_rows"])) for t in meta["traces"]]
    layers = []
    for layer in range(ref.shape[0]):
        r = bits_to_float(ref[layer]) if ref_is_bits else ref[layer]
        g = got[layer]
        res = gate_layer(rel(g, r), layer, meta["baseline"]["layers"][str(layer)], factor, traces)
        shift = []
        for t in meta["traces"]:
            lo, _ = t["ref_rows"]
            nxt = np.flatnonzero(np.diff(np.asarray(t["positions"])) == 1)
            if len(nxt):
                shift.append(rel(g[lo + nxt], r[lo + nxt + 1]))
        res["shift_med"] = float(torch.cat(shift).median()) if shift else float("nan")
        layers.append(res)
    return layers


def compare_long(a, b, positions, n, chunk, meta, factor):
    """Per layer gates of fla (a) vs torch (b) activations of one long sequence, per sequence and per call."""
    bounds = score.chunk_bounds(n, chunk)
    starts = np.array([lo for lo, _ in bounds])
    call = np.searchsorted(starts, np.asarray(positions), side="right") - 1
    calls = [(f"call {c} [{bounds[c][0]}, {bounds[c][1]})", np.flatnonzero(call == c)) for c in np.unique(call)]
    whole = [("sequence", np.arange(len(positions)))]
    return [gate_layer(rel(bits_to_float(a[k]), bits_to_float(b[k])), k, meta["baseline"]["layers"][str(k)],
                       factor, whole, calls) for k in range(a.shape[0])]


def summarize(name, layers):
    bad = [x["layer"] for x in layers if not x["ok"]]
    worst = max(layers, key=lambda x: x["ratio"])
    for x in layers:
        if x["layer"] in (0, 1, 16, 32, 48, 64) or not x["ok"]:
            shift = f", shift {x['shift_med']:.2f}" if "shift_med" in x else ""
            print(f"  [{name}] layer {x['layer']:2d}: median {x['rel_med']:.2e} p75 {x['rel_p75']:.2e} "
                  f"max {x['rel_max']:.2e}{shift}; worst/limit {x['ratio']:.2f}"
                  + ("  FAIL: " + "; ".join(x["fails"][:3]) if not x["ok"] else ""), flush=True)
    print(f"[{name}] {'PASS' if not bad else f'FAIL at layers {bad}'} (worst/limit {worst['ratio']:.2f} at layer "
          f"{worst['layer']})", flush=True)
    return not bad


# --- one mode --------------------------------------------------------------------------------------------------

def kernel_binding():
    """Module of the implementation transformers bound for the linear-attention kernels (fla or its torch code).

    use_kernel_func_from_hub_with_fallback resolves the package once, at import, into a closure cell named
    'implementation'."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    out = {}
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn"):
        fn = getattr(mq, name)
        cells = dict(zip(fn.__code__.co_freevars, fn.__closure__ or ()))
        impl = cells["implementation"].cell_contents if "implementation" in cells else fn
        out[name] = getattr(impl, "__module__", "?")
    return out


def check_binding(mode, binding):
    gdn = binding["torch_chunk_gated_delta_rule"]
    bad = (mode == "torch") == gdn.startswith("fla")
    if mode == "torch" and binding["causal_conv1d_fn"].startswith("causal_conv1d"):
        bad = True
    if bad:
        print(f"ERROR: mode {mode} but the kernels are bound to {binding}", flush=True)
        sys.exit(2)


def run_mode(args):
    binding = kernel_binding()  # fixed at import; check before loading 50 GB of weights
    print(f"[{args.mode}] kernels bound: {binding}", flush=True)
    check_binding(args.mode, binding)
    if args.mode == "fla" and args.device.startswith("cuda"):
        score.require_fla()
    meta = json.loads((args.ref / "ref.json").read_text())
    ref = np.load(args.ref / "ref_acts.npy", mmap_mode="r")
    missing = [k for k in ("cpu_rel_med", "cpu_rel_med_max", "cpu_p90", "cpu_p90_max", "cpu_rel_max")
               if k not in meta["baseline"]["layers"]["1"]]
    if missing:
        raise SystemExit(f"{args.ref}/ref.json lacks baseline {missing}: rebuild it with make_gpu_ref.py")

    model, _ = score.load_model(args.model, args.device, torch.bfloat16)
    core = model.model
    if len(core.layers) + 1 != ref.shape[0]:
        raise RuntimeError(f"model has {len(core.layers) + 1} layer slots, reference {ref.shape[0]}")
    self_test = score.attention_self_test(args.device) if args.device.startswith("cuda") else \
        score.attention_self_test(args.device, torch.float32, L=24, S=80, d=16, hq=4, hkv=2)
    from transformers import AttentionInterface

    attn = AttentionCheck()
    AttentionInterface.register(score.ATTN, attn)  # the model looks the function up by name at every call

    chunks = [int(c) for c in args.chunks.split(",")]
    arrays, ref_reports, ok = {}, {}, True
    with torch.inference_mode():
        for chunk in chunks:
            got, nll, depth = [], [], []
            for t in meta["traces"]:
                assert len(t["positions"]) == t["ref_rows"][1] - t["ref_rows"][0]
                acts, loss = capture(model, t["input_ids"], t["positions"], chunk, args.device)
                got.append(acts)
                nll.append(loss)
                depth.append(block_depth(t["positions"], len(t["input_ids"]), chunk))
            got = torch.cat(got, 1)
            arrays[f"ref_c{chunk}"] = to_bits(got)
            layers = compare(got.float(), ref, meta, NOISE_FACTOR)
            this_ok = summarize(f"{args.mode} vs A100, chunk {chunk}", layers)
            ok &= this_ok
            depth = np.concatenate(depth)
            ref_reports[str(chunk)] = {"ok": this_ok, "layers": layers, "nll": nll,
                                       "rows_past_first_fla_block": int((depth > 0).sum()), "rows": len(depth)}
        long_reports = []
        if args.render:
            for seq, trace_id, ids in long_sequences(args.render, args.long_lengths):
                positions = sample_positions(len(ids), args.long_chunk, args.long_positions, seed=seq)
                acts, loss = capture(model, ids, positions, args.long_chunk, args.device)
                arrays[f"long_{seq}"] = to_bits(acts)
                arrays[f"long_{seq}_pos"] = np.asarray(positions, dtype=np.int64)
                depth = block_depth(positions, len(ids), args.long_chunk)
                finite = bool(torch.isfinite(acts.float()).all()) and math.isfinite(loss)
                ok &= finite
                long_reports.append({"seq": seq, "trace_id": trace_id, "tokens": len(ids), "chunk": args.long_chunk,
                                     "calls": len(score.chunk_bounds(len(ids), args.long_chunk)),
                                     "positions": len(positions), "rows_past_first_fla_block": int((depth > 0).sum()),
                                     "nll": loss, "finite": finite})
                print(f"[{args.mode}] long seq {seq} ({len(ids)} tokens, {long_reports[-1]['calls']} calls of "
                      f"{args.long_chunk}): {len(positions)} positions captured, mean next-token loss {loss:.4f}, "
                      f"{'finite' if finite else 'NON-FINITE'}", flush=True)
    attention = attn.report()
    print(f"[{args.mode}] attention spot check: worst rel err {attention['worst_rel_err']:.1e} over "
          f"{attention['calls']} calls (up to {attention['max_queries']} queries x {attention['max_keys']} keys)"
          f"{'' if attention['ok'] else '  FAIL'}", flush=True)
    ok &= attention["ok"]
    print(f"[{args.mode}] {'PASS' if ok else 'FAIL'}", flush=True)
    if args.save_acts:
        with open(args.save_acts, "wb") as f:
            np.savez(f, **arrays)
    cuda = args.device.startswith("cuda")
    report = {"ok": bool(ok), "run_id": args.run_id, "mode": args.mode,
              "device": torch.cuda.get_device_name() if cuda else args.device,
              "capability": "sm_%d%d" % torch.cuda.get_device_capability() if cuda else None,
              "chunks": chunks, "kernels": binding, "attention_self_test": self_test, "attention_check": attention,
              "versions": {d: score.version(d) for d in ("torch", "transformers", "flash-linear-attention", "triton")},
              "ref_sha256": {n: score.sha256(args.ref / n) for n in ("ref.json", "ref_acts.npy")},
              "a100": ref_reports, "long": long_reports}
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    sys.exit(0 if ok else 1)


# --- both ------------------------------------------------------------------------------------------------------

def run_both(args, argv):
    run_id = uuid.uuid4().hex
    reports, acts, crashed = {}, {}, []
    for mode in ("fla", "torch"):
        out, npz = args.out.with_suffix(f".{mode}.json"), args.out.with_suffix(f".{mode}.npz")
        for f in (out, npz):
            f.unlink(missing_ok=True)  # never read a report left by an earlier run
        cmd = [sys.executable, os.path.abspath(__file__), *argv, "--mode", mode, "--out", str(out),
               "--save-acts", str(npz), "--run-id", run_id]
        proc = subprocess.run(cmd, check=False)
        report = json.loads(out.read_text()) if out.exists() else None
        if proc.returncode not in (0, 1) or report is None or report.get("run_id") != run_id or not npz.exists():
            print(f"[{mode}] CRASHED: exit {proc.returncode}, report {'written' if report else 'missing'}",
                  flush=True)
            crashed.append(mode)
            reports[mode] = {"ok": False, "crashed": True, "exit_code": proc.returncode}
        else:
            reports[mode] = report
            acts[mode] = np.load(npz)
    combined = {"ok": False, "fla": reports["fla"], "torch": reports["torch"], "crashed": crashed}
    if crashed:
        print("OVERALL CRASHED: modes", crashed, flush=True)
        args.out.write_text(json.dumps(combined, indent=1) + "\n")
        sys.exit(2)

    meta = json.loads((args.ref / "ref.json").read_text())
    a, b = acts["fla"], acts["torch"]
    ok = reports["fla"]["ok"] and reports["torch"]["ok"]
    between = {}
    for chunk in reports["fla"]["chunks"]:
        key = f"ref_c{chunk}"
        layers = compare(torch.stack([bits_to_float(x) for x in a[key]]), b[key], meta, args.between_factor)
        between[f"ref_chunk_{chunk}"] = {"ok": summarize(f"fla vs torch, ref traces, chunk {chunk}", layers),
                                         "layers": layers}
    nll = []
    for la, lb in zip(reports["fla"]["long"], reports["torch"]["long"]):
        seq = la["seq"]
        pa, pb = a[f"long_{seq}_pos"], b[f"long_{seq}_pos"]
        assert lb["seq"] == seq and np.array_equal(pa, pb), "the two modes captured different positions"
        layers = compare_long(a[f"long_{seq}"], b[f"long_{seq}"], pa, la["tokens"], la["chunk"], meta,
                              args.between_factor)
        name = f"fla vs torch, seq {seq} ({la['tokens']} tokens)"
        between[f"long_{seq}"] = {"ok": summarize(name, layers), "layers": layers, "tokens": la["tokens"],
                                  "calls": la["calls"], "positions": la["positions"],
                                  "rows_past_first_fla_block": la["rows_past_first_fla_block"]}
        d = abs(la["nll"] - lb["nll"])
        nll_ok = d <= args.nll_tol
        nll.append({"seq": seq, "fla": la["nll"], "torch": lb["nll"], "abs_diff": d, "ok": nll_ok})
        print(f"[{name}] mean next-token loss fla {la['nll']:.4f} torch {lb['nll']:.4f} (diff {d:.4f}, tol "
              f"{args.nll_tol}){'' if nll_ok else '  FAIL'}", flush=True)
    ok = ok and all(x["ok"] for x in between.values()) and all(x["ok"] for x in nll)
    if not reports["fla"]["long"]:
        print("note: no --render given, so long sequences were not checked", flush=True)
    print("OVERALL", "PASS" if ok else "FAIL", flush=True)
    combined.update(ok=bool(ok), fla_vs_torch=between, nll=nll)
    args.out.write_text(json.dumps(combined, indent=1) + "\n")
    sys.exit(0 if ok else 1)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", type=pathlib.Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--chunks", default=CHUNKS, help="comma-separated prefill chunks for the reference traces")
    p.add_argument("--mode", choices=["fla", "torch", "both"], default="both")  # both: see the docstring
    p.add_argument("--render", type=pathlib.Path, help="render.py output: also check long sequences")
    p.add_argument("--long-lengths", default=LONG_LENGTHS,
                   help="long sequences to check: token counts (the closest sequence) or 'max' (the longest)")
    p.add_argument("--long-chunk", type=int, default=8192, help="prefill chunk for the long sequences")
    p.add_argument("--long-positions", type=int, default=LONG_POSITIONS, help="positions sampled per sequence")
    p.add_argument("--between-factor", type=float, default=BETWEEN_FACTOR)
    p.add_argument("--nll-tol", type=float, default=NLL_TOL)
    p.add_argument("--save-acts", type=pathlib.Path, help="save the captured activations (.npz of bf16 bits)")
    p.add_argument("--run-id", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    if args.mode == "both":
        drop = {"--mode", "--out", "--save-acts", "--run-id"}  # set per child
        child, skip = [], False
        for x in argv:
            if skip:
                skip = False
            elif x in drop:
                skip = True
            elif x.split("=", 1)[0] not in drop:
                child.append(x)
        run_both(args, child)
    if args.mode == "torch" and not os.environ.get("GPU_CHECK_BLOCK_FLA"):
        os.execve(sys.executable, [sys.executable, os.path.abspath(__file__), *argv],
                  {**os.environ, "GPU_CHECK_BLOCK_FLA": "1"})
    run_mode(args)


if __name__ == "__main__":
    main()
