"""Build the reference bundle for gpu_check.py from the A100 audit slice (run on the laptop).

    python make_gpu_ref.py --audit ~/data/monitorability/pod-a100-2026-10-24/audit --plan ../harvest/plan \
        --out ~/data/monitorability/probe-eval/gpu-ref-v2

Inputs:
  <audit>/ref_slice.npz, ref_slice.json  the stored A100 rows (harvest/extract.py, fla kernels, one full forward
                                          without cache, bf16) of 8 short reference traces: "traces", "rows" (row
                                          indices of plan/rows.npz) and layer_00..layer_64 (uint16 bf16 bits)
  <audit>/fidelity/forward_bf16.json     independent CPU bf16 forward (torch kernels, eager attention) of 4 of
                                          those traces against the same A100 rows (per-trace median errors)
  <audit>/fidelity/mine_bf16_trace*.npy  that forward's activations at the stored positions (int16 bf16 bits,
                                          (65, n_rows, 5120)), for per-position error quantiles
  <plan>  harvest/plan: traces.jsonl (trace, id, row_start, n_rows, input_ids) and rows.npz (trace, pos, token)

Output (<out>):
  ref_acts.npy  uint16 bf16 bits (65, n_rows, 5120), the A100 rows in ref_slice order
  ref.json      traces [{trace, id, input_ids, positions, ref_rows}] and baseline.layers[L]:
                  cpu_rel_med      median over the measured traces of the per-trace median rel error
                                   (forward_bf16.json rel_med, |cpu - a100| / |cpu|)
                  cpu_rel_med_max  max over the measured traces of that median
                  shift_rel_med    median over traces of a one-position shift's median rel error
                  cpu_p90          90th percentile of the per-position rel error |cpu - a100| / |a100|, all
                                   measured positions pooled
                  cpu_p90_max      max over the measured traces of the per-trace 90th percentile
                  cpu_rel_max      max per-position rel error over all measured positions
                baseline.traces_measured lists the traces the CPU forward covered (4 of the 8); gpu_check.py applies
                these per-layer limits to all 8 traces (the 4 measured traces' medians are within 1.3x of each other).
Every cross-check (row ranges, trace ids, positions, tokens) is asserted; the sha256 of both files is printed.
"""

import argparse
import hashlib
import json
import pathlib

import numpy as np
import torch


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bits(a):
    return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(torch.bfloat16).float()


def build(audit, plan, out):
    z = np.load(audit / "ref_slice.npz")
    sl = json.loads((audit / "ref_slice.json").read_text())
    n_layers = sum(k.startswith("layer_") for k in z.files)
    acts = np.stack([z[f"layer_{k:02d}"] for k in range(n_layers)])
    assert acts.dtype == np.uint16 and acts.shape[1] == sl["n_rows"] == len(z["rows"]), acts.shape
    rows = np.load(plan / "rows.npz")
    plan_traces = {}
    want = {t["trace"] for t in sl["traces"]}
    for line in open(plan / "traces.jsonl"):
        t = json.loads(line)
        if t["trace"] in want:
            plan_traces[t["trace"]] = t
    assert list(z["traces"]) == [t["trace"] for t in sl["traces"]]

    traces, k = [], 0
    for t in sl["traces"]:
        pt = plan_traces[t["trace"]]
        assert (pt["id"], pt["row_start"], pt["n_rows"]) == (t["id"], t["row_start"], t["n_rows"]), t
        lo, n = t["row_start"], t["n_rows"]
        assert np.array_equal(z["rows"][k:k + n], np.arange(lo, lo + n)), t
        assert (rows["trace"][lo:lo + n] == t["trace"]).all(), t
        pos = rows["pos"][lo:lo + n].astype(int).tolist()
        ids = pt["input_ids"]
        assert max(pos) < len(ids) and [ids[p] for p in pos] == rows["token"][lo:lo + n].tolist(), t
        traces.append({"trace": t["trace"], "id": t["id"], "input_ids": ids, "positions": pos,
                       "ref_rows": [k, k + n]})
        k += n

    fwd = json.loads((audit / "fidelity" / "forward_bf16.json").read_text())["traces"]
    by_trace = {t["trace"]: t for t in traces}
    per_pos = {}  # trace -> (n_layers, n_rows) rel err of the CPU forward against the A100 rows
    for tr in sorted(fwd, key=int):
        t = by_trace[int(tr)]
        mine = np.load(audit / "fidelity" / f"mine_bf16_trace{tr}.npy")
        lo, hi = t["ref_rows"]
        assert mine.shape == (n_layers, hi - lo, acts.shape[2]), mine.shape
        e = []
        for layer in range(n_layers):
            r, c = bits(acts[layer, lo:hi]), bits(mine[layer])
            e.append((c - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-12))
        per_pos[int(tr)] = torch.stack(e)
    pooled = torch.cat(list(per_pos.values()), 1)

    layers = {}
    for layer in range(n_layers):
        meds = [fwd[tr]["layers"][str(layer)]["rel_med"] for tr in fwd]
        shifts = [fwd[tr]["layers"][str(layer)]["rel_shift_med"] for tr in fwd]
        layers[str(layer)] = {
            "cpu_rel_med": float(np.median(meds)),
            "cpu_rel_med_max": float(np.max(meds)),
            "shift_rel_med": float(np.median(shifts)),
            "cpu_p90": float(pooled[layer].quantile(0.9)),
            "cpu_p90_max": float(max(e[layer].quantile(0.9) for e in per_pos.values())),
            "cpu_rel_max": float(pooled[layer].max()),
        }
    meta = {
        "source": "A100 80GB PCIe, /workspace/acts (harvest/extract.py, fla kernels), Oct 24 2026; "
                  "rows of harvest/plan",
        "storage": "ref_acts.npy uint16 holding bf16 bits, shape (65 layers, rows, 5120); layer 0 = embedding, "
                   "i = decoder layer i output",
        "traces": traces,
        "baseline": {
            "what": f"independent CPU bf16 forward (torch kernels) vs these A100 rows, audit/fidelity/"
                    f"forward_bf16.json and mine_bf16_trace*.npy; medians over {len(fwd)} traces, quantiles over "
                    f"their positions",
            "traces_measured": sorted(int(t) for t in fwd),
            "layers": layers,
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "ref_acts.npy", acts)
    (out / "ref.json").write_text(json.dumps(meta) + "\n")
    for name in ("ref.json", "ref_acts.npy"):
        print(f"{sha256(out / name)}  {name}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audit", type=pathlib.Path, required=True)
    p.add_argument("--plan", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args(argv)
    build(args.audit.expanduser(), args.plan.expanduser(), args.out.expanduser())


if __name__ == "__main__":
    main()
