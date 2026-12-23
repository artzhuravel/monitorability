"""Build the reference bundle for gpu_check.py from the A100 audit slice (laptop).

It writes ref_acts.npy (the A100 rows as bf16 bits) and ref.json (the traces and, per layer, the CPU-vs-A100 error
baseline that gpu_check.py's gates scale), and asserts every cross-check against the harvest plan.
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
