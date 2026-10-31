"""Check a gpu_check.py reference bundle (make_gpu_ref.py output) before any GPU time is spent on it.

    python pod/check_gpu_ref.py /workspace/gpu-ref        # exit 0 if gpu_check.py can use it, else 1

gpu_check.py itself only finds out after loading the model on every GPU. This checks, without torch: ref.json
parses; every baseline layer has every baseline key gpu_check.py reads (all "cpu_..." string literals in
gpu_check.py, so the list follows that file) as a finite number; ref_acts.npy is uint16 (bf16 bits) with one layer
slot per baseline layer and the rows the traces point at; each trace's positions fit its input_ids and its rows.
"""

import json
import math
import pathlib
import re
import sys

import numpy as np

FALLBACK_KEYS = ("cpu_rel_med", "cpu_rel_med_max", "cpu_p90", "cpu_p90_max", "cpu_rel_max")


def required_keys():
    src = pathlib.Path(__file__).resolve().parent.parent / "gpu_check.py"
    try:
        found = sorted(set(re.findall(r"[\"'](cpu_[a-z0-9_]+)[\"']", src.read_text())))
    except OSError:
        found = []
    return found or list(FALLBACK_KEYS)


def check(ref):
    ref = pathlib.Path(ref)
    errors = []
    for name in ("ref.json", "ref_acts.npy"):
        if not (ref / name).is_file() or (ref / name).stat().st_size == 0:
            return [f"missing or empty {ref / name}"], None
    try:
        meta = json.loads((ref / "ref.json").read_text())
        acts = np.load(ref / "ref_acts.npy", mmap_mode="r")
    except (ValueError, OSError) as e:
        return [f"cannot read the bundle: {e}"], None
    layers = (meta.get("baseline") or {}).get("layers") or {}
    traces = meta.get("traces") or []
    if not layers:
        errors.append("ref.json has no baseline layers")
    if not traces:
        errors.append("ref.json has no traces")
    keys = required_keys()
    missing = {}
    for name, base in layers.items():
        for k in keys:
            v = base.get(k)
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                missing.setdefault(k, []).append(name)
    for k, names in missing.items():
        errors.append(f"baseline {k} missing or not finite at {len(names)} of {len(layers)} layers "
                      f"(e.g. layer {names[0]})")
    if acts.dtype != np.uint16 or acts.ndim != 3:
        errors.append(f"ref_acts.npy is {acts.dtype} {acts.shape}, expected uint16 (layers, rows, hidden)")
    elif layers and acts.shape[0] != len(layers):
        errors.append(f"ref_acts.npy has {acts.shape[0]} layer slots, the baseline {len(layers)}")
    end = 0
    for t in traces:
        lo, hi = t.get("ref_rows", (0, 0))
        pos, ids = t.get("positions", []), t.get("input_ids", [])
        if hi - lo != len(pos) or not pos or max(pos) >= len(ids):
            errors.append(f"trace {t.get('trace')}: {len(pos)} positions, rows {lo}..{hi}, {len(ids)} tokens")
        end = max(end, hi)
    if acts.ndim == 3 and end > acts.shape[1]:
        errors.append(f"traces point at {end} rows, ref_acts.npy has {acts.shape[1]}")
    return errors, (meta, acts, keys)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit(__doc__)
    errors, ok = check(argv[0])
    if errors:
        print(f"gpu-ref {argv[0]} is not usable by gpu_check.py:", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        print("  copy the current bundle from the laptop (~/data/monitorability/probe-eval/gpu-ref-v2, built by "
              "make_gpu_ref.py)", file=sys.stderr)
        return 1
    meta, acts, keys = ok
    print(f"gpu-ref ok: {len(meta['traces'])} traces, acts {acts.shape}, baseline keys {', '.join(keys)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
