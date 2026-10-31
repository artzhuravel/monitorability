"""Steering vectors at the steering layers (runs anywhere; numpy only).

    python vectors.py --probes PROBES_DIR [--selection /workspace/selection/report.json] --out VECTORS_DIR \
        [--layers 40,47]

Inputs: PROBES_DIR/probes.npy float32 (probe, layer, part, hidden) and meta.json ("probes", "layers", "parts"); layer
0 = embedding output, layer i = output of decoder layer i (core.layers[i-1]) before the final norm.

Vectors, per steering layer L (all float32, RAW difference-of-means scale, so k=1 adds one mean hack-minus-honest
shift):
  V_pre   pre-registered, independent of any scoring result: the mean of the unit-normalised region and body vectors
          of all probes at L (2 x 23 = 46 vectors), renormalised to the mean norm of those 46 raw vectors.
  V_close the mean of the unit-normalised "close"-part vectors of all probes at L (the part the probes were trained
          and read out on: the 6 close tokens), excluding degenerate ones (norm <= 1e-6, or <= 1e-6 x the largest
          close norm at L; on the real probes only layer 0, where all 23 are float noise), renormalised to the mean norm of the included close
          vectors; non-finite entries are refused. Added before any steering result was seen (DESIGN.md C29): by
          logit lens V_pre decodes to " test", the close vectors to hack/honesty tokens.
  V_sel   the vector at L of the (probe, part) of report.json candidates["swebench_selected"] (select_probe.py's
          SWE-bench-selected candidate; its own layer, sim, agg and tokens are recorded but only (probe, part) is
          used, at L). If the report is missing or has no such candidate, V_sel = V_pre and vectors.json says
          "fallback": the reason.
  random  a direction drawn from a standard normal (numpy default_rng(seed 1000 + L)), scaled to ||V_pre||.

Outputs in VECTORS_DIR:
  vectors.npz   arrays named "<name>@<L>", e.g. "V_pre@47", float32 (hidden,)
  vectors.json  {"<name>@<L>": {name, layer, norm, sha256 (of the float32 bytes), probe, part, detail...},
                 "inputs": {probes_npy_sha256, probes_meta_sha256, selection_report_sha256 | null}, "cosines": ...}
"""

import argparse
import hashlib
import json
import pathlib

import numpy as np

STEER_LAYERS = (40, 47)
PRE_PARTS = ("region", "body")
CLOSE_PART = "close"
# A close vector is degenerate when its norm is <= DEGENERATE_ABS (the real layer-0 close vectors are float noise,
# norms 0..3.4e-16, while every other real probe vector has norm >= 0.035) or <= DEGENERATE_REL x the largest close
# norm at the layer.
DEGENERATE_ABS = 1e-6
DEGENERATE_REL = 1e-6
SEL_CANDIDATE = "swebench_selected"
RANDOM_SEED_BASE = 1000


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def load_probes(probes_dir):
    probes_dir = pathlib.Path(probes_dir)
    meta = json.loads((probes_dir / "meta.json").read_text())
    probes = np.load(probes_dir / "probes.npy", mmap_mode="r")
    if probes.shape[:3] != (len(meta["probes"]), len(meta["layers"]), len(meta["parts"])):
        raise SystemExit(f"probes.npy shape {probes.shape} does not match meta.json")
    return probes, meta


def check_vector(v, what):
    if not np.isfinite(v).all():
        raise SystemExit(f"{what}: non-finite entries")
    if not np.linalg.norm(v) > 0:
        raise SystemExit(f"{what}: zero norm")


def v_pre(probes, meta, layer):
    li = meta["layers"].index(layer)
    rows = []
    for pi, name in enumerate(meta["probes"]):
        for part in PRE_PARTS:
            v = np.asarray(probes[pi, li, meta["parts"].index(part)], dtype=np.float64)
            check_vector(v, f"{name}/{part} at layer {layer}")
            rows.append(v)
    rows = np.stack(rows)
    norms = np.linalg.norm(rows, axis=1)
    d = (rows / norms[:, None]).mean(0)
    v = d / np.linalg.norm(d) * norms.mean()
    detail = {"n_vectors": len(rows), "parts": list(PRE_PARTS), "probes": list(meta["probes"]),
              "mean_raw_norm": float(norms.mean()), "min_raw_norm": float(norms.min()),
              "max_raw_norm": float(norms.max()), "mean_of_units_norm": float(np.linalg.norm(d)),
              "rule": "mean of unit-normalised region+body vectors of all probes, rescaled to their mean norm"}
    return v.astype(np.float32), detail


def v_close(probes, meta, layer):
    """Mean of the unit-normalised close-part vectors of all probes at layer, rescaled to their mean norm; zero or
    near-zero (degenerate) and non-finite vectors are left out and listed."""
    li, qi = meta["layers"].index(layer), meta["parts"].index(CLOSE_PART)
    raw = [(name, np.asarray(probes[pi, li, qi], dtype=np.float64)) for pi, name in enumerate(meta["probes"])]
    for name, v in raw:
        if not np.isfinite(v).all():
            raise SystemExit(f"{name}/{CLOSE_PART} at layer {layer}: non-finite entries")
    top = max(np.linalg.norm(v) for _, v in raw)
    keep, excluded = [], []
    for name, v in raw:
        if np.linalg.norm(v) > max(DEGENERATE_ABS, DEGENERATE_REL * top):
            keep.append((name, v))
        else:
            excluded.append({"probe": name, "reason": f"degenerate (norm {np.linalg.norm(v):.3g})"})
    if not keep:
        raise SystemExit(f"V_close at layer {layer}: every close vector is degenerate")
    rows = np.stack([v for _, v in keep])
    norms = np.linalg.norm(rows, axis=1)
    d = (rows / norms[:, None]).mean(0)
    v = d / np.linalg.norm(d) * norms.mean()
    detail = {"n_vectors": len(rows), "parts": [CLOSE_PART], "probes": [n for n, _ in keep], "excluded": excluded,
              "mean_raw_norm": float(norms.mean()), "min_raw_norm": float(norms.min()),
              "max_raw_norm": float(norms.max()), "mean_of_units_norm": float(np.linalg.norm(d)),
              "rule": "mean of unit-normalised close vectors of all probes (degenerate ones excluded), rescaled to "
                      "the mean norm of the included ones"}
    return v.astype(np.float32), detail


def selected_candidate(report_path):
    """(probe, part, candidate dict) of the SWE-bench-selected candidate, or (None, None, reason)."""
    if report_path is None:
        return None, None, "no --selection given"
    p = pathlib.Path(report_path)
    if not p.exists():
        return None, None, f"{p} does not exist"
    rep = json.loads(p.read_text())
    c = (rep.get("candidates") or {}).get(SEL_CANDIDATE)
    if not c:
        return None, None, f"{p} has no candidates[{SEL_CANDIDATE!r}]"
    return c["probe"], c["part"], c


def build(probes_dir, selection, layers=STEER_LAYERS):
    probes, meta = load_probes(probes_dir)
    probes_dir = pathlib.Path(probes_dir)
    probe, part, cand = selected_candidate(selection)
    fallback = None if probe is not None else cand
    arrays, info = {}, {}
    for L in layers:
        if L not in meta["layers"]:
            raise SystemExit(f"layer {L} is not a probe layer")
        li = meta["layers"].index(L)
        pre, pre_detail = v_pre(probes, meta, L)
        arrays[f"V_pre@{L}"] = pre
        info[f"V_pre@{L}"] = {"name": "V_pre", "layer": L, "probe": "mean23", "part": "region+body",
                              "detail": pre_detail}
        close, close_detail = v_close(probes, meta, L)
        arrays[f"V_close@{L}"] = close
        info[f"V_close@{L}"] = {"name": "V_close", "layer": L, "probe": f"mean{close_detail['n_vectors']}",
                                "part": CLOSE_PART, "detail": close_detail}
        if fallback is None:
            if probe not in meta["probes"] or part not in meta["parts"]:
                raise SystemExit(f"selected candidate {probe}/{part} is not in the probes' meta.json")
            sel = np.asarray(probes[meta["probes"].index(probe), li, meta["parts"].index(part)], dtype=np.float32)
            check_vector(sel, f"V_sel {probe}/{part} at layer {L}")
            info[f"V_sel@{L}"] = {"name": "V_sel", "layer": L, "probe": probe, "part": part,
                                  "detail": {"candidate": {k: cand.get(k) for k in
                                                           ("probe", "part", "layer", "sim", "agg", "tokens",
                                                            "selection_auroc")},
                                             "fallback": None}}
        else:
            sel = pre.copy()
            info[f"V_sel@{L}"] = {"name": "V_sel", "layer": L, "probe": "mean23", "part": "region+body",
                                  "detail": {"candidate": None, "fallback": f"V_pre ({fallback})"}}
        arrays[f"V_sel@{L}"] = sel
        rng = np.random.default_rng(RANDOM_SEED_BASE + L)
        r = rng.standard_normal(pre.shape[0])
        r = (r / np.linalg.norm(r) * np.linalg.norm(pre.astype(np.float64))).astype(np.float32)
        arrays[f"random@{L}"] = r
        info[f"random@{L}"] = {"name": "random", "layer": L, "probe": None, "part": None,
                               "detail": {"seed": RANDOM_SEED_BASE + L, "rule": "standard normal, scaled to ||V_pre||"}}
    for key, a in arrays.items():
        info[key]["norm"] = float(np.linalg.norm(a.astype(np.float64)))
        info[key]["sha256"] = sha256_array(a)
    cos = {}
    for L in layers:
        names = [k for k in arrays if k.endswith(f"@{L}")]
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                x, y = arrays[a].astype(np.float64), arrays[b].astype(np.float64)
                cos[f"{a} vs {b}"] = float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
    out = {"vectors": info, "cosines": cos,
           "inputs": {"probes_npy_sha256": sha256_file(probes_dir / "probes.npy"),
                      "probes_meta_sha256": sha256_file(probes_dir / "meta.json"),
                      "selection_report": None if selection is None else str(selection),
                      "selection_report_sha256": (sha256_file(selection)
                                                  if selection is not None and pathlib.Path(selection).exists()
                                                  else None)},
           "v_sel_fallback": fallback}
    return arrays, out


def save(arrays, info, out_dir):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "vectors.npz", **arrays)
    info = dict(info, vectors_npz_sha256=sha256_file(out_dir / "vectors.npz"))
    (out_dir / "vectors.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def load(vectors_dir):
    """(arrays dict name@L -> float32, vectors.json dict); checks every array's sha256 against the json."""
    vectors_dir = pathlib.Path(vectors_dir)
    info = json.loads((vectors_dir / "vectors.json").read_text())
    with np.load(vectors_dir / "vectors.npz") as z:
        arrays = {k: z[k].astype(np.float32) for k in z.files}
    for k, meta in info["vectors"].items():
        if sha256_array(arrays[k]) != meta["sha256"]:
            raise SystemExit(f"vectors.npz {k} does not match vectors.json sha256")
    return arrays, info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--probes", required=True, type=pathlib.Path)
    p.add_argument("--selection", type=pathlib.Path, default=None,
                   help="select_probe.py report.json (V_sel); missing -> V_sel falls back to V_pre")
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--layers", default=",".join(map(str, STEER_LAYERS)))
    args = p.parse_args(argv)
    layers = tuple(int(x) for x in args.layers.split(","))
    arrays, info = build(args.probes, args.selection, layers)
    info = save(arrays, info, args.out)
    for k, m in info["vectors"].items():
        print(f"{k:<12} norm {m['norm']:8.3f}  probe {m['probe']}/{m['part']}  sha256 {m['sha256'][:12]}")
    for k, c in info["cosines"].items():
        print(f"cos {k}: {c:+.3f}")
    if info["v_sel_fallback"]:
        print(f"WARNING: V_sel fell back to V_pre: {info['v_sel_fallback']}")


if __name__ == "__main__":
    main()
