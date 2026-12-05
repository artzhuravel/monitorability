"""Remove one probe's direction from others: for every layer and vector part, v_perp = v - (v . u) u with u the unit
vector of the nuisance probe at that layer and part. Writes a probes directory (probes.npy, meta.json) holding the
inputs plus one `<probe>_perp_<nuisance>` probe per base probe, usable by score.py and harvest/cross_eval.py.

    python project_probes.py --probes P --nuisance shortcut_salience --base a,b --out OUT

A nuisance vector that is non-finite or zero leaves the projected vector NaN (no candidate), as score.py treats it.
"""

import argparse
import json
import pathlib
import sys

import numpy as np


def project(v, u):
    """v and u: (..., hidden). v minus its component along u, NaN where u is unusable."""
    v = np.asarray(v, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    norm = np.linalg.norm(np.nan_to_num(u), axis=-1, keepdims=True)
    ok = np.isfinite(u).all(-1, keepdims=True) & (norm > 0)
    unit = np.where(ok, np.nan_to_num(u) / np.where(norm > 0, norm, 1.0), 0.0)
    out = v - (v * unit).sum(-1, keepdims=True) * unit
    return np.where(ok, out, np.nan)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--probes", type=pathlib.Path, required=True)
    p.add_argument("--nuisance", required=True)
    p.add_argument("--base", required=True, help="comma-separated probes to project")
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args(argv)
    meta = json.loads((a.probes / "meta.json").read_text())
    vecs = np.load(a.probes / "probes.npy")
    names = list(meta["probes"])
    base = a.base.split(",")
    if missing := [n for n in [a.nuisance, *base] if n not in names]:
        sys.exit(f"not in {a.probes}: {missing}")
    if vecs.shape[0] != len(names):
        sys.exit(f"probes.npy has {vecs.shape[0]} probes, meta.json {len(names)}")
    u = vecs[names.index(a.nuisance)]
    extra = [project(vecs[names.index(b)], u).astype(vecs.dtype) for b in base]
    a.out.mkdir(parents=True, exist_ok=False)
    np.save(a.out / "probes.npy", np.concatenate([vecs, np.stack(extra)]))
    new = [f"{b}_perp_{a.nuisance}" for b in base]
    meta = dict(meta, probes=names + new,
                projected={n: {"base": b, "nuisance": a.nuisance} for n, b in zip(new, base)},
                projected_from=str(a.probes))
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    cos = {}
    for b, e in zip(base, extra):
        v = vecs[names.index(b)].astype(np.float64)
        num = (np.nan_to_num(v) * np.nan_to_num(u.astype(np.float64))).sum(-1)
        den = np.linalg.norm(np.nan_to_num(v), axis=-1) * np.linalg.norm(np.nan_to_num(u.astype(np.float64)), axis=-1)
        cos[b] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    print(f"wrote {a.out}: {len(new)} projected probes ({', '.join(new)})")
    for b, c in cos.items():
        layer = list(meta["layers"]).index(35) if 35 in meta["layers"] else 0
        print(f"  cos({b}, {a.nuisance}) at layer {meta['layers'][layer]} per part {meta['parts']}: "
              + " ".join(f"{x:+.2f}" for x in c[layer]))


if __name__ == "__main__":
    main()
