"""Copy the scores of some probes out of a score.py directory, as a smaller directory that select_probe.py and
compare_arms.py read like the original (e.g. to keep the results when a cluster's disk goes away).

    python extract_scores.py --scores S/merged --probes P --out OUT --probe-names gf:i_expl_f,ef:ef_all

Writes OUT/scores (stats.npy, close.npy, close_rows.npy, ntokens.npy, done.npy, meta.json, verify.json) and OUT/probes
(probes.npy, meta.json) holding only those probes, with the probes_sha256 and degenerate_vectors adjusted, so the
provenance checks still hold. argmax.npy and per-token files are not copied.
"""

import argparse
import hashlib
import json
import pathlib
import shutil
import sys

import numpy as np

import select_probe as sp


def probes_sha(d):
    return hashlib.sha256((sp.sha256(d / "probes.npy") + sp.sha256(d / "meta.json")).encode()).hexdigest()


def copy_vectors(src, dst, vecs, block=512):
    """(rows, layers, vectors, 4) memmap -> only those vectors."""
    a = np.load(src, mmap_mode="r")
    if a.ndim != 4 or a.shape[3] != 4:
        raise ValueError(f"{src}: shape {a.shape}")
    out = np.lib.format.open_memmap(dst, "w+", a.dtype, (a.shape[0], a.shape[1], len(vecs), 4))
    for i in range(0, a.shape[0], block):
        out[i:i + block] = a[i:i + block][:, :, vecs]
    out.flush()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", type=pathlib.Path, required=True)
    p.add_argument("--probes", type=pathlib.Path, required=True, help="the probes directory scored (probes.npy, meta.json)")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--probe-names", required=True, help="comma-separated")
    a = p.parse_args(argv)
    if a.out.exists():
        sys.exit(f"{a.out} exists")
    pm = json.loads((a.probes / "meta.json").read_text())
    keep = a.probe_names.split(",")
    if missing := [k for k in keep if k not in pm["probes"]]:
        sys.exit(f"not in {a.probes}: {missing}")
    sm = json.loads((a.scores / "meta.json").read_text())
    if sm.get("probes_sha256") != probes_sha(a.probes):
        sys.exit(f"{a.scores} was not scored with {a.probes}")
    Q = len(pm["parts"])
    vecs = [pm["probes"].index(k) * Q + q for k in keep for q in range(Q)]
    names = [f"{k}/{q}" for k in keep for q in pm["parts"]]
    if [sm["vectors"][v] for v in vecs] != names:
        sys.exit("vector order in the scores' meta.json does not match the probes directory")
    scores, probes = a.out / "scores", a.out / "probes"
    scores.mkdir(parents=True)
    probes.mkdir()
    pv = np.load(a.probes / "probes.npy", mmap_mode="r")
    np.save(probes / "probes.npy", pv[[pm["probes"].index(k) for k in keep]])
    (probes / "meta.json").write_text(json.dumps(pm | {"probes": keep}))
    for f in ("stats.npy", "close.npy"):
        copy_vectors(a.scores / f, scores / f, vecs)
    for f in ("close_rows.npy", "ntokens.npy", "done.npy", "verify.json"):
        shutil.copy(a.scores / f, scores / f)
    deg = [d for d in sm["degenerate_vectors"] if d["vector"] in names]
    sm |= {"vectors": names, "degenerate_vectors": deg, "probes_sha256": probes_sha(probes),
           "extracted_from": {"scores": str(a.scores), "probes_sha256": sm["probes_sha256"]}}
    (scores / "meta.json").write_text(json.dumps(sm, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
