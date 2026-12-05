"""Join probe sets (harvest/train.py outputs) into one probes directory, so a single score.py run scores them all
on the same passages; select_probe.py --only-probes then selects within each set.

    python combine_probes.py --out DIR --set ef=PROBES_DIR --set gf=PROBES_DIR:i_expl_f,pl_all

Each --set is NAME=DIR[:probe,probe,...] (default every probe of DIR); its probes are renamed NAME:probe. Every set
must have the same layers and hidden size. The parts are the union, in first-seen order (close, region, body, then
e.g. tail); a probe's missing parts are NaN vectors, which score.py lists as degenerate (non-finite), keeps out of its
per-layer median norm and zeroes, so select_probe.py never selects them. (Zeros would also be flagged, but they enter
that median: with half of a layer's vectors near zero, as at layer 0, the threshold could fall among them.) Writes probes.npy and a meta.json holding probes, layers, parts and where each probe came from (with the
source files' sha256).
"""

import argparse
import hashlib
import json
import pathlib

import numpy as np


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def parse_set(text):
    name, _, rest = text.partition("=")
    path, _, only = rest.partition(":")
    if not name or not path:
        raise argparse.ArgumentTypeError(f"--set {text!r}: expected NAME=DIR[:probe,...]")
    return name, pathlib.Path(path), only.split(",") if only else None


def combine(sets, out):
    loaded, names, sources, ref, parts = [], [], [], None, []
    for name, path, only in sets:
        meta = json.loads((path / "meta.json").read_text())
        probes = np.load(path / "probes.npy", mmap_mode="r")
        shape = (len(meta["layers"]), len(meta["parts"]), probes.shape[-1])
        if probes.shape != (len(meta["probes"]), *shape):
            raise ValueError(f"{path}: probes.npy shape {probes.shape} does not match meta.json")
        if ref is None:
            ref = {"layers": meta["layers"], "hidden": probes.shape[-1]}
        elif (meta["layers"], probes.shape[-1]) != (ref["layers"], ref["hidden"]):
            raise ValueError(f"{path}: layers or hidden size differ from the first set")
        parts += [q for q in meta["parts"] if q not in parts]
        keep = only or meta["probes"]
        if missing := [p for p in keep if p not in meta["probes"]]:
            raise ValueError(f"{path}: no probes {missing}")
        for p in keep:
            loaded.append((np.asarray(probes[meta["probes"].index(p)], dtype=np.float32), meta["parts"]))
            names.append(f"{name}:{p}")
            sources.append({"probe": f"{name}:{p}", "set": name, "source_probe": p, "dir": str(path),
                            "probes_sha256": sha256(path / "probes.npy"), "meta_sha256": sha256(path / "meta.json")})
    if len(set(names)) != len(names):
        raise ValueError("probe names repeat across sets")
    vecs = np.full((len(loaded), len(ref["layers"]), len(parts), ref["hidden"]), np.nan, dtype=np.float32)
    for i, (v, own) in enumerate(loaded):
        for qi, q in enumerate(own):
            vecs[i, :, parts.index(q)] = v[:, qi]
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "probes.npy", vecs)
    (out / "meta.json").write_text(json.dumps({
        "probes_shape": "(probe, layer, part, hidden)", "probes": names, "layers": ref["layers"],
        "parts": parts, "sets": sorted({s["set"] for s in sources}), "sources": sources}, indent=2) + "\n")
    return names


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--set", type=parse_set, action="append", required=True, dest="sets")
    args = p.parse_args(argv)
    names = combine(args.sets, args.out)
    print(f"{len(names)} probes in {args.out}: {', '.join(names)}")


if __name__ == "__main__":
    main()
