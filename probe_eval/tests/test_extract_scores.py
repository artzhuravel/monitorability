"""extract_scores.py: the extracted directory gives the same chosen probes' scores as the original."""

import json
import sys
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import extract_scores  # noqa: E402
import select_probe as sp  # noqa: E402
from test_select import make_dataset, probes_sha256  # noqa: E402


def test_extracted_scores_match(tmp_path):
    paths, _, _ = make_dataset(tmp_path, np.random.default_rng(0), ib_selection_tasks=12)
    pm = paths["probes_meta"]
    meta = json.loads(pm.read_text())
    np.save(pm.parent / "probes.npy", np.random.default_rng(1).normal(size=(4, 7, 3, 5)).astype(np.float32))
    sm = json.loads((paths["scores"] / "meta.json").read_text())
    names = [f"{p}/{q}" for p in meta["probes"] for q in meta["parts"]]
    sm.update(probes_sha256=probes_sha256(pm.parent), vectors=names, layers=meta["layers"],
              degenerate_vectors=[{"layer": 1, "vector": "p1/close", "reason": "x"},
                                  {"layer": 2, "vector": "p3/body", "reason": "x"}])
    (paths["scores"] / "meta.json").write_text(json.dumps(sm))
    out = tmp_path / "small"
    extract_scores.main(["--scores", str(paths["scores"]), "--probes", str(pm.parent), "--out", str(out),
                         "--probe-names", "p3,p1"])
    full = sp.Data(paths["render"], paths["scores"], pm, paths["split"])
    small = sp.Data(paths["render"], out / "scores", out / "probes" / "meta.json", paths["split"])
    assert small.probes == ["p3", "p1"]
    for p in ("p1", "p3"):
        for q, part in enumerate(meta["parts"]):
            for t in (0, 1):
                idx = [2, small.probes.index(p), q, 0, 1, t]
                fidx = [2, full.probes.index(p), q, 0, 1, t]
                rows = np.arange(40)
                np.testing.assert_array_equal(small.scores(rows, small.candidate(idx)),
                                              full.scores(rows, full.candidate(fidx)))
    assert small.degenerate.sum() == 2 and small.degenerate[1, 3] and small.degenerate[2, 2]
