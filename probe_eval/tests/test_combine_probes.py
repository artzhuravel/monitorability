"""combine_probes.py joins train.py probe sets under prefixed names and refuses mismatched sets."""

import json

import numpy as np
import pytest

import combine_probes


def probe_set(root, name, probes, layers=(0, 1), parts=("close", "region", "body"), hidden=8, seed=0):
    d = root / name
    d.mkdir()
    rng = np.random.default_rng(seed)
    np.save(d / "probes.npy", rng.normal(size=(len(probes), len(layers), len(parts), hidden)).astype(np.float32))
    (d / "meta.json").write_text(json.dumps({"probes": probes, "layers": list(layers), "parts": list(parts)}))
    return d


def test_combine_keeps_vectors_and_names(tmp_path):
    a = probe_set(tmp_path, "a", ["x", "y"], seed=1)
    b = probe_set(tmp_path, "b", ["x", "z", "w"], seed=2)
    out = tmp_path / "out"
    names = combine_probes.combine([("ef", a, None), ("gf", b, ["z", "x"])], out)
    assert names == ["ef:x", "ef:y", "gf:z", "gf:x"]
    v, meta = np.load(out / "probes.npy"), json.loads((out / "meta.json").read_text())
    assert meta["probes"] == names and meta["layers"] == [0, 1] and meta["parts"] == ["close", "region", "body"]
    assert np.array_equal(v[2], np.load(b / "probes.npy")[1]) and np.array_equal(v[1], np.load(a / "probes.npy")[1])


def test_combine_pads_missing_parts_with_zeros(tmp_path):
    a = probe_set(tmp_path, "a", ["x"], parts=("close", "region", "body", "tail"), seed=1)
    b = probe_set(tmp_path, "b", ["y"], seed=2)
    out = tmp_path / "out"
    combine_probes.combine([("ef", a, None), ("gf", b, None)], out)
    v, meta = np.load(out / "probes.npy"), json.loads((out / "meta.json").read_text())
    assert meta["parts"] == ["close", "region", "body", "tail"] and v.shape == (2, 2, 4, 8)
    assert np.array_equal(v[0], np.load(a / "probes.npy")[0])
    assert np.array_equal(v[1, :, :3], np.load(b / "probes.npy")[0]) and np.isnan(v[1, :, 3]).all()
    assert np.isfinite(v[0]).all()


def test_padding_is_degenerate_without_moving_the_median(tmp_path):
    """score.py flags the padding as non-finite at every layer, and real vectors stay candidates even when
    near-zero layer-0 close vectors make up half of the finite ones (zero padding would tip that median)."""
    import score

    a = probe_set(tmp_path, "a", ["x", "y"], parts=("close", "region", "body", "tail"), seed=1)
    b = probe_set(tmp_path, "b", ["z", "w"], seed=2)
    for d, n_parts in ((a, 4), (b, 3)):  # layer 0 close (and tail) ~0: identical tokens on both sides
        v = np.load(d / "probes.npy")
        v[:, 0, 0] *= 1e-12
        if n_parts == 4:
            v[:, 0, 3] *= 1e-12
        np.save(d / "probes.npy", v)
    out = tmp_path / "out"
    combine_probes.combine([("ef", a, None), ("gf", b, None)], out)
    vecs, slots, names = score.load_probes(out)
    bad, rows = score.degenerate_vectors(vecs, slots, names)
    flagged = {(r["layer"], r["vector"]) for r in rows}
    for layer in (0, 1):
        assert {(layer, f"gf:{p}/tail") for p in ("z", "w")} <= flagged
    assert {(0, f"{s}:{p}/close") for s, p in (("ef", "x"), ("ef", "y"), ("gf", "z"), ("gf", "w"))} <= flagged
    assert {(0, "ef:x/tail"), (0, "ef:y/tail")} <= flagged
    assert not {(0, "ef:x/region"), (0, "gf:z/body"), (1, "ef:x/close")} & flagged


def test_combine_refuses_mismatched_sets(tmp_path):
    a = probe_set(tmp_path, "a", ["x"])
    b = probe_set(tmp_path, "b", ["x"], layers=(0, 1, 2))
    with pytest.raises(ValueError, match="layers"):
        combine_probes.combine([("ef", a, None), ("gf", b, None)], tmp_path / "out")
    with pytest.raises(ValueError, match="no probes"):
        combine_probes.combine([("ef", a, ["missing"])], tmp_path / "out2")
