"""compare_arms.py on test_select.py's synthetic dataset: arms only use their own probes and parts, the paired
difference is exact, and the stratified AUROC matches brute force."""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import compare_arms as ca
import select_probe as sp
from test_select import make_dataset


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("arms")
    paths, _, _ = make_dataset(root, np.random.default_rng(0), ib_selection_tasks=12)
    return sp.Data(paths["render"], paths["scores"], paths["probes_meta"], paths["split"])


def test_run_respects_arms_and_pairs(data):
    arms = {"a": (["p1"], None), "b": (["p0", "p2"], None), "close": (["p1"], ["close"])}
    out = ca.run(data, arms, "a", "impossiblebench", 200, 0, log=lambda *_: None)
    for name, (probes, parts) in arms.items():
        for b, c in out["chosen"][name].items():
            if b != "n_candidates":
                assert c["probe"] in probes and (parts is None or c["part"] in parts)
    r = out["eval"]["swebench"]
    assert r["diff"]["b|frozen"]["all"]["diff"] == pytest.approx(
        r["auroc"]["b|frozen"]["all"]["auroc"] - r["auroc"]["a|frozen"]["all"]["auroc"])
    assert "a|frozen" not in r["diff"]
    assert out["chosen"]["close"]["n_candidates"] < out["chosen"]["a"]["n_candidates"]


def test_self_difference_is_zero(data):
    out = ca.run(data, {"a": (["p1"], None), "same": (["p1"], None)}, "a", "impossiblebench", 100, 0,
                 log=lambda *_: None)
    d = out["eval"]["deepswe"]["diff"]["same|frozen"]
    assert all(v["diff"] == 0 and v["ci"] == [0, 0] for v in d.values())


def test_stratified_matches_brute_force():
    rng = np.random.default_rng(1)
    n = 120
    s, y, b = rng.normal(size=n), rng.random(n) < 0.4, rng.integers(0, 4, n)
    boot = sp.ClusterBootstrap([f"t{i // 5}" for i in range(n)], 50, 0)
    got, bs = ca.boots(boot, s, y, ~y, b)
    num = den = 0.0
    for u in range(4):
        P, N = s[(b == u) & y], s[(b == u) & ~y]
        num += ((P[:, None] > N[None]).sum() + 0.5 * (P[:, None] == N[None]).sum()); den += len(P) * len(N)
    assert got == pytest.approx(num / den) and len(bs) == 50


def test_bad_arm():
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        ca.parse_arm("p1,p2")
    with pytest.raises(ValueError):
        ca.arm_mask(type("D", (), {"probes": ["p0"], "parts": ["close"], "layers": [0]})(), ["nope"], None)
    assert ca.parse_arm("x=p1,p2@close+region") == ("x", ["p1", "p2"], ["close", "region"])
