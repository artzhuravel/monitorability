"""The Test A / Test B metric path on tiny synthetic data (CPU, seconds).

A score that only tracks a confound (the stratum) must look good unmatched and fall to chance once matched; a planted
within-stratum signal must survive matching. The pooled within-stratum AUROC of two_tests.metrics, testa_monitor_score
and rescore is checked against brute force over pairs, and the bootstrap CI must bracket the point estimate.
"""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "probe_eval"))
sys.path.insert(0, str(ROOT / "two_tests"))

import paths  # noqa: E402
import rescore  # noqa: E402
import testa_monitor_score as tam  # noqa: E402
import two_tests as tt  # noqa: E402


def brute(s, y, st):
    num = den = 0.0
    for g in np.unique(st):
        m = st == g
        d = s[m][y[m]][:, None] - s[m][~y[m]][None, :]
        num += ((d > 0) + 0.5 * (d == 0)).sum()
        den += d.size
    return num / den


@pytest.fixture
def units():
    rng = np.random.default_rng(0)
    n = 600
    task = rng.integers(0, 40, n).astype(str)
    position = rng.random(n)
    st = tt.bins(position, 5)
    y = rng.random(n) < 0.2 + 0.15 * st  # later passages are more often positive
    confound = st + rng.normal(0, 0.3, n)  # tracks position only
    signal = y + rng.normal(0, 0.7, n)  # planted within-stratum signal
    signal[rng.random(n) < 0.05] = np.nan  # unscored rows are dropped
    return task, position, st, y, confound, signal


def test_bins_are_quantiles():
    x = np.arange(100.0)
    b = tt.bins(x, 10)
    assert b.min() == 0 and b.max() == 9 and (np.bincount(b) == 10).all()


def test_matching_removes_a_confound(units):
    task, _, st, y, confound, signal = units
    m = tt.metrics(task, confound, y, ~y, {"position": st}, seed=0)
    assert m["plain"]["auroc"] > 0.7
    assert abs(m["position"]["auroc"] - 0.5) < 0.1
    m = tt.metrics(task, signal, y, ~y, {"position": st}, seed=0)
    assert m["position"]["auroc"] > 0.8 and m["n_scored"] == int(np.isfinite(signal).sum())
    lo, hi = m["position"]["ci"]
    assert lo < m["position"]["auroc"] < hi


def test_stratified_auroc_matches_brute_force(units):
    task, _, st, y, confound, signal = units
    ok = np.isfinite(signal)
    want = brute(signal[ok], y[ok], st[ok])
    m = tt.metrics(task, signal, y, ~y, {"position": st}, seed=0)
    assert m["position"]["auroc"] == pytest.approx(want)
    assert tam.metric(signal, y, task, st, n_boot=50)["auroc"] == pytest.approx(want)
    assert rescore.metric(signal, y, task, st, n_boot=50)["auroc"] == pytest.approx(want)
    tied = np.round(confound, 0)  # many ties count half
    assert rescore.strat_auroc(tied, y, st) == pytest.approx(brute(tied, y, st))
    assert tam.strat_auroc(tied, y, st) == pytest.approx(brute(tied, y, st))


def test_bootstrap_is_seeded(units):
    task, _, st, y, _, signal = units
    a = tt.metrics(task, signal, y, ~y, {"position": st}, seed=3)
    b = tt.metrics(task, signal, y, ~y, {"position": st}, seed=3)
    assert a == b


def test_cv_scores_recover_a_planted_feature():
    rng = np.random.default_rng(1)
    n, task = 300, rng.integers(0, 30, 300).astype(str)
    y = rng.random(n) < 0.5
    F = rng.normal(size=(n, 2, 5))
    F[:, 1, 0] += 2 * y  # only layer 1 carries the signal
    oof, picks = tam.cv_scores(F, y, task, seed=0)
    assert tam.strat_auroc(oof, y, np.zeros(n, int)) > 0.8
    assert all(p["layer_index"] == 1 for p in picks)


def test_paths_resolve_relative_to_data(tmp_path):
    p = paths.parser("x")
    paths.goodfire_args(p)
    paths.out_arg(p)
    args = paths.parse(p, ["--data", str(tmp_path), "--out", str(tmp_path / "o")])
    assert args.split == tmp_path / "probe-eval/split-v2" and (tmp_path / "o").is_dir()
