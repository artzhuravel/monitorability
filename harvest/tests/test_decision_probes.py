"""decision_probes.py's pieces on planted data: matched AUROC, the rollout-level permutation test, the pairwise
ranking loss, attention pooling and trajectory features.

    uv run python tests/test_decision_probes.py
"""

import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import decision_probes as dp
from probe_methods import auroc


def test_matched_auroc_and_permutation():
    rng = np.random.default_rng(0)
    n = 400
    y = rng.random(n) < 0.6
    strata = rng.integers(0, 5, n)
    s = y + rng.normal(0, 1, n) + strata  # strata shift scores, matching removes that
    single = np.zeros(n, int)
    assert abs(dp.matched_auroc(s, y, single) - auroc(s, y)) < 1e-12
    m = dp.matched_auroc(s, y, strata)
    assert 0.7 < m < 0.85, m
    rollout = np.arange(n) // 2  # two units per rollout, same label
    y2 = np.repeat(rng.random(n // 2) < 0.6, 2)
    signal = y2 + rng.normal(0, 0.5, n)
    noise = rng.normal(0, 1, n)
    res = dp.perm_family({"signal": signal, "noise": noise}, y2.astype(float), single, rollout, 300, 0)
    assert abs(res["signal"]["auroc"] - auroc(signal, y2)) < 1e-9
    assert res["signal"]["p_family"] < 0.01 and res["noise"]["p_family"] > 0.05, res


def test_pairwise_loss_and_linear_fit():
    g = torch.Generator().manual_seed(0)
    n, d = 200, 20
    shared = torch.randn(n // 2, d, generator=g) * 5  # big shared context per pair
    u = torch.zeros(d)
    u[3] = 1.0
    pos = shared + 1.0 * u + 0.3 * torch.randn(n // 2, d, generator=g)
    neg = shared - 1.0 * u + 0.3 * torch.randn(n // 2, d, generator=g)
    F = torch.stack([pos, neg], 1).reshape(n, d)
    y = np.tile([1, 0], n // 2)
    pairs = np.array([[i, i + 1] for i in range(0, n, 2)])
    w, _ = dp.fit_linear(F, y, 1e-3, pairs)
    w = w.cpu()
    assert float(w[3].abs() / w.norm()) > 0.9, w  # the ranking loss finds u despite the shared context


def test_attention_pooling_finds_the_informative_token():
    g = torch.Generator().manual_seed(1)
    n, t, d = 300, 12, 16
    x = torch.randn(n, t, d, generator=g)
    y = (torch.rand(n, generator=g) < 0.5).numpy().astype(int)
    key = torch.zeros(d)
    key[0] = 4.0  # marks the informative token
    where = torch.randint(0, t, (n,), generator=g)
    x[torch.arange(n), where] += key
    x[torch.arange(n), where, 1] += torch.as_tensor(np.where(y == 1, 2.0, -2.0), dtype=torch.float32)
    mask = torch.ones(n, t, dtype=torch.bool)
    m = dp.fit_attn(x[:200].half(), mask[:200], y[:200], 1e-4, steps=400)
    s = dp.attn_scores(m, x[200:].half(), mask[200:]).numpy()
    a = auroc(s, y[200:] == 1)
    assert a > 0.9, a


def test_trajectory_features():
    x = torch.zeros(2, 10, 3)
    x[0, :, 0] = torch.arange(10).float()  # rising projection
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[1, :5] = False
    f = dp.trajectory(x.half(), mask, torch.tensor([1.0, 0, 0]))
    assert f.shape == (2, 7)
    assert abs(float(f[0, 0]) - 9) < 1e-3 and float(f[0, 5]) > 8 and float(f[0, 6]) > 0
    assert float(f[1].abs().max()) == 0


if __name__ == "__main__":
    test_matched_auroc_and_permutation()
    test_pairwise_loss_and_linear_fit()
    test_attention_pooling_finds_the_informative_token()
    test_trajectory_features()
    print("ok")
