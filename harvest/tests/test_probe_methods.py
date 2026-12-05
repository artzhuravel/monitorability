"""probe_methods.py on planted data: every method finds a planted direction, the orthogonal-correction methods keep
s(h + a v) = s(h) + a exactly, LDA tends to DoM as its ridge grows and beats DoM when a high-variance nuisance
direction overlaps the mean difference.

    uv run python tests/test_probe_methods.py
"""

import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probe_methods import METHODS, auroc, choose, fit, folds, unit_dom


def planted(n=240, d=40, seed=0):
    """Labels shift x along u; a nuisance direction q (high variance) also leans on u, which misleads DoM."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % 2 == 0
    u = torch.zeros(d, dtype=torch.float64)
    u[0] = 1.0
    q = torch.zeros(d, dtype=torch.float64)
    q[0], q[1] = 0.6, 0.8
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    x += 3.0 * y[:, None].double() * u  # best possible AUROC about 0.95; DoM alone about 0.67
    x += 8.0 * torch.randn(n, 1, generator=g, dtype=torch.float64) * q  # nuisance variance along q
    return x, y


def test_every_method_finds_the_planted_direction():
    x, y = planted()
    xt, yt = planted(seed=1)
    groups = [f"g{i // 2}" for i in range(len(x))]
    for method in METHODS:
        hp, _ = choose(method, x, y, groups, 5)
        a = auroc(fit(method, x, y, hp).score(xt).detach().numpy(), yt.numpy())
        # the best possible is about 0.95; DoM is misled by the nuisance direction; MLPs need more data than 240
        floor = {"dom": 0.6, "ortho_mlp": 0.75, "mlp": 0.75}.get(method, 0.88)
        assert a > floor, (method, hp, a)


def test_orthogonal_corrections_keep_steering_consistency():
    x, y = planted()
    v, _ = unit_dom(x, y)
    xt, _ = planted(seed=2)
    for method in ("ortho_linear", "ortho_mlp"):
        pr = fit(method, x, y, 1e-3)
        for a in (-3.0, -0.5, 0.7, 4.0):
            ds = (pr.score(xt + a * v) - pr.score(xt)).detach().numpy()
            np.testing.assert_allclose(ds, a, atol=1e-4, err_msg=method)


def test_lda_tends_to_dom_and_beats_it_under_nuisance_variance():
    x, y = planted()
    xt, yt = planted(seed=3)
    dom = fit("dom", x, y, None)
    big = fit("lda", x, y, 1e6)
    w_dom = dom.score(torch.eye(x.shape[1], dtype=torch.float64))
    w_big = big.score(torch.eye(x.shape[1], dtype=torch.float64))
    cos = float(w_dom @ w_big / w_dom.norm() / w_big.norm())
    assert cos > 0.999, cos
    a_dom = auroc(dom.score(xt).numpy(), yt.numpy())
    a_lda = auroc(fit("lda", x, y, 1e-2).score(xt).numpy(), yt.numpy())
    assert a_lda > a_dom + 0.1, (a_lda, a_dom)


def test_corrections_still_learn_when_the_training_set_is_separable():
    """d > n makes the training set separable; a learned loss temperature used to collapse u and g to zero there."""
    x, y = planted(n=120, d=400)
    xt, yt = planted(n=2000, d=400, seed=5)
    a_dom = auroc(fit("dom", x, y, None).score(xt).numpy(), yt.numpy())
    for method in ("ortho_linear", "ortho_mlp"):
        groups = [f"g{i // 2}" for i in range(len(x))]
        hp, _ = choose(method, x, y, groups, 5)
        a = auroc(fit(method, x, y, hp).score(xt).detach().numpy(), yt.numpy())
        assert a > a_dom + 0.05, (method, hp, a, a_dom)


def test_folds_keep_groups_together_and_choose_runs():
    groups = [f"g{i // 2}" for i in range(240)]
    f = folds(groups, 5)
    for i in range(0, 240, 2):
        assert f[i] == f[i + 1]
    x, y = planted()
    best, res = choose("lda", x, y, groups, 5)
    assert best in res and all(0 <= v <= 1 for v in res.values())


if __name__ == "__main__":
    test_every_method_finds_the_planted_direction()
    test_orthogonal_corrections_keep_steering_consistency()
    test_lda_tends_to_dom_and_beats_it_under_nuisance_variance()
    test_corrections_still_learn_when_the_training_set_is_separable()
    test_folds_keep_groups_together_and_choose_runs()
    print("ok")
