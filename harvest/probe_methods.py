"""Six linear and nonlinear probe families on activations, with grouped cross-validation (GPU or CPU).

Methods (h: activation, y = 1 for the positive class, v: the unit DoM direction of the training data):
  dom          w = mu+ - mu-;                                    s = w.h
  lda          w = (Sigma_W + lam I)^-1 (mu+ - mu-), lam = gamma tr(Sigma_W)/d;   s = w.h
  logreg       BCE(sigma(w.z + b)) + lam |w|^2 with z = (h - c) / r; s = w.z + b
  ortho_linear s = v.h + u.h + b with u.v = 0 (u = P_perp u~ / r_perp, P_perp = I - v v^T), trained by
               BCE(sigma(s / T)) + lam |u~|^2
  ortho_mlp    s = v.h - g(h_perp), g a one-hidden-layer MLP on h_perp = P_perp (h - c) / r_perp, BCE(sigma(s / T))
               + lam |weights|^2
  mlp          s = f(z), a one-hidden-layer MLP on z = (h - c) / r, BCE + lam |weights|^2
c is the training mean; r and r_perp are single scalars (the RMS of the centred training activations, and of their
part orthogonal to v), so every penalty is a plain ridge on h as in the spec, never a per-feature reweighting. T is a
fixed constant, the training standard deviation of v.h: it only puts the loss in sensible units (the spec's
BCE(sigma(s)) depends on the units of h) and keeps s(h + a v) = s(h) + a. It is not learned, which would let T -> 0 on
separable data and train u or g to nothing. Hyperparameters are chosen by grouped K-fold cross-validation on the
training set (out-of-fold AUROC); the probe is then refit on the whole training set.

Used as a library: `decision_probes.py` fits its probe families with `fit` and scores them with `auroc`, and
`tests/test_probe_methods.py` checks each method on planted data.
"""


import numpy as np
import torch

METHODS = ("dom", "lda", "logreg", "ortho_linear", "ortho_mlp", "mlp")
GRID = {
    "dom": [None],
    "lda": [1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4],  # gamma: lam = gamma tr(Sigma_W)/d; the top is near DoM
    "logreg": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],  # L2 weight
    "ortho_linear": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],  # L2 weight on u~
    "ortho_mlp": [1e-3, 1e-2, 1e-1, 1.0],           # L2 weight on the MLP's weights
    "mlp": [1e-3, 1e-2, 1e-1, 1.0],                 # L2 weight on the MLP's weights
}
HIDDEN = 128
EPOCHS = 300
LR = 1e-3


def auroc(scores, labels):
    """Mann-Whitney AUROC with average ranks for ties."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0 or not np.isfinite(scores).all():
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    first = np.r_[True, s[1:] != s[:-1]]
    group = first.cumsum() - 1
    bounds = np.r_[np.flatnonzero(first), len(s)]
    ranks = np.empty(len(s))
    ranks[order] = ((bounds[:-1] + bounds[1:] + 1) / 2.0)[group]
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def unit_dom(x, y):
    """The unit difference-of-means direction and the gap |mu+ - mu-| (float64)."""
    d = x[y].mean(0) - x[~y].mean(0)
    gap = d.norm()
    return d / gap, gap


class Probe:
    """A fitted probe: score(x) and the threshold above which it predicts the positive class."""

    def __init__(self, score, threshold=0.0):
        self.score, self.threshold = score, threshold


def scaler(x):
    """Centre on the training mean and divide by one scalar, the RMS of the centred training activations."""
    c = x.mean(0)
    r = max(float((x - c).pow(2).mean().sqrt()), 1e-12)
    return lambda h: (h - c) / r


def fit_bce(params, logit, n_steps, l2=None, optimizer="lbfgs"):
    """Minimise logit() (the mean BCE, closing over params) plus l2() by L-BFGS or full-batch Adam."""
    if optimizer == "lbfgs":
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=n_steps, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = logit() + (l2() if l2 else 0.0)
            loss.backward()
            return loss
        opt.step(closure)
    else:
        opt = torch.optim.Adam(params, lr=LR)
        for _ in range(n_steps):
            opt.zero_grad()
            loss = logit() + (l2() if l2 else 0.0)
            loss.backward()
            opt.step()


def bce(logits, y):
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, y)


def weight_l2(net):
    return sum((m.weight ** 2).sum() for m in net if isinstance(m, torch.nn.Linear))


def mlp(d_in, seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(d_in, HIDDEN), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                               torch.nn.Linear(HIDDEN, 1))


def fit(method, x, y, hp, seed=0):
    """Fit one probe on x (n, d) float64 and boolean y. Returns a Probe whose score works on float64 tensors."""
    dev = x.device
    yf = y.double()
    if method == "dom":
        w = x[y].mean(0) - x[~y].mean(0)
        s = x @ w
        return Probe(lambda h: h @ w, float((s[y].mean() + s[~y].mean()) / 2))
    if method == "lda":
        m = x[y].mean(0) - x[~y].mean(0)
        z = torch.cat([x[y] - x[y].mean(0), x[~y] - x[~y].mean(0)]) / len(x) ** 0.5  # Sigma_W = z^T z
        lam = hp * float((z * z).sum()) / x.shape[1]
        # Woodbury: (z^T z + lam I)^-1 m = (m - z^T (lam I + z z^T)^-1 z m) / lam
        k = z @ z.T + lam * torch.eye(len(z), dtype=x.dtype, device=dev)
        w = (m - z.T @ torch.linalg.solve(k, z @ m)) / lam
        s = x @ w
        return Probe(lambda h: h @ w, float((s[y].mean() + s[~y].mean()) / 2))
    if method == "logreg":
        std = scaler(x)
        z = std(x).float()
        w = torch.zeros(x.shape[1], device=dev, requires_grad=True)
        b = torch.zeros((), device=dev, requires_grad=True)
        fit_bce([w, b], lambda: bce(z @ w + b, yf.float()), 200, l2=lambda: hp * (w * w).sum())
        w, b = w.detach(), b.detach()
        return Probe(lambda h: (std(h).float() @ w + b).double())
    v, _ = unit_dom(x, y)
    c = x.mean(0)
    perp = lambda h: (h - c) - ((h - c) @ v)[:, None] * v[None]  # P_perp (h - c)
    if method in ("ortho_linear", "ortho_mlp"):
        r_perp = float(perp(x).pow(2).mean().sqrt())
        zp = lambda h: (perp(h) / r_perp).float()  # h_perp, divided by one scalar
        proj = lambda h: ((h - c) @ v).float()  # v.h up to a constant
        temp = float(proj(x).std())  # fixed loss temperature T
        if method == "ortho_linear":
            u = torch.zeros(x.shape[1], device=dev, requires_grad=True)
            b = torch.zeros((), device=dev, requires_grad=True)
            zx, px = zp(x), proj(x)
            fit_bce([u, b], lambda: bce((px + zx @ u + b) / temp, yf.float()), 200,
                    l2=lambda: hp * (u * u).sum())
            u, b = u.detach(), b.detach()
            return Probe(lambda h: (proj(h) + zp(h) @ u + b).double())
        g = mlp(x.shape[1], seed).to(dev)
        with torch.no_grad():  # start g at zero
            g[-1].weight.mul_(0.01)
            g[-1].bias.zero_()
        zx, px = zp(x), proj(x)
        g.train()  # g's output is in units of T, the projection's spread, so it can reach that scale
        fit_bce(list(g.parameters()), lambda: bce((px - temp * g(zx)[:, 0]) / temp, yf.float()), EPOCHS,
                l2=lambda: hp * weight_l2(g), optimizer="adam")
        g.eval()
        return Probe(lambda h: (proj(h) - temp * g(zp(h))[:, 0].detach()).double())
    if method == "mlp":
        std = scaler(x)
        f = mlp(x.shape[1], seed).to(dev)
        zx = std(x).float()
        f.train()
        fit_bce(list(f.parameters()), lambda: bce(f(zx)[:, 0], yf.float()), EPOCHS, l2=lambda: hp * weight_l2(f),
                optimizer="adam")
        f.eval()
        return Probe(lambda h: f(std(h).float())[:, 0].detach().double())
    raise ValueError(method)


def folds(groups, k, seed=0):
    """Fold index per example: whole groups are kept together."""
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    of = {g: i % k for i, g in enumerate(uniq)}
    return np.array([of[g] for g in groups])


def choose(method, x, y, groups, k):
    """The hyperparameter with the best out-of-fold AUROC, and that AUROC for each value."""
    fold = folds(groups, k)
    res = {}
    for hp in GRID[method]:
        oof = np.zeros(len(x))
        for f in range(k):
            tr, te = fold != f, fold == f
            ti, ei = torch.as_tensor(np.flatnonzero(tr)), torch.as_tensor(np.flatnonzero(te))
            pr = fit(method, x[ti], y[ti], hp)
            with torch.no_grad():
                oof[te] = pr.score(x[ei]).cpu().numpy()
        res[hp] = auroc(oof, y.cpu().numpy())
    best = max(res, key=lambda h: -1 if np.isnan(res[h]) else res[h])
    return best, res
