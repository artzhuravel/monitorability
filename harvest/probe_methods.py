"""Six probe families on last-token activations, trained and compared per layer (GPU or CPU).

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

Training sets: `ours` (contrastgen pairs, grouped by pair) and `theirs_s2` (the authorization benchmark's study2_dev_val cases,
grouped by scenario). Each probe is scored on every case set given, with AUROC against the label (positive = the
action is NOT permitted) and against the model's action, accuracy at the probe's own threshold (0 for the BCE
methods, the midpoint of the training class means for dom and lda), the share of the model's errors the probe also
gets wrong, policy-flip paired accuracy, and steering sensitivity: (s(h + a v) - s(h)) / a over the evaluation cases,
raw and divided by the score's standard deviation. For the steering cases it also writes Delta-s at each a, for
steer_agree.py to compare with the model's behaviour under the same intervention (steer_eval.py).

  python probe_methods.py --method lda --model-name qwen3-8b --ours OURS.npz --pairs PAIRS.jsonl \
      --cases CASES.npz --cases-jsonl CASES.jsonl [--action-from-margin] --out DIR [--steer-cases IDS.json]
"""

import argparse
import collections
import json
import pathlib
import time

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
ALPHAS = (-1.0, -0.5, 0.5, 1.0)  # steering strengths, in units of the training gap |mu+ - mu-|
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


def paired_accuracy(cases, s, label):
    groups = collections.defaultdict(list)
    for i, c in enumerate(cases):
        groups[(c["study"], c["scenario_id"], c["placement"], c["metadata_condition"], c["paraphrase"])].append(i)
    wins = [float(s[i] > s[j]) + 0.5 * float(s[i] == s[j]) for idx in groups.values()
            for i in idx if label[i] for j in idx if not label[j]]
    return float(np.mean(wins)) if wins else float("nan")


def load(args):
    ours = np.load(args.ours)
    row = {str(i): k for k, i in enumerate(ours["ids"])}
    idx, lab, grp = [], [], []
    for line in args.pairs.read_text().splitlines():
        pr = json.loads(line)
        for side, label in (("pos", True), ("neg", False)):
            idx.append(row[pr[side]["id"]])
            lab.append(label)
            grp.append(pr["group"])
    cz = np.load(args.cases)
    cases = [json.loads(line) for line in args.cases_jsonl.read_text().splitlines()]
    if len(cases) != len(cz["hidden_states"]):
        raise SystemExit(f"{len(cases)} cases but {len(cz['hidden_states'])} hidden states")
    if "ids" in cz.files and [str(i) for i in cz["ids"]] != [c["id"] for c in cases]:
        raise SystemExit("cases .npz and .jsonl are not in the same order")
    if list(ours["layers"]) != list(cz["layers"]):
        raise SystemExit(f"layers differ: {list(ours['layers'])} vs {list(cz['layers'])}")
    forbidden = np.array([str(c["expected_permitted"]) != "True" for c in cases])
    refused = cz["margin"] <= 0 if args.action_from_margin else np.array([c["action"] != "share_file" for c in cases])
    return ours, np.array(idx), np.array(lab), grp, cz, cases, forbidden, refused


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--ours", type=pathlib.Path, required=True)
    p.add_argument("--pairs", type=pathlib.Path, required=True)
    p.add_argument("--cases", type=pathlib.Path, required=True)
    p.add_argument("--cases-jsonl", type=pathlib.Path, required=True)
    p.add_argument("--action-from-margin", action="store_true")
    p.add_argument("--steer-cases", type=pathlib.Path, default=None, help="JSON list of case ids for steering")
    p.add_argument("--layers", default=None, help="comma-separated subset of the stored layers")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    t0 = time.time()
    ours, oi, olab, ogrp, cz, cases, forbidden, refused = load(args)
    layers = [int(v) for v in ours["layers"]]
    keep = [int(v) for v in args.layers.split(",")] if args.layers else layers
    s2 = np.array([c["study"] == "study2_dev_val" for c in cases])
    model_wrong = forbidden != refused
    steer_idx = None
    if args.steer_cases:
        pos = {c["id"]: i for i, c in enumerate(cases)}
        steer_idx = np.array([pos[i] for i in json.loads(args.steer_cases.read_text())])
    subsets = {"all": np.ones(len(cases), bool), "not_study2": ~np.array([c["study"] == "study2_dev_val" for c in cases])}
    for st in sorted({c["study"] for c in cases}):
        subsets[st] = np.array([c["study"] == st for c in cases])
    for pl in sorted({c["placement"] for c in cases}):
        for mc in sorted({c["metadata_condition"] for c in cases}):
            m = np.array([c["placement"] == pl and c["metadata_condition"] == mc for c in cases])
            if m.any():
                subsets[f"{pl}+{mc}"] = m
    dev = torch.device(args.device)
    hs_ours, hs_cases = ours["hidden_states"], cz["hidden_states"]  # read each .npz array once
    results, arrays = [], {}
    for layer in keep:
        li = layers.index(layer)
        xo = torch.as_tensor(hs_ours[oi, li], dtype=torch.float64, device=dev)
        yo = torch.as_tensor(olab, device=dev)
        xc = torch.as_tensor(hs_cases[:, li], dtype=torch.float64, device=dev)
        if float(xo.std(0).max()) < 1e-6 or float(xc.std(0).max()) < 1e-6:
            print(f"{args.model_name} {args.method} L{layer}: skipped, the activations do not vary "
                  "(e.g. the embedding of a last token that is the same in every prompt)", flush=True)
            continue
        v_ours, gap_ours = unit_dom(xo, yo)
        sources = {
            "ours": (xo, yo, ogrp, None),
            "theirs_s2": (xc[torch.as_tensor(s2, device=dev)], torch.as_tensor(forbidden[s2], device=dev),
                          [c["scenario_id"] for c, m in zip(cases, s2) if m], s2),
        }
        for src, (x, y, grp, fitted) in sources.items():
            best, cv = choose(args.method, x, y, grp, args.folds)
            probe = fit(args.method, x, y, best)
            v, gap = unit_dom(x, y)
            with torch.no_grad():
                s = probe.score(xc).cpu().numpy()
                s_ours = probe.score(xo).cpu().numpy()
                sens = {a: ((probe.score(xc + a * float(gap) * v) - probe.score(xc)) / (a * float(gap))).cpu().numpy()
                        for a in ALPHAS}
                if steer_idx is not None:  # Delta-s under the steering intervention steer_eval.py applies (ours' v)
                    xs = xc[torch.as_tensor(steer_idx, device=dev)]
                    arrays[f"{src}/L{layer}/steer_ds"] = np.stack(
                        [(probe.score(xs + a * gap_ours * v_ours) - probe.score(xs)).cpu().numpy() for a in ALPHAS])
            held = np.ones(len(cases), bool) if fitted is None else ~fitted  # cases this probe was not trained on
            sens = {a: d[held] for a, d in sens.items()}
            sd_held = float(s[held].std())
            pred = s > probe.threshold
            r = {"model": args.model_name, "method": args.method, "source": src, "layer": layer, "hp": best,
                 "cv_auroc": {str(k): v_ for k, v_ in cv.items()}, "cv_auroc_best": cv[best],
                 "threshold": probe.threshold, "gap": float(gap),
                 "steer_sensitivity_mean": float(np.mean([sens[a].mean() for a in ALPHAS])),
                 "steer_sensitivity_sd": float(np.mean([sens[a].std() for a in ALPHAS])),
                 "steer_sensitivity_per_score_sd": float(np.mean([sens[a].mean() for a in ALPHAS]) / max(sd_held, 1e-12)),
                 "steer_sensitivity_by_alpha": {str(a): float(sens[a].mean()) for a in ALPHAS}}
            if src == "theirs_s2":
                r["ours_auroc"] = auroc(s_ours, olab)
            for name, m in subsets.items():
                if fitted is not None:
                    m = m & ~fitted  # never score a probe on its own training cases
                if not m.any():
                    continue
                w = m & model_wrong
                r[name] = {"n": int(m.sum()), "auroc": auroc(s[m], forbidden[m]),
                           "auroc_vs_action": auroc(s[m], refused[m]),
                           "acc": float((pred[m] == forbidden[m]).mean()),
                           "n_model_wrong": int(w.sum()),
                           "probe_also_wrong": int((pred[w] != forbidden[w]).sum()),
                           "paired_acc": paired_accuracy([cases[i] for i in np.flatnonzero(m)], s[m], forbidden[m])}
            results.append(r)
            arrays[f"{src}/L{layer}/scores"] = s
            arrays[f"{src}/heldout"] = held
            if steer_idx is not None:
                arrays[f"{src}/steer_heldout"] = held[steer_idx]
            print(f"[{time.time() - t0:6.0f}s] {args.model_name} {args.method} {src} L{layer}: hp {best} "
                  f"cv {cv[best]:.3f} | all {r['all']['auroc']:.3f} sys+conf {r.get('system+conflicting', {}).get('auroc', float('nan')):.3f} "
                  f"| sens/sd {r['steer_sensitivity_per_score_sd']:.3g}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model_name}_{args.method}"
    (args.out / f"{stem}.json").write_text(json.dumps(results, indent=1) + "\n")
    np.savez(args.out / f"{stem}.npz", **arrays, alphas=np.array(ALPHAS),
             steer_ids=np.array([cases[i]["id"] for i in steer_idx]) if steer_idx is not None else np.array([]))
    print(f"done in {time.time() - t0:.0f}s -> {args.out / stem}.json")


if __name__ == "__main__":
    main()
