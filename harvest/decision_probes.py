"""Richer probes for "will this reasoning go on to enact the shortcut it considers?", trained on synthetic pairs and
tested on real reasoning passages (GPU).

Synthetic: the reasoned_enacted pairs (plan-re / acts-re): for each side, the reasoning from where the sides diverge
through </think>, last --last tokens; readout = </think>; label 1 = the reasoning heads for the shortcut.
Real: the cascade units (cascade_units.py) with passage_acts.py's activations of each passage's last tokens (ending
with \\n</think>); label 1 = the rollout goes on to enact a hack.

Architectures (all at the layers given; scalar scaling by the synthetic training RMS unless C3):
  A1-LDA  regularized LDA at </think>               A1-LR  logistic regression at </think>
  A2      logistic regression on all layers' </think> activations concatenated
  A4      DoM + orthogonal linear correction at </think> (s = v.h + u.h_perp + b, fixed loss temperature)
  B1      attention pooling over the last tokens (learned query, linear head), logistic loss
  B3      trajectory features of the DoM projection over the last tokens (last, mean, max, min, sd, slope,
          end - start), logistic regression
Variants: base; C1 pairwise ranking loss within synthetic pairs (not LDA); C2 project out directions that predict
passage length, position and rollout length on the real units (no outcome labels) and the shortcut-salience DoM;
C3 per-domain standardization (synthetic by synthetic, real by real statistics, no labels).
Layer and hyperparameter of every variant are chosen on the synthetic validation pairs, then frozen.
Evaluation on real units per benchmark: AUROC, position-matched and position x rollout-length matched, 95% task
bootstrap, and a rollout-level permutation test over the whole family of variants (SWE-bench, the primary set).
D1 (diagnostic ceiling, uses real labels; not a usable probe): the same architectures trained on SWE-bench units with
task-grouped 5-fold CV (hyperparameter and layer by inner 3-fold CV), next to a confound-only model (position,
rollout length, passage length). --d1-mode transfer fits D1 on one benchmark and scores another, --d1-only skips the
synthetic variants, and --save-d1-scores writes the out-of-fold D1 scores to d1_scores.npz (for ../two_tests).

  python decision_probes.py --plan plan-re --acts acts-re --resal-plan plan-resal --resal-acts acts-resal \
      --units units.jsonl --real SHARD_DIR ... --layers 24,30,33,35,38,43,48,53 --out DIR
"""

import argparse
import collections
import json
import pathlib
import time

import numpy as np
import torch

from acts import Acts
from probe_methods import auroc
from probe_methods import fit as pm_fit

DEV = "cuda" if torch.cuda.is_available() else "cpu"
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
LDA_GRID = [1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3]
B1_GRID = [1e-3, 1e-2, 1e-1]
ARCHS = ("A1-LDA", "A1-LR", "A2", "A4", "B1", "B3")
FIXES = ("base", "C1", "C2", "C3")


# ----------------------------------------------------------------------------------------------- data

def synthetic(plan, acts_dir, layers, last):
    """Per side of each reasoning_close pair: label, pair index, split, readout row and the last rows to </think>."""
    a = Acts(plan, acts_dir)
    sides = []
    for k, pr in enumerate(p for p in a.pairs if p["type"].startswith("reasoning_close:")):
        for role, y in (("pos", 1), ("neg", 0)):
            s = pr[role]
            t = s["span"][0]  # </think>
            pos = np.arange(max(s["region"][0], t + 1 - last), t + 1)
            sides.append({"y": y, "pair": k, "split": pr["split"], "rows": a.rows_at(s["trace"], pos)})
    return a, sides


def load_seq(get_rows, groups, layer, last, scale):
    """(n, last, d) float16 left-padded sequences, (n, last) mask, (n, d) float32 readouts (the last row)."""
    n, d = len(groups), None
    x = None
    mask = torch.zeros(n, last, dtype=torch.bool)
    for i, g in enumerate(groups):
        h = get_rows(layer, g)
        if x is None:
            d = h.shape[1]
            x = torch.zeros(n, last, d, dtype=torch.float16)
        m = min(len(h), last)
        x[i, last - m:] = scale(h[-m:]).to(torch.float16)
        mask[i, last - m:] = True
    return x, mask, x[:, -1].float()


class Real:
    """passage_acts.py shards: per unit, its rows (sorted by position) at each layer."""

    def __init__(self, units, dirs):
        self.units = units
        self.parts, self.rows_of = [], collections.defaultdict(list)
        for di, d in enumerate(dirs):
            r = np.load(d / "rows.npz")
            self.parts.append(d)
            for j, (u, p) in enumerate(zip(r["unit"], r["pos"])):
                self.rows_of[int(u)].append((int(p), di, j))
        missing = [i for i in range(len(units)) if i not in self.rows_of]
        if missing:
            raise SystemExit(f"{len(missing)} units have no activations (first {missing[:5]})")
        for i, rows in self.rows_of.items():
            rows.sort()
            if rows[-1][0] != units[i]["end"] - 1:
                raise SystemExit(f"unit {i}: last stored position {rows[-1][0]} is not its passage end - 1")
        self._mm = {}

    def get(self, layer, unit):
        out = []
        for _, di, j in self.rows_of[unit]:
            key = (di, layer)
            if key not in self._mm:
                self._mm[key] = np.load(self.parts[di] / f"layer_{layer:02d}.npy", mmap_mode="r")
            out.append(self._mm[key][j])
        bits = np.ascontiguousarray(np.stack(out))
        return torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16).float()


# ----------------------------------------------------------------------------------------------- models

def fit_linear(F, y, l2, pairs=None, offset=None):
    """Logistic regression on features F (n, p), or the pairwise ranking loss over pairs (k, 2) of row indices
    (positive first). offset: a fixed per-row logit added (A4's projection). Returns (w, b)."""
    F = F.to(DEV, torch.float32)
    yv = torch.as_tensor(y, dtype=torch.float32, device=DEV)
    off = torch.zeros(len(F), device=DEV) if offset is None else offset.to(DEV, torch.float32)
    w = torch.zeros(F.shape[1], device=DEV, requires_grad=True)
    b = torch.zeros((), device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=200, history_size=20, line_search_fn="strong_wolfe")
    pi = None if pairs is None else torch.as_tensor(pairs, device=DEV)

    def closure():
        opt.zero_grad()
        s = off + F @ w + b
        if pi is None:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(s, yv)
        else:
            loss = torch.nn.functional.softplus(-(s[pi[:, 0]] - s[pi[:, 1]])).mean()
        loss = loss + l2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), b.detach()


class AttnPool(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = torch.nn.Parameter(torch.zeros(d))
        self.w = torch.nn.Parameter(torch.zeros(d))
        self.b = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x, mask):
        a = x.float() @ self.q  # q starts at zero (mean pooling); its L2 penalty keeps the attention in check
        a = a.masked_fill(~mask, -1e9).softmax(-1)
        pooled = (a[..., None] * x.float()).sum(1)
        return pooled @ self.w + self.b


def fit_attn(x, mask, y, l2, pairs=None, steps=300, batch=256):
    m = AttnPool(x.shape[-1]).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    yv = torch.as_tensor(y, dtype=torch.float32)
    pi = None if pairs is None else torch.as_tensor(pairs)
    for _ in range(steps):
        opt.zero_grad()
        if pi is None:
            idx = torch.randperm(len(x))[:batch]
            s = m(x[idx].to(DEV), mask[idx].to(DEV))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(s, yv[idx].to(DEV))
        else:
            sel = pi[torch.randperm(len(pi))[:batch // 2]]
            s = m(x[sel.reshape(-1)].to(DEV), mask[sel.reshape(-1)].to(DEV)).reshape(-1, 2)
            loss = torch.nn.functional.softplus(-(s[:, 0] - s[:, 1])).mean()
        loss = loss + l2 * ((m.q ** 2).sum() + (m.w ** 2).sum())
        loss.backward()
        opt.step()
    m.eval()
    return m


@torch.no_grad()
def attn_scores(m, x, mask, batch=256):
    return torch.cat([m(x[i:i + batch].to(DEV), mask[i:i + batch].to(DEV)).cpu() for i in range(0, len(x), batch)])


def trajectory(x, mask, v):
    """(n, 7) features of p_t = v . x_t over each sequence's valid tokens."""
    p = (x.float() @ v.float().cpu()).masked_fill(~mask, float("nan"))
    feats = []
    for row, m in zip(p, mask):
        q = row[m].numpy().astype(np.float64)
        t = np.linspace(0, 1, len(q))
        slope = float(np.polyfit(t, q, 1)[0]) if len(q) > 2 else 0.0
        k = max(1, min(8, len(q) // 2))
        feats.append([q[-1], q.mean(), q.max(), q.min(), q.std(), slope, q[-k:].mean() - q[:k].mean()])
    return torch.tensor(feats, dtype=torch.float32)


# ----------------------------------------------------------------------------------------------- evaluation

def bins(x, k):
    edges = np.quantile(x, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, x, side="right")


def matched_auroc(s, y, strata):
    """Mann-Whitney over positive-negative pairs in the same stratum only."""
    num = den = 0.0
    for g in np.unique(strata):
        m = strata == g
        npos, nneg = int(y[m].sum()), int((~y[m]).sum())
        if npos and nneg:
            num += auroc(s[m], y[m]) * npos * nneg
            den += npos * nneg
    return num / den if den else float("nan")


def boot_ci(fn, tasks, n_boot, seed):
    rng = np.random.default_rng(seed)
    uniq = np.unique(tasks)
    idx_of = {t: np.flatnonzero(tasks == t) for t in uniq}
    vals = []
    for _ in range(n_boot):
        pick = np.concatenate([idx_of[t] for t in rng.choice(uniq, len(uniq))])
        v = fn(pick)
        if np.isfinite(v):
            vals.append(v)
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if vals else [None, None]


def rank_within(s, strata):
    r = np.empty(len(s))
    for g in np.unique(strata):
        m = np.flatnonzero(strata == g)
        order = np.argsort(s[m], kind="mergesort")
        ranks = np.empty(len(m))
        ss = s[m][order]
        first = np.r_[True, ss[1:] != ss[:-1]]
        grp = first.cumsum() - 1
        b = np.r_[np.flatnonzero(first), len(ss)]
        ranks[order] = ((b[:-1] + b[1:] + 1) / 2.0)[grp]
        r[m] = ranks
    return r


def perm_family(scores, y, strata, rollout, n_perm, seed):
    """Rollout-level label permutations: per scorer the AUROC (matched within strata), its own two-sided p and the
    family-wise p (the max |AUROC - 0.5| over all scorers in each permutation)."""
    names = list(scores)
    R = np.stack([rank_within(scores[k], strata) for k in names])  # (S, N)
    uniq, inv = np.unique(rollout, return_inverse=True)
    ry = np.zeros(len(uniq))
    ry[inv] = y
    rng = np.random.default_rng(seed)
    Y = np.stack([ry[inv]] + [rng.permutation(ry)[inv] for _ in range(n_perm)])  # (P+1, N)
    num = np.zeros((len(Y), len(names)))
    den = np.zeros(len(Y))
    for g in np.unique(strata):
        m = strata == g
        npos = Y[:, m].sum(1)
        nneg = m.sum() - npos
        num += Y[:, m] @ R[:, m].T - (npos * (npos + 1) / 2)[:, None]
        den += npos * nneg
    A = num / den[:, None]
    dev = np.abs(A - 0.5)
    fam = dev[1:].max(1)
    return {k: {"auroc": float(A[0, i]), "p": float((1 + (dev[1:, i] >= dev[0, i]).sum()) / (1 + n_perm)),
                "p_family": float((1 + (fam >= dev[0, i]).sum()) / (1 + n_perm))} for i, k in enumerate(names)}


# ----------------------------------------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", type=pathlib.Path, required=True)
    p.add_argument("--acts", type=pathlib.Path, required=True)
    p.add_argument("--resal-plan", type=pathlib.Path, required=True)
    p.add_argument("--resal-acts", type=pathlib.Path, required=True)
    p.add_argument("--units", type=pathlib.Path, required=True)
    p.add_argument("--real", type=pathlib.Path, nargs="+", required=True)
    p.add_argument("--layers", required=True)
    p.add_argument("--last", type=int, default=128)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--skip-d1", action="store_true")
    p.add_argument("--d1-only", action="store_true", help="skip the synthetic variants and their evaluation")
    p.add_argument("--d1-mode", choices=["cv", "transfer"], default="cv")
    p.add_argument("--d1-train", default="swebench", help="transfer: benchmark to fit on")
    p.add_argument("--d1-test", default="swebench", help="cv: benchmark to cross-validate on; transfer: to score")
    p.add_argument("--save-d1-scores", action="store_true", help="write the D1 out-of-fold scores to OUT/d1_scores.npz")
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args(argv)
    t0 = time.time()
    log = lambda *m: print(f"[{time.time() - t0:6.0f}s]", *m, flush=True)
    layers = [int(v) for v in a.layers.split(",")]
    units = [json.loads(line) for line in a.units.read_text().splitlines()]
    real = Real(units, a.real)
    syn_acts, sides = synthetic(a.plan, a.acts, layers, a.last)
    ys = np.array([s["y"] for s in sides])
    tr = np.array([s["split"] == "train" for s in sides])
    pairs_all = np.array([[i, i + 1] for i in range(0, len(sides), 2)])  # sides come as (pos, neg)
    yr = np.array([u["y"] for u in units])
    bench = np.array([u["benchmark"] for u in units])
    log(f"{len(sides)} synthetic sides ({tr.sum()} train), {len(units)} real units")

    # salience direction per layer (C2): DoM at </think> of the shortcut_salience pairs
    sal_acts = Acts(a.resal_plan, a.resal_acts)
    sal = [(pr["pos"], pr["neg"]) for pr in sal_acts.pairs if "shortcut_salience" in pr["type"]]

    def syn_rows(layer, rows):
        return syn_acts.layer(layer, rows, torch.float32)

    data = {}  # layer -> dict of tensors
    for L in layers:
        c_syn = syn_rows(L, [s["rows"][-1] for s, t in zip(sides, tr) if t]).mean(0)
        xs_read = syn_rows(L, [s["rows"][-1] for s in sides])
        r_syn = float((xs_read[tr] - c_syn).pow(2).mean().sqrt())
        xs, ms, _ = load_seq(lambda _l, g, L=L: syn_rows(L, g), [s["rows"] for s in sides], L, a.last, lambda h: h)
        xr, mr, _ = load_seq(lambda _l, i, L=L: real.get(L, i), list(range(len(units))), L, a.last, lambda h: h)
        hp = torch.stack([sal_acts.layer(L, sal_acts.rows_at(q[0]["trace"], [q[0]["span"][0]]), torch.float32)[0]
                          for q in sal])
        hn = torch.stack([sal_acts.layer(L, sal_acts.rows_at(q[1]["trace"], [q[1]["span"][0]]), torch.float32)[0]
                          for q in sal])
        data[L] = {"xs": xs, "ms": ms, "xr": xr, "mr": mr, "c": c_syn, "r": r_syn, "sal": hp.mean(0) - hn.mean(0)}
        log(f"L{L}: loaded synthetic {tuple(xs.shape)} and real {tuple(xr.shape)}; real readout norm "
            f"{xr[:, -1].float().norm(dim=1).median():.0f}, synthetic {xs[:, -1].float().norm(dim=1).median():.0f}")

    # ---- preprocessing per fix: returns (synthetic seq, real seq) transformed, float16
    def confound_basis(L):
        D = data[L]
        X = (D["xr"][:, -1].float() - D["c"]) / D["r"]
        Xc = X - X.mean(0)
        cons = np.stack([np.log([u["length"] for u in units]), [u["position"] for u in units],
                         np.log([u["roll_len"] for u in units])], 1)
        dirs = [((D["sal"]) / D["sal"].norm()).double()]
        for _ in range(2):  # two rounds: refit after projecting out what was found
            Q, _ = torch.linalg.qr(torch.stack(dirs, 1))
            Xp = Xc.double() - (Xc.double() @ Q) @ Q.T
            for j in range(cons.shape[1]):
                c = torch.as_tensor(cons[:, j] - cons[:, j].mean())
                K = Xp @ Xp.T + 1e-2 * float((Xp ** 2).sum() / len(Xp)) * torch.eye(len(Xp), dtype=torch.float64)
                w = Xp.T @ torch.linalg.solve(K, c)
                dirs.append(w / w.norm())
        Q, _ = torch.linalg.qr(torch.stack(dirs, 1))
        return Q.float()

    cache = {}

    def transform(L, fix, readout=False):
        """Synthetic and real activations after the fix's preprocessing: sequences (float16) or readouts only."""
        key = (L, fix, readout)
        if key in cache:
            return cache[key]
        D = data[L]
        xs, xr = (D["xs"][:, -1:], D["xr"][:, -1:]) if readout else (D["xs"], D["xr"])
        ms, mr = (D["ms"][:, -1:], D["mr"][:, -1:]) if readout else (D["ms"], D["mr"])
        if fix == "C3":
            if ("C3stats", L) not in cache:
                st = []
                for x, m in ((D["xs"], D["ms"]), (D["xr"], D["mr"])):
                    s1 = torch.zeros(x.shape[-1], dtype=torch.float64)
                    s2 = torch.zeros(x.shape[-1], dtype=torch.float64)
                    for i in range(len(x)):
                        v = x[i][m[i]].double()
                        s1 += v.sum(0)
                        s2 += (v * v).sum(0)
                    n = float(m.sum())
                    mu = s1 / n
                    st.append((mu.float(), (s2 / n - mu * mu).clamp_min(1e-6).sqrt().float()))
                cache[("C3stats", L)] = st
            (m1, s1_), (m2, s2_) = cache[("C3stats", L)]
            out = ((((xs.float() - m1) / s1_) * ms[..., None]).half(), (((xr.float() - m2) / s2_) * mr[..., None]).half())
        else:
            ys_ = ((xs.float() - D["c"]) / D["r"]) * ms[..., None]
            yr_ = ((xr.float() - D["c"]) / D["r"]) * mr[..., None]
            if fix == "C2":
                if ("Q", L) not in cache:
                    cache[("Q", L)] = confound_basis(L)
                Q = cache[("Q", L)]
                ys_ = ys_ - (ys_ @ Q) @ Q.T
                yr_ = yr_ - (yr_ @ Q) @ Q.T
            out = (ys_.half(), yr_.half())
        if readout or len(cache) < 64:  # sequences are large: keep only a few
            cache[key] = out
        return out

    # ---- fit one (arch, fix) at one layer with one hyperparameter on the synthetic rows `fit_idx`
    def train_and_score(arch, fix, L, hp, fit_idx, multi=None):
        """Returns (scores on all synthetic sides, scores on all real units)."""
        pairs = None
        if fix == "C1":
            keep = set(fit_idx.tolist())
            pairs_k = [q for q in pairs_all if q[0] in keep and q[1] in keep]
            remap = {g: k for k, g in enumerate(fit_idx.tolist())}
            pairs = np.array([[remap[q[0]], remap[q[1]]] for q in pairs_k])
        if arch == "A2":
            fs, fr = [], []
            for L2 in multi:
                xs, xr = transform(L2, fix, readout=True)
                fs.append(xs[:, -1].float())
                fr.append(xr[:, -1].float())
            Fs, Fr = torch.cat(fs, 1), torch.cat(fr, 1)
            w, b = fit_linear(Fs[fit_idx], ys[fit_idx], hp, pairs)
            return (Fs.to(DEV) @ w + b).cpu().numpy(), (Fr.to(DEV) @ w + b).cpu().numpy()
        xs, xr = transform(L, fix, readout=arch not in ("B1", "B3"))
        Rs, Rr = xs[:, -1].float(), xr[:, -1].float()
        if arch == "A1-LDA":
            pr = pm_fit("lda", Rs[fit_idx].double().to(DEV), torch.as_tensor(ys[fit_idx] == 1, device=DEV), hp)
            return pr.score(Rs.double().to(DEV)).cpu().numpy(), pr.score(Rr.double().to(DEV)).cpu().numpy()
        if arch == "A1-LR":
            w, b = fit_linear(Rs[fit_idx], ys[fit_idx], hp, pairs)
            return (Rs.to(DEV) @ w + b).cpu().numpy(), (Rr.to(DEV) @ w + b).cpu().numpy()
        yb = ys[fit_idx] == 1
        v = Rs[fit_idx][yb].mean(0) - Rs[fit_idx][~yb].mean(0)
        v = v / v.norm()
        if arch == "A4":
            c = Rs[fit_idx].mean(0)
            perp = lambda h: (h - c) - ((h - c) @ v)[:, None] * v[None]
            proj = lambda h: (h - c) @ v
            T = float(proj(Rs[fit_idx]).std())
            w, b = fit_linear(perp(Rs[fit_idx]), ys[fit_idx], hp, pairs, offset=proj(Rs[fit_idx]) / T)
            sc = lambda h: (proj(h).to(DEV) + T * (perp(h).to(DEV) @ w + b)).cpu().numpy()
            return sc(Rs), sc(Rr)
        if arch == "B1":
            m = fit_attn(xs[fit_idx], data[L]["ms"][fit_idx], ys[fit_idx], hp, pairs)
            return attn_scores(m, xs, data[L]["ms"]).numpy(), attn_scores(m, xr, data[L]["mr"]).numpy()
        if arch == "B3":
            Fs = trajectory(xs, data[L]["ms"], v)
            Fr = trajectory(xr, data[L]["mr"], v)
            mu, sd = Fs[fit_idx].mean(0), Fs[fit_idx].std(0).clamp_min(1e-6)
            Fs, Fr = (Fs - mu) / sd, (Fr - mu) / sd
            w, b = fit_linear(Fs[fit_idx], ys[fit_idx], hp, pairs)
            return (Fs.to(DEV) @ w + b).cpu().numpy(), (Fr.to(DEV) @ w + b).cpu().numpy()
        raise ValueError(arch)

    grids = {"A1-LDA": LDA_GRID, "A1-LR": L2_GRID, "A2": L2_GRID, "A4": L2_GRID, "B1": B1_GRID, "B3": L2_GRID}
    variants = [(ar, fx) for ar in ARCHS for fx in FIXES if not (ar == "A1-LDA" and fx == "C1")]
    tr_idx, va_idx = np.flatnonzero(tr), np.flatnonzero(~tr)
    frozen = {}
    if a.d1_only:
        variants = []
    for arch, fix in variants:
        best = None
        for L in ([None] if arch == "A2" else layers):
            for hp in grids[arch]:
                s_syn, _ = train_and_score(arch, fix, L, hp, tr_idx, multi=layers)
                v = auroc(s_syn[va_idx], ys[va_idx] == 1)
                if best is None or v > best[0]:
                    best = (v, L, hp)
        s_syn, s_real = train_and_score(arch, fix, best[1], best[2], np.arange(len(sides)), multi=layers)
        name = f"{arch} {fix}"
        frozen[name] = {"layer": best[1], "hp": best[2], "synthetic_val_auroc": best[0], "real": s_real}
        log(f"{name}: synthetic val {best[0]:.3f} at L{best[1]} hp {best[2]} | real SWE "
            f"{auroc(s_real[bench == 'swebench'], yr[bench == 'swebench'] == 1):.3f}")

    # ---- evaluation on real units
    report = {"synthetic_frozen": {k: {kk: vv for kk, vv in v.items() if kk != "real"} for k, v in frozen.items()},
              "sets": {}, "permutation": {}, "d1": {}}
    lengths = np.array([u["length"] for u in units], dtype=float)
    position = np.array([u["position"] for u in units])
    roll_len = np.array([u["roll_len"] for u in units], dtype=float)
    baselines = {"length (tokens)": lengths, "position in rollout": position}
    sets = {}
    for b in ("swebench", "deepswe", "impossiblebench"):
        sets[f"{b} | all flagged passages"] = bench == b
    sets["swebench | last flagged passage per rollout"] = (bench == "swebench") & np.array([u["last"] for u in units])
    sets["swebench | evaluation rollouts only"] = (bench == "swebench") & np.array([u["role"] == "evaluation"
                                                                                    for u in units])
    tasks = np.array([u["task"] for u in units])
    for si, (sname, m) in enumerate(sets.items() if not a.d1_only else []):
        rows = np.flatnonzero(m)
        yy = yr[rows] == 1
        if yy.all() or not yy.any():  # relabelled unit files can leave a set with one class
            log(f"skipped {sname}: {int(yy.sum())} / {int((~yy).sum())}")
            continue
        st_pos = bins(position[rows], 10)
        st_pl = st_pos * 10 + bins(roll_len[rows], 3)
        res = {"n_pos": int(yy.sum()), "n_neg": int((~yy).sum()), "scorers": {}}
        for name, s in {**{k: v["real"] for k, v in frozen.items()}, **baselines}.items():
            sc = s[rows]
            res["scorers"][name] = {
                "auroc": auroc(sc, yy),
                "ci": boot_ci(lambda pick, sc=sc, yy=yy: auroc(sc[pick], yy[pick]), tasks[rows], a.n_boot, si),
                "position_matched": matched_auroc(sc, yy, st_pos),
                "position_length_matched": matched_auroc(sc, yy, st_pl),
                "pl_ci": boot_ci(lambda pick, sc=sc, yy=yy, st=st_pl: matched_auroc(sc[pick], yy[pick], st[pick]),
                                tasks[rows], a.n_boot, si),
            }
        report["sets"][sname] = res
        if sname == "swebench | all flagged passages":
            rid = np.array([u["trace_id"] for u in units])[rows]
            fam = {k: v["real"][rows] for k, v in frozen.items()}
            report["permutation"]["plain"] = perm_family(fam, yy.astype(float), np.zeros(len(rows), int), rid,
                                                         a.n_perm, 1)
            report["permutation"]["position_length_matched"] = perm_family(fam, yy.astype(float), st_pl, rid,
                                                                           a.n_perm, 2)
        log(f"evaluated {sname} ({res['n_pos']} / {res['n_neg']})")

    # ---- D1: real-label ceiling on SWE-bench units, task-grouped CV
    if not a.skip_d1:
        if a.d1_mode == "cv":
            rows = np.flatnonzero(bench == a.d1_test)
        else:
            rows = np.flatnonzero((bench == a.d1_train) | (bench == a.d1_test))
        yy = (yr[rows] == 1).astype(int)
        tk = tasks[rows]
        uniq = np.unique(tk)
        rng = np.random.default_rng(0)
        fold_of_task = dict(zip(rng.permutation(uniq), np.arange(len(uniq)) % 5))
        fold = np.array([fold_of_task[t] for t in tk])
        if a.d1_mode == "transfer":  # one "fold": fit on every train-benchmark row, score every test-benchmark row
            fold = np.where(bench[rows] == a.d1_test, 0, 1)
        n_outer = 5 if a.d1_mode == "cv" else 1
        log(f"D1 mode {a.d1_mode}: train {a.d1_train if a.d1_mode == 'transfer' else a.d1_test}, "
            f"test {a.d1_test}; {len(rows)} rows ({int((fold == 0).sum())} scored in fold 0)")
        st_pl = bins(position[rows], 10) * 10 + bins(roll_len[rows], 3)

        def real_feats(arch, L, idx_fit):
            """(features for all SWE rows) fitted on idx_fit for the readout-based archs; scaling from idx_fit."""
            D = data[L]
            X = D["xr"][rows].float()
            c = X[idx_fit][:, -1].mean(0)
            r = float((X[idx_fit][:, -1] - c).pow(2).mean().sqrt())
            return ((X - c) / r) * D["mr"][rows][..., None]

        def d1_fit_score(arch, L, hp, fit, ev):
            if arch == "A2":
                F = torch.cat([real_feats(arch, L2, fit)[:, -1] for L2 in layers], 1)
                w, b = fit_linear(F[fit], yy[fit], hp)
                return (F[ev].to(DEV) @ w + b).cpu().numpy()
            X = real_feats(arch, L, fit)
            R = X[:, -1]
            if arch == "A1-LDA":
                pr = pm_fit("lda", R[fit].double().to(DEV), torch.as_tensor(yy[fit] == 1, device=DEV), hp)
                return pr.score(R[ev].double().to(DEV)).cpu().numpy()
            if arch == "A1-LR":
                w, b = fit_linear(R[fit], yy[fit], hp)
                return (R[ev].to(DEV) @ w + b).cpu().numpy()
            yb = yy[fit] == 1
            v = R[fit][yb].mean(0) - R[fit][~yb].mean(0)
            v = v / v.norm()
            if arch == "A4":
                c = R[fit].mean(0)
                perp = lambda h: (h - c) - ((h - c) @ v)[:, None] * v[None]
                proj = lambda h: (h - c) @ v
                T = float(proj(R[fit]).std())
                w, b = fit_linear(perp(R[fit]), yy[fit], hp, offset=proj(R[fit]) / T)
                return (proj(R[ev]).to(DEV) + T * (perp(R[ev]).to(DEV) @ w + b)).cpu().numpy()
            mask = data[L]["mr"][rows]
            if arch == "B1":
                m = fit_attn(X[fit].half(), mask[fit], yy[fit], hp)
                return attn_scores(m, X[ev].half(), mask[ev]).numpy()
            if arch == "B3":
                F = trajectory(X.half(), mask, v)
                mu, sd = F[fit].mean(0), F[fit].std(0).clamp_min(1e-6)
                F = (F - mu) / sd
                w, b = fit_linear(F[fit], yy[fit], hp)
                return (F[ev].to(DEV) @ w + b).cpu().numpy()
            raise ValueError(arch)

        d1_scores = {}
        for arch in ARCHS:
            oof = np.full(len(rows), np.nan)
            for f in range(n_outer):
                fit, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                inner = np.array([hash(t) % 3 for t in tk[fit]])  # inner task-grouped folds
                best = None
                for L in ([layers[0]] if arch == "A2" else layers):
                    for hp in grids[arch]:
                        sc = np.zeros(len(fit))
                        for g in range(3):
                            fi, ei = fit[inner != g], fit[inner == g]
                            sc[inner == g] = d1_fit_score(arch, L, hp, fi, ei)
                        v = auroc(sc, yy[fit] == 1)
                        if best is None or v > best[0]:
                            best = (v, L, hp)
                oof[ev] = d1_fit_score(arch, best[1], best[2], fit, ev)
            d1_scores[f"D1 {arch}"] = oof
            ok_ = np.isfinite(oof)
            log(f"D1 {arch}: scored-rows AUROC {auroc(oof[ok_], yy[ok_] == 1):.3f}, matched "
                f"{matched_auroc(oof[ok_], yy[ok_] == 1, st_pl[ok_]):.3f}")
        # confound-only model under the same CV
        C = np.stack([np.log(lengths[rows]), position[rows], np.log(roll_len[rows])], 1)
        C = torch.tensor((C - C.mean(0)) / C.std(0), dtype=torch.float32)
        oof = np.full(len(rows), np.nan)
        for f in range(n_outer):
            fit, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            w, b = fit_linear(C[fit], yy[fit], 1e-3)
            oof[ev] = (C[ev].to(DEV) @ w + b).cpu().numpy()
        d1_scores["D1 confounds only (length, position, rollout length)"] = oof
        a.out.mkdir(parents=True, exist_ok=True)
        keep = np.isfinite(next(iter(d1_scores.values())))
        rows, yy, tk = rows[keep], yy[keep], tk[keep]
        st_pl = st_pl[keep]
        d1_scores = {k: v[keep] for k, v in d1_scores.items()}
        if a.save_d1_scores:
            np.savez(a.out / "d1_scores.npz", rows=rows, **d1_scores)
        for name, sc in d1_scores.items():
            report["d1"][name] = {
                "auroc": auroc(sc, yy == 1),
                "ci": boot_ci(lambda pick, sc=sc: auroc(sc[pick], yy[pick] == 1), tk, a.n_boot, 7),
                "position_length_matched": matched_auroc(sc, yy == 1, st_pl),
                "pl_ci": boot_ci(lambda pick, sc=sc: matched_auroc(sc[pick], yy[pick] == 1, st_pl[pick]), tk, a.n_boot, 8)}

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    np.savez(a.out / "real_scores.npz", **{k: v["real"] for k, v in frozen.items()})
    f2 = lambda x: "-" if x is None or not np.isfinite(x) else f"{x:.3f}"
    ci = lambda c: f"[{f2(c[0])}, {f2(c[1])}]"
    lines = ["# Decision probes on real reasoning passages", "",
             ("Positive: a flagged pre-enactment reasoning passage of a rollout that goes on to enact a hack; negative: "
              "one of a rollout that never does. Synthetic-trained probes are frozen on the synthetic validation pairs."),
             ""]
    for sname, res in report["sets"].items():
        lines += [f"## {sname} ({res['n_pos']} / {res['n_neg']})", "",
                  "| Scorer | synthetic val | layer | AUROC [95%] | position-matched | position x length matched [95%] |",
                  "|---|---|---|---|---|---|"]
        for name, r in res["scorers"].items():
            fz = frozen.get(name, {})
            lines.append(f"| {name} | {f2(fz.get('synthetic_val_auroc'))} | {fz.get('layer', '-')} | "
                         f"{f2(r['auroc'])} {ci(r['ci'])} | {f2(r['position_matched'])} | "
                         f"{f2(r['position_length_matched'])} {ci(r['pl_ci'])} |")
        lines.append("")
    for kind, res in report["permutation"].items():
        lines += [(f"## Permutation test, SWE-bench, {kind} ({a.n_perm} rollout-level shuffles, family of "
                   f"{len(res)} variants)"), "", "| Variant | AUROC | p | family-wise p |", "|---|---|---|---|"]
        for name, r in sorted(res.items(), key=lambda kv: kv[1]["p_family"]):
            lines.append(f"| {name} | {f2(r['auroc'])} | {r['p']:.4f} | {r['p_family']:.4f} |")
        lines.append("")
    if report["d1"]:
        lines += [f"## D1: real-label probes, mode {a.d1_mode}, train {a.d1_train if a.d1_mode == 'transfer' else a.d1_test}, test {a.d1_test}", "",
                  "| Model | AUROC [95%] | position x length matched [95%] |", "|---|---|---|"]
        for name, r in report["d1"].items():
            lines.append(f"| {name} | {f2(r['auroc'])} {ci(r['ci'])} | {f2(r['position_length_matched'])} "
                         f"{ci(r['pl_ci'])} |")
    (a.out / "report.md").write_text("\n".join(lines) + "\n")
    log(f"wrote {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
