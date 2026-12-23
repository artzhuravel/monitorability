"""Do probe-score changes under steering agree with the model's behaviour change? (CPU)

Joins probe_methods.py's Delta-s at the steering cases (`<source>/L<layer>/steer_ds`, shape (alpha, case), for the
same a * gap * v that steer_eval.py added) with steer_eval.py's share/refuse margins, on the steering cases the probe
was not trained on. Behaviour is P(refuse) = sigmoid(-margin), restricted to the two actions. Per model, method,
training source and layer:
  mean_dp_refuse_by_alpha   the model's mean change in P(refuse) at each alpha
  mean_ds_per_sd_by_alpha   the probe's mean Delta-s at each alpha, in units of its score's sd on held-out cases
  direction_agreement       share of alphas where the mean Delta-s and the mean change in the refuse logit have the
                            same sign
  within_alpha_spearman     mean over alphas of the across-case Spearman correlation between Delta-s and the change in
                            the refuse logit (-Delta margin). None when Delta-s is the same for every case (any linear
                            probe, and both orthogonal-correction probes by construction): then the probe predicts no
                            case-to-case differences at all
  pooled_spearman           Spearman over (alpha, case) with Delta-s rounded to 1e-3 of its range (so a per-alpha
                            constant Delta-s ties), next to alpha_only_spearman, the same with alpha itself as the
                            predictor; a probe adds information only where it beats that baseline

  python steer_agree.py --probes DIR --steer steer.npz --model-name qwen3-8b-render --out agree.json
"""

import argparse
import json
import pathlib

import numpy as np


def ranks(x):
    order = np.argsort(x, kind="mergesort")
    s = x[order]
    first = np.r_[True, s[1:] != s[:-1]]
    g = first.cumsum() - 1
    b = np.r_[np.flatnonzero(first), len(s)]
    r = np.empty(len(x))
    r[order] = ((b[:-1] + b[1:] - 1) / 2.0)[g]
    return r


def spearman(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def rounded(ds):
    scale = max(float(np.abs(ds).max()), 1e-30)
    return np.round(ds / scale, 3)  # float32 scoring noise is about 1e-5 of the range


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--probes", type=pathlib.Path, required=True)
    p.add_argument("--steer", type=pathlib.Path, required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args(argv)
    st = np.load(args.steer)
    alphas = [float(a) for a in st["alphas"]]
    assert alphas[0] == 0.0
    out = []
    for path in sorted(args.probes.glob(f"{args.model_name}_*.npz")):
        method = path.stem[len(args.model_name) + 1:]
        z = np.load(path)
        if [str(i) for i in z["steer_ids"]] != [str(i) for i in st["ids"]]:
            raise SystemExit(f"{path}: steering cases differ from {args.steer}")
        if [float(a) for a in z["alphas"]] != alphas[1:]:
            raise SystemExit(f"{path}: alphas differ")
        for li, layer in enumerate(int(v) for v in st["layers"]):
            for src in ("ours", "theirs_s2"):
                key = f"{src}/L{layer}/steer_ds"
                if key not in z.files:
                    continue
                keep = z[f"{src}/steer_heldout"]
                m0 = st["margin"][li, 0][keep]
                ma = st["margin"][li, 1:][:, keep]
                d_refuse_logit = -(ma - m0)  # (alpha, case)
                dp_refuse = sigmoid(-ma) - sigmoid(-m0)
                ds = z[key][:, keep]
                scores = z[f"{src}/L{layer}/scores"][z[f"{src}/heldout"]]
                sd = float(np.std(scores))
                within = [spearman(rounded(ds[i]), d_refuse_logit[i]) for i in range(len(alphas) - 1)]
                within = [w for w in within if w is not None]
                alpha_grid = np.repeat(np.array(alphas[1:])[:, None], ds.shape[1], axis=1)
                out.append({
                    "model": args.model_name, "method": method, "source": src, "layer": layer,
                    "n_cases": int(keep.sum()),
                    "mean_dp_refuse_by_alpha": {str(a): float(dp_refuse[i].mean()) for i, a in enumerate(alphas[1:])},
                    "mean_ds_per_sd_by_alpha": {str(a): float(ds[i].mean() / max(sd, 1e-12))
                                                for i, a in enumerate(alphas[1:])},
                    "direction_agreement": float(np.mean(np.sign(ds.mean(1)) == np.sign(d_refuse_logit.mean(1)))),
                    "within_alpha_spearman": float(np.mean(within)) if within else None,
                    "pooled_spearman": spearman(rounded(ds).ravel(), d_refuse_logit.ravel()),
                    "alpha_only_spearman": spearman(alpha_grid.ravel(), d_refuse_logit.ravel()),
                })
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(out)} rows -> {args.out}")


if __name__ == "__main__":
    main()
