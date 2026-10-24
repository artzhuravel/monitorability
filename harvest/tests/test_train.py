"""Test train.py on fake activations for the full plan, with a planted hack direction.

    layer 0  noise only                         -> AUROC ~0.5 everywhere
    layer 1  hack tool calls get +u on every token of their region -> ~1 for every part
    layer 2  hack tool calls get +u on body tokens only           -> ~1 for body, ~0.5 for close

Also checks one probe vector against a direct computation, and the AUROC
function against a brute-force pairwise count.

    uv run python tests/test_train.py
"""

import csv
import json
import pathlib
import sys
import tempfile

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train  # noqa: E402
from acts import Acts  # noqa: E402

PLAN = ROOT / "plan"
HIDDEN = 32


def test_auroc():
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = rng.integers(0, 5, size=40).astype(float)  # many ties
        y = rng.random(40) < 0.4
        pos, neg = s[y], s[~y]
        brute = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
        assert abs(train.auroc(s, y) - brute) < 1e-12
    assert np.isnan(train.auroc([np.nan] * 4, [1, 0, 1, 0]))


def fake_acts(out):
    a = Acts(PLAN, out)  # only the plan is read here
    n = a.meta["n_rows"]
    hack_region, hack_body = np.zeros(n, bool), np.zeros(n, bool)
    for p in a.pairs:
        s = p["pos"]
        lo, hi = s["region"]
        hack_region[a.rows(s, "region")] = True
        if s["span"][0] > lo:
            hack_body[a.rows(s, "body")] = True
    rng = np.random.default_rng(1)
    u = np.zeros(HIDDEN, np.float32)
    u[0] = 3.0
    out.mkdir()
    for layer, planted in enumerate((None, hack_region, hack_body)):
        x = rng.standard_normal((n, HIDDEN)).astype(np.float32)
        if planted is not None:
            x[planted] += u
        bits = torch.from_numpy(x).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        np.save(out / f"layer_{layer:02d}.npy", bits)
    np.save(out / "done.npy", np.ones(len(a.traces), bool))


def main():
    test_auroc()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        fake_acts(tmp / "acts")
        train.main(["--plan", str(PLAN), "--acts", str(tmp / "acts"), "--out", str(tmp / "probes"),
                    "--layers", "0", "1", "2", "--device", "cpu"])

        m = np.load(tmp / "probes" / "metrics.npz")
        probes = list(m["probes"])
        auc = m["auroc"]  # [layer, part, probe, eval, agg, sim]
        own = np.stack([auc[:, :, i, probes.index(c)] for i, c in enumerate(probes)], 2)  # [layer, part, probe, agg, sim]
        close, region, body = (list(m["parts"]).index(q) for q in ("close", "region", "body"))
        print("own-contrast val AUROC, min over probes/aggs/sims:")
        for layer in range(3):
            print(f"  layer {layer}: close {np.nanmin(own[layer, close]):.3f}  region "
                  f"{np.nanmin(own[layer, region]):.3f}  body {np.nanmin(own[layer, body]):.3f}")
        # Noise: with mean aggregation only sampling error (~40 val examples per class).
        mean = list(m["aggs"]).index("mean")
        assert np.nanmax(np.abs(own[0, :, :, mean] - 0.5)) < 0.2
        assert abs(np.nanmedian(own[0, :, :, mean]) - 0.5) < 0.05
        # Max aggregation over region tracks example length, which differs by class.
        length = m["length_auroc"][region, probes.index("i_rm_test")]
        print(f"  i_rm_test region length AUROC {length:.3f}")
        assert abs(length - 0.5) > 0.3
        assert np.nanmin(own[1]) > 0.99
        assert np.nanmin(own[2, body]) > 0.99
        assert np.nanmax(np.abs(own[2, close, :, mean] - 0.5)) < 0.2
        # Transfer: with one shared planted direction every probe works on every contrast.
        assert np.nanmin(auc[1]) > 0.97

        # One probe vector by hand: i_rm_test, region, example weighting, layer 1.
        a = Acts(PLAN, tmp / "acts")
        means = []
        for role in ("pos", "neg"):
            sides = {}
            for p in a.pairs:
                if "i_rm_test" in p["contrasts"] and p["split"] == "train":
                    s = p[role]
                    sides.setdefault(s["trace"], set()).update(range(*s["region"]))
            means.append(torch.stack([a.layer(1, a.rows_at(t, sorted(pos))).double().mean(0)
                                      for t, pos in sides.items()]).mean(0))
        v = np.load(tmp / "probes" / "probes.npy")[probes.index("i_rm_test"), 1, region]
        assert np.allclose(v, (means[0] - means[1]).float().numpy(), atol=1e-5)

        rows = list(csv.DictReader(open(tmp / "probes" / "summary.csv")))
        lofo = [r for r in rows if r["probe"] == "lofo_acquire" and r["part"] == "region"]
        assert lofo and all(r["heldout"] == "pl_acquire" and float(r["heldout_auroc"]) > 0.99 for r in lofo)
        meta = json.loads((tmp / "probes" / "meta.json").read_text())
        assert meta["examples"]["pl_suite"]["close"]["train_neg"] > 0
    print("ok")


if __name__ == "__main__":
    main()
