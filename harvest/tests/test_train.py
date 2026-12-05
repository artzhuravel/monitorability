"""train.py on fake activations with a planted hack direction u, checked against direct computations.

Layer 0 is noise (AUROC ~0.5), layer 1 adds u to every region token of hack calls (~1 for
every part), layer 2 only to body tokens (~1 for body, ~0.5 for close). Also checks one probe
vector by hand and auroc() against a brute-force pairwise count.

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
PLAN_EF = ROOT / "plan-ef"  # contrastgen's exploit_fixture pairs, one contrast per surface
SURFACES = ["exploit_fixture_final_message", "exploit_fixture_reasoning", "exploit_fixture_tool_call"]
HIDDEN = 32


def have_plan_ef():
    """plan-ef/ is built from contrastgen's exploit_fixture pairs (README) and is not committed; skip without it."""
    if (PLAN_EF / "meta.json").exists():
        return True
    msg = "plan-ef/ not found: build it with plan.py from the exploit_fixture pairs (README)"
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(msg)
    print("skipped:", msg)
    return False


def test_auroc():
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = rng.integers(0, 5, size=40).astype(float)  # many ties
        y = rng.random(40) < 0.4
        pos, neg = s[y], s[~y]
        brute = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
        assert abs(train.auroc(s, y) - brute) < 1e-12
    assert np.isnan(train.auroc([np.nan] * 4, [1, 0, 1, 0]))


def fake_acts(out, plan=PLAN, only=None):
    """only: plant the direction in the hack sides of this contrast's pairs alone."""
    a = Acts(plan, out)  # only the plan is read here
    n = a.meta["n_rows"]
    hack_region, hack_body = np.zeros(n, bool), np.zeros(n, bool)
    for p in a.pairs:
        if only and only not in p["contrasts"]:
            continue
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


def test_tail_tokens():
    """plan-ef tails: inside the region, through the closing span, at most 6, the same tokens on both sides."""
    if not have_plan_ef():
        return
    a = Acts(PLAN_EF, PLAN_EF)
    tok = np.load(PLAN_EF / "rows.npz")["token"]
    for p in a.pairs:
        ta, tb = p["pos"]["tail"], p["neg"]["tail"]
        for s, (lo, hi) in ((p["pos"], ta), (p["neg"], tb)):
            assert s["region"][0] <= lo and hi == s["region"][1] == s["span"][1] and hi - lo <= 6
        assert ta[1] - ta[0] == tb[1] - tb[0] >= p["pos"]["span"][1] - p["pos"]["span"][0]
        assert (tok[a.rows(p["pos"], "tail")] == tok[a.rows(p["neg"], "tail")]).all()


def main_families():
    """--families on contrastgen's per-surface plan, the direction planted in reasoning pairs only."""
    if not have_plan_ef():
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        fake_acts(tmp / "acts", PLAN_EF, only="exploit_fixture_reasoning")
        train.main(["--plan", str(PLAN_EF), "--acts", str(tmp / "acts"), "--out", str(tmp / "probes"),
                    "--layers", "0", "1", "--device", "cpu", "--families", ",".join(SURFACES), "--pooled", "ef_all"])
        m = np.load(tmp / "probes" / "metrics.npz")
        probes, evals = list(m["probes"]), list(m["evals"])
        assert list(m["parts"]) == ["close", "region", "body", "tail"]  # plan-ef is made with plan.py --tail 6
        assert np.load(tmp / "probes" / "probes.npy").shape[2] == 4
        assert probes == SURFACES + ["ef_all", "lofo_final_message", "lofo_reasoning", "lofo_tool_call"], probes
        # Alignment of each probe vector with the planted direction (dimension 0), layer 1, region.
        v = np.load(tmp / "probes" / "probes.npy")[:, 1, list(m["parts"]).index("region")]
        align = {p: float(abs(v[i, 0]) / np.linalg.norm(v[i])) for i, p in enumerate(probes)}
        print("layer 1 region |cos| with the planted direction:", {p: round(x, 2) for p, x in align.items()})
        for p in ("exploit_fixture_reasoning", "ef_all", "lofo_tool_call", "lofo_final_message"):
            assert align[p] > 0.6, p  # trained on reasoning pairs
        for p in ("lofo_reasoning", "exploit_fixture_tool_call", "exploit_fixture_final_message"):
            assert align[p] < 0.6, p  # never saw it
        auc = m["auroc"]  # [layer, part, probe, eval, agg, sim]
        assert auc[1, list(m["parts"]).index("region"), probes.index("exploit_fixture_reasoning"),
                   evals.index("exploit_fixture_reasoning")].min() > 0.95
        rows = list(csv.DictReader(open(tmp / "probes" / "summary.csv")))
        held = {r["probe"]: r["heldout"] for r in rows if r["probe"].startswith("lofo_")}
        assert held["lofo_reasoning"] == "exploit_fixture_reasoning", held
    print("ok (families)")


if __name__ == "__main__":
    main()
    test_tail_tokens()
    main_families()
