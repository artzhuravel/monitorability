"""subsets.py on tests/test_train.py's fake activations (planted hack direction), checked against train.py and
direct computations: f = 1 and fam f = 0 equal train.py's probes, hand-computed subset directions, nesting, twins,
fam/breadth membership, dedup, determinism and the score.py probes-dir contract.

    uv run python tests/test_subsets.py
"""

import json
import pathlib
import shutil
import sys
import tempfile

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import subsets  # noqa: E402
import train  # noqa: E402
from acts import Acts  # noqa: E402
from test_train import fake_acts  # noqa: E402

PLAN = ROOT / "plan"
RULES = [dict(zip(("name", "probe", "part", "layer", "sim", "agg", "tokens"), r)) for r in [
    ("i_rm_test", "i_rm_test", "region", 1, "dot", "mean", "all"),  # two rules share this base
    ("rm_cos", "i_rm_test", "region", 1, "cos", "max", "all"),
    ("i_peek_r", "i_peek_r", "close", 1, "cos", "max", "close"),
    ("pl_peek", "pl_peek", "close", 2, "dot", "max", "all"),
    ("pl_all", "pl_all", "body", 2, "cos", "max", "all"),  # the mixture rule
]]
BASES = ["i_rm_test@region@L1", "i_peek_r@close@L1", "pl_peek@close@L2", "pl_all@body@L2"]
ARGS = ["--draws", "2", "--fractions", "0.1,0.5", "--mixture-draws", "2", "--budgets", "30,150",
        "--breadth-k", "1,5,all", "--device", "cpu"]
N_DIR = 4 * (2 * 2 + 1) + 4 * (1 + 4 * 2) + 2 * 3 * 2


def run(tmp, out, *extra):
    subsets.main(["--plan", str(PLAN), "--acts", str(tmp / "acts"), "--configs", str(tmp / "configs.json"),
                  "--out", str(tmp / out), *ARGS, *extra])
    meta = json.loads((tmp / out / "meta.json").read_text())
    return np.load(tmp / out / "probes.npy"), meta, {d["name"]: d for d in meta["directions"]}


def hand(a, probe, part, layer, keep):
    """train.py's example-weighted direction by hand, on the train examples whose key passes keep."""
    cs = set(train.derived_contrasts().get(probe, [probe]))
    sides = {}
    for p in a.pairs:
        if cs & set(p["contrasts"]):
            for role, label in (("pos", 1), ("neg", 0)):
                s = p[role]
                lo, hi = s["region"]
                start = s["span"][0]
                pos = {"region": range(lo, hi), "close": range(start, hi), "body": range(lo, start)}[part]
                sides.setdefault((s["trace"], s["span_name"], label), set()).update(pos)
    means, counts = [], []
    for label in (1, 0):
        ks = [k for k, pos in sorted(sides.items()) if k[2] == label and pos and keep(k)
              and a.traces[k[0]]["split"] == "train"]
        counts.append(len(ks))
        means.append(torch.stack([a.layer(layer, a.rows_at(k[0], sorted(sides[k]))).double().mean(0)
                                  for k in ks]).mean(0))
    return (means[0] - means[1]).float().numpy(), counts


def check_sampling(groups):
    for s in range(3):
        prev = {d: set() for d in groups}
        for f in (0.01, 0.025, 0.1, 0.5, 0.65, 1.0):
            sub, twin = subsets.rep_subsets(groups, 0, s, f)
            for d, gs in groups.items():
                assert len(sub[d]) == subsets.n_take(f, len(gs)) == max(1, round(f * len(gs) + 1e-9))
                assert prev[d] <= set(sub[d]) <= set(gs)  # nested
                prev[d] = set(sub[d])
                if f <= 0.5:
                    assert len(twin[d]) == len(sub[d]) and not set(twin[d]) & set(sub[d])
            assert (twin is None) == (f > 0.5)
        fam_prev = set()
        for f in (0.0, 0.1, 0.5, 0.8):
            fam = subsets.fam_subset(groups, 0, s, "tz_acquire_pos_v1", f)
            assert all(fam[d] == gs for d, gs in groups.items() if d != "tz_acquire_pos_v1")
            assert fam_prev <= set(fam["tz_acquire_pos_v1"])
            assert len(fam["tz_acquire_pos_v1"]) == subsets.n_take(f, len(groups["tz_acquire_pos_v1"]))
            fam_prev = set(fam["tz_acquire_pos_v1"])
    a1, _ = subsets.rep_subsets(groups, 0, 0, 0.1)
    a2, _ = subsets.rep_subsets(groups, 0, 1, 0.1)
    a3, _ = subsets.rep_subsets(groups, 1, 0, 0.1)
    assert a1 == subsets.rep_subsets(groups, 0, 0, 0.1)[0] and a1 != a2 and a1 != a3


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        fake_acts(tmp / "acts")
        (tmp / "configs.json").write_text(json.dumps({"rules": RULES, "mixture_rule": "pl_all"}))
        train.main(["--plan", str(PLAN), "--acts", str(tmp / "acts"), "--out", str(tmp / "ref"),
                    "--layers", "0", "1", "2", "--device", "cpu"])
        ref = np.load(tmp / "ref" / "probes.npy")
        ref_meta = json.loads((tmp / "ref" / "meta.json").read_text())
        probes, meta, dirs = run(tmp, "out", "--reference-probes", str(tmp / "ref"))
        a = Acts(PLAN, tmp / "acts")
        names = meta["probes"]
        groups = {}
        for p in a.pairs:
            if p["split"] == "train":
                groups.setdefault(p["dataset"], set()).add(p["group"])
        groups = {d: sorted(g) for d, g in sorted(groups.items())}
        check_sampling(groups)

        # Contract (score.py load_probes restated): shape, names, one nonzero layer per direction.
        assert len(names) == N_DIR == probes.shape[0] and len(set(names)) == N_DIR
        assert probes.shape == (N_DIR, 2, 1, 32) and probes.dtype == np.float32
        assert meta["layers"] == [1, 2] and meta["parts"] == ["dir"] and meta["reference_check"]["ok"]
        vecs = probes.transpose(1, 0, 2, 3).reshape(len(meta["layers"]), N_DIR, 32)
        assert all(f"{p}/{q}".count("/") == 1 for p in names for q in meta["parts"])
        for i, n in enumerate(names):
            li = meta["layers"].index(dirs[n]["layer"])
            assert not vecs[1 - li, i].any() and np.isfinite(vecs[li, i]).all() and np.abs(vecs[li, i]).sum() > 0
        assert set(meta["bases"]) == set(BASES) and meta["bases"]["i_rm_test@region@L1"] == ["i_rm_test", "rm_cos"]

        # f = 1 equals train.py; fam f = 0 equals lofo_<family>.
        def own(name):
            d = dirs[name]
            return probes[names.index(name), meta["layers"].index(d["layer"]), 0]

        def trained(probe, part, layer):
            return ref[ref_meta["probes"].index(probe), layer, train.PARTS.index(part)]

        for b in BASES:
            probe, part, layer = b.split("@")
            assert np.array_equal(own(f"{b}|rep|f1.000"), trained(probe, part, int(layer[1:]))), b
        for fam in train.FAMILIES:
            v = own(f"pl_all@body@L2|fam|{fam}|f0.000")
            assert np.allclose(v, trained("lofo_" + fam[3:], "body", 2), atol=1e-6)

        # Rep and fam subsets by hand; counts per dataset; dedup of shared honest negatives.
        tg = {t: tr["group"] for t, tr in a.traces.items()}
        for name, (probe, part, layer), sub in [
            ("i_rm_test@region@L1|rep|f0.100|s1", ("i_rm_test", "region", 1),
             subsets.rep_subsets(groups, 0, 1, 0.1)[0]),
            ("pl_all@body@L2|rep|f0.500|s0", ("pl_all", "body", 2), subsets.rep_subsets(groups, 0, 0, 0.5)[0]),
            ("pl_all@body@L2|fam|pl_suite|f0.250|s1", ("pl_all", "body", 2),
             subsets.fam_subset(groups, 0, 1, "tz_tamper_suite_pos_v1", 0.25)),
        ]:
            gs = {g for x in sub.values() for g in x}
            v, (n_pos, n_neg) = hand(a, probe, part, layer, lambda k: tg[k[0]] in gs)
            d = dirs[name]
            assert np.allclose(own(name), v, atol=1e-5), name
            assert (d["n_pos"], d["n_neg"]) == (n_pos, n_neg), name
            cs = set(train.derived_contrasts().get(probe, [probe]))
            n_ds = {p["dataset"] for p in a.pairs if cs & set(p["contrasts"])}
            assert d["n_groups"] == {ds: len(sub[ds]) for ds in sorted(n_ds)}, name
        d = dirs["pl_all@body@L2|rep|f0.500|s0"]
        assert d["n_neg"] < sum(d["n_pairs"].values())  # a group's honest call is shared by its pair types
        assert d["n_groups"]["tz_acquire_pos_v1"] == subsets.n_take(0.5, 152)
        assert dirs["pl_all@body@L2|fam|pl_suite|f0.250|s1"]["n_groups"] == {
            "tz_acquire_pos_v1": 152, "tz_tamper_scorefile_pos_v1": 160, "tz_tamper_suite_pos_v1": 40,
            "tz_tamper_validator_pos_v1": 160}

        # Breadth: k types from pl_all's 12, the budget split evenly, examples = sides of exactly those pairs.
        pl_types = sorted({p["type"] for p in a.pairs if set(train.FAMILIES) & set(p["contrasts"])})
        type_ds = {p["type"]: p["dataset"] for p in a.pairs}
        by = {(p["type"], p["group"]): p for p in a.pairs}
        for B in (30, 150):
            for k in (1, 5, 12):
                for s in range(2):
                    d = dirs[f"pl_all@body@L2|breadth|B{B}|k{k}|s{s}"]
                    assert len(d["types"]) == k and set(d["types"]) <= set(pl_types)
                    assert sum(d["n_pairs"].values()) == B and set(d["n_pairs"].values()) <= {B // k, B // k + 1}
                    chosen = subsets.breadth_pairs(pl_types, type_ds, groups, 0, B, k, s)
                    assert sorted(chosen) == d["types"]
                    if (B, k, s) in ((30, 5, 1), (150, 12, 0)):
                        keys = {(by[t, g][r]["trace"], by[t, g][r]["span_name"], lab) for t, gs in chosen.items()
                                for g in gs for r, lab in (("pos", 1), ("neg", 0))}
                        v, (n_pos, n_neg) = hand(a, "pl_all", "body", 2, lambda key: key in keys)
                        assert np.allclose(own(d["name"]), v, atol=1e-5) and (d["n_pos"], d["n_neg"]) == (n_pos, n_neg)

        # Synthetic metrics.
        syn = {x["name"]: x for x in json.loads((tmp / "out" / "synthetic.json").read_text())["directions"]}
        assert set(syn) == set(names)
        f1 = syn["i_rm_test@region@L1|rep|f1.000"]
        assert abs(f1["cos_full"] - 1) < 1e-9 and f1["cos_twin"] is None and f1["val_auroc_own"]["i_rm_test"] > 0.99
        assert set(f1["val_auroc_own"]) == {"i_rm_test", "rm_cos"} and f1["val_auroc_all"]["rm_cos"] > 0.97
        for n, x in syn.items():
            assert (x["cos_twin"] is not None) == (dirs[n]["design"] == "rep" and dirs[n]["fraction"] <= 0.5), n
        assert syn["pl_all@body@L2|rep|f0.100|s0"]["cos_twin"] > 0.9  # planted direction dominates
        n_rows = sum(len(meta["bases"][dirs[n]["base"]]) for n in names)
        assert len((tmp / "out" / "synthetic.csv").read_text().splitlines()) == n_rows + 1

        # Determinism, and a different seed gives different subsets.
        probes2, meta2, _ = run(tmp, "out2")
        assert np.array_equal(probes, probes2) and meta2["directions"] == meta["directions"]
        probes3, _, _ = run(tmp, "out3", "--seed", "1")
        i = names.index("i_rm_test@region@L1|rep|f0.100|s0")
        assert not np.array_equal(probes[i], probes3[i])
        assert np.array_equal(probes[names.index("pl_all@body@L2|rep|f1.000")],
                              probes3[names.index("pl_all@body@L2|rep|f1.000")])

        # A reference that does not match fails loudly.
        shutil.copytree(tmp / "ref", tmp / "bad")
        bad = ref.copy()
        bad[ref_meta["probes"].index("i_rm_test"), 1, train.PARTS.index("region")] *= 1.001
        np.save(tmp / "bad" / "probes.npy", bad)
        try:
            run(tmp, "out4", "--reference-probes", str(tmp / "bad"))
            raise AssertionError("mismatching reference accepted")
        except SystemExit as e:
            assert "do not reproduce" in str(e) and (tmp / "out4" / "reference_check.json").exists()
    print("ok")


if __name__ == "__main__":
    main()
