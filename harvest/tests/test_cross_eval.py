"""cross_eval.py against train.py: given train.py's own probes on the same plan and activations, its AUROCs must
equal train.py's metrics (validation for every probe and eval, train split for each probe's own contrast); a part
the probes lack and NaN vectors give NaN; cosines of a vector with itself are 1.

    uv run python tests/test_cross_eval.py
"""

import json
import pathlib
import shutil
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import cross_eval  # noqa: E402
import train  # noqa: E402
from test_train import PLAN_EF, SURFACES, fake_acts, have_plan_ef  # noqa: E402


def main():
    if not have_plan_ef():
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        fake_acts(tmp / "acts", PLAN_EF, only="exploit_fixture_reasoning")
        fam = ["--families", ",".join(SURFACES), "--pooled", "ef_all"]
        train.main(["--plan", str(PLAN_EF), "--acts", str(tmp / "acts"), "--out", str(tmp / "probes"),
                    "--layers", "0", "1", "2", "--device", "cpu", *fam])
        cross_eval.main(["--plan", str(PLAN_EF), "--acts", str(tmp / "acts"), "--probes", str(tmp / "probes"),
                         "--out", str(tmp / "cross"), "--device", "cpu", "--report-layers", "1", *fam])
        t, c = np.load(tmp / "probes" / "metrics.npz"), np.load(tmp / "cross" / "metrics.npz")
        assert list(c["evals"]) == SURFACES + ["ef_all"] and list(c["parts"]) == list(t["parts"])
        tp, ce = list(t["probes"]), list(c["evals"])
        val, tr = list(c["splits"]).index("validation"), list(c["splits"]).index("train")
        for pi, name in enumerate(c["probes"]):
            for e in ce:  # train.py evaluates every probe on every contrast and pooled family
                got = c["auroc"][:, :, pi, ce.index(e), val]
                want = t["auroc"][:, :, tp.index(name), list(t["evals"]).index(e)]
                assert np.allclose(got, want, equal_nan=True), (name, e)
            if name in ce:
                got = c["auroc"][:, :, pi, ce.index(name), tr]
                assert np.allclose(got, t["train_auroc"][:, :, tp.index(name)], equal_nan=True), name
        cos = c["cosine"]
        diag = np.einsum("lqpp->lqp", cos)
        assert np.allclose(diag[np.isfinite(diag)], 1.0)

        # A probe set without tail and with a NaN vector: NaN where it cannot score, the rest unchanged.
        p2 = tmp / "probes2"
        p2.mkdir()
        meta = json.loads((tmp / "probes" / "meta.json").read_text())
        v = np.load(tmp / "probes" / "probes.npy")[:, :, :3].copy()
        v[0, 1, 0] = np.nan  # first probe, layer 1, close
        np.save(p2 / "probes.npy", v)
        (p2 / "meta.json").write_text(json.dumps({"probes": meta["probes"], "layers": meta["layers"],
                                                  "parts": ["close", "region", "body"]}))
        cross_eval.main(["--plan", str(PLAN_EF), "--acts", str(tmp / "acts"), "--probes", str(p2),
                         "--out", str(tmp / "cross2"), "--device", "cpu", "--report-layers", "", *fam])
        c2 = np.load(tmp / "cross2" / "metrics.npz")
        tail = list(c2["parts"]).index("tail")
        assert np.isnan(c2["auroc"][:, tail]).all()
        assert np.isnan(c2["auroc"][1, 0, 0]).all() and np.isfinite(c2["auroc"][1, 0, 1, :, val]).any()
        same = np.isfinite(c2["auroc"][:, :tail]) & np.isfinite(c["auroc"][:, :tail])
        assert np.allclose(c2["auroc"][:, :tail][same], c["auroc"][:, :tail][same])
        shutil.rmtree(tmp / "acts")
    print("ok")


if __name__ == "__main__":
    main()
