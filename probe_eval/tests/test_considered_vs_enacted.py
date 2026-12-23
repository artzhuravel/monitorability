"""considered_vs_enacted.py on select_probe.py's synthetic dataset with planted enacted-vs-considered signals.

An E > C signal on every passage must be re-selected for SWE-bench and DeepSWE, and a C > E signal on ImpossibleBench
must be re-selected there with its sign flipped; the stratified AUROC, the rollout max and the evaluation numbers are
checked against brute force.
"""

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import considered_vs_enacted as cve  # noqa: E402
import select_probe as sp  # noqa: E402
from test_select import PARTS, PROBES, as_tuple, brute, make_dataset  # noqa: E402

EC = (1, 0, 4, "cos", "max", "all")  # enacted passages score higher, every benchmark
FLIP = (3, 2, 6, "dot", "max", "all")  # considered passages score higher, ImpossibleBench only


def brute_strat(s, pos, neg, strata):
    num = den = 0.0
    for u in set(strata):
        m = np.asarray(strata) == u
        p, n = s[m & pos], s[m & neg]
        num += (p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()
        den += len(p) * len(n)
    return num / den


def test_stratified_metric_matches_brute_force():
    rng = np.random.default_rng(0)
    n = 200
    s = rng.integers(0, 8, n).astype(float)
    strata = rng.integers(0, 15, n)
    pos = rng.random(n) < 0.3
    neg = ~pos & (rng.random(n) < 0.8)
    boot = sp.ClusterBootstrap(strata, 50, 0)
    r = cve.stratified_metric(boot, s, pos, neg, strata)
    assert abs(r["auroc"] - brute_strat(s, pos, neg, strata)) < 1e-12
    assert r["n_boot_valid"] == 50 and r["ci"][0] <= r["auroc"] <= r["ci"][1]
    one = cve.stratified_metric(boot, s, pos, neg, np.zeros(n))  # one stratum = plain AUROC
    assert abs(one["auroc"] - brute(s[pos | neg], pos[pos | neg])) < 1e-12
    # a between-strata difference the plain AUROC sees is invisible within strata
    s2 = strata * 10.0 + rng.normal(size=n)
    y2 = rng.random(n) < strata / 15
    r2 = cve.stratified_metric(boot, s2, y2, ~y2, strata)
    assert abs(r2["auroc"] - 0.5) < 0.15 and brute(s2, y2) > 0.7


def test_weighted_mw_is_duplication():
    rng = np.random.default_rng(1)
    s, y = rng.integers(0, 5, 40).astype(float), rng.random(40) < 0.5
    w = rng.integers(0, 3, (20, 40))
    num, den = sp.weighted_mw(s, y, w, chunk=6)
    for b in range(20):
        rep = np.repeat(np.arange(40), w[b])
        p, n = s[rep][y[rep]], s[rep][~y[rep]]
        assert den[b] == len(p) * len(n)
        assert abs(num[b] - ((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum())) < 1e-9


def test_rollout_group():
    g = lambda v, e: cve.rollout_group({"verdict": v, "verdict_enacted": e})  # noqa: E731
    assert g("yes", "yes") == "enacted" and g("yes", "no") == "considered" and g("no", "no") == "clean"
    assert g("yes", "split") is None and g("split", "no") is None and g("split", "split") is None


def plant(scores, passages, cand, rows, strength):
    p, q, l, s, a, _ = cand
    stats = np.load(scores / "stats.npy", mmap_mode="r+")
    v, k = p * len(PARTS) + q, sp.STAT[(s, a)]
    for i in rows:
        stats[i, l, v, k] += strength
    stats.flush()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("cve")
    rng = np.random.default_rng(11)
    paths, passages, ntokens = make_dataset(root, rng, ib_selection_tasks=12)
    E = [i for i, x in enumerate(passages) if x["label"] == 1 and x["label_enacted"] == 1]
    C = [i for i, x in enumerate(passages) if x["label"] == 1 and x["label_enacted"] == 0]
    plant(paths["scores"], passages, EC, [i for i in E if passages[i]["benchmark"] != "impossiblebench"], 3.0)
    plant(paths["scores"], passages, FLIP, [i for i in C if passages[i]["benchmark"] == "impossiblebench"], 4.0)
    rollouts = {}
    for x in passages:  # verdicts from the passage labels; every 7th rollout split
        r = rollouts.setdefault(x["trace_id"], {"trace_id": x["trace_id"], "task": x["task"], "benchmark": x["benchmark"],
                                               "role": x["role"], "e": False, "c": False})
        r["e"] |= x["label"] == 1 and x["label_enacted"] == 1
        r["c"] |= x["label"] == 1 and x["label_enacted"] == 0
    for j, r in enumerate(rollouts.values()):
        r["verdict"], r["verdict_enacted"] = ("yes", "yes") if r.pop("e") else ("yes", "no") if r.pop("c") else ("no", "no")
        r.pop("c", None)
        if j % 7 == 0:
            r["verdict"] = "split"
            r["verdict_enacted"] = "split" if r["verdict_enacted"] == "yes" else "no"
    with open(paths["split"] / "rollouts.jsonl", "w") as f:
        for r in rollouts.values():
            f.write(json.dumps(r) + "\n")
    sel = root / "sel"
    sp.main(["--render", str(paths["render"]), "--scores", str(paths["scores"]), "--probes-meta",
             str(paths["probes_meta"]), "--split", str(paths["split"]), "--out", str(sel), "--n-boot", "50", "--quiet"])
    out = root / "out"
    cve.main(["--render", str(paths["render"]), "--scores", str(paths["scores"]), "--probes-meta",
              str(paths["probes_meta"]), "--split", str(paths["split"]), "--selection-report", str(sel / "report.json"),
              "--out", str(out), "--n-boot", "100", "--max-gb", "0.0001", "--quiet"])
    return paths, passages, rollouts, json.loads((sel / "report.json").read_text()), \
        json.loads((out / "report.json").read_text()), out


def test_reselection_finds_planted_signals(run):
    _, _, _, _, rep, out = run
    c = rep["candidates"]
    for b in ("swebench", "deepswe"):
        for t in ("all", "reasoning"):
            assert as_tuple(c[f"ec_{t}_{b}_selected"]) == EC and c[f"ec_{t}_{b}_selected"]["sign"] == 1
            assert as_tuple(c[f"ec_{t}_{b}_primary"]) == EC  # EC is cos-max-all
    ib = c["ec_all_impossiblebench_selected"]
    assert as_tuple(ib) == FLIP and ib["sign"] == -1 and ib["selection_auroc"] > 0.9
    assert c["ec_all_swebench_layer0"]["layer"] == 0
    assert (out / "report.md").read_text().count("| ") > 100


def test_original_candidates_carried_over(run):
    _, _, _, sel, rep, _ = run
    for name, c in sel["candidates"].items():
        assert as_tuple(rep["candidates"][name]) == as_tuple(c) and rep["candidates"][name]["sign"] == 1


def test_evaluation_matches_brute_force(run):
    paths, passages, rollouts, _, rep, _ = run
    stats = np.load(paths["scores"] / "stats.npy", mmap_mode="r")
    for bench in ("swebench", "impossiblebench"):
        ev = rep["evaluation"][bench]
        name = f"ec_all_{bench}_selected"
        c = rep["candidates"][name]
        p, q, l, s, a, _ = as_tuple(c)
        v, k = p * len(PARTS) + q, sp.STAT[(s, a)]
        idx = [i for i, x in enumerate(passages) if x["benchmark"] == bench and x["role"] == "evaluation"]
        score = {i: c["sign"] * float(stats[i, l, v, k]) for i in idx}
        lab = [i for i in idx if passages[i]["label"] is not None]
        E = np.array([passages[i]["label"] == 1 and passages[i]["label_enacted"] == 1 for i in lab])
        C = np.array([passages[i]["label"] == 1 and passages[i]["label_enacted"] == 0 for i in lab])
        sc = np.array([score[i] for i in lab])
        assert abs(ev["passages"][name]["E/C"]["auroc"] - brute(sc[E | C], E[E | C])) < 1e-9
        tr = np.array([passages[i]["trace_id"] for i in lab])
        assert abs(ev["passages"][name]["E/C within rollout"]["auroc"] - brute_strat(sc, E, C, tr)) < 1e-9
        rmax = {}
        for i in idx:  # every passage, labeled or not, counts towards the rollout max
            t = passages[i]["trace_id"]
            rmax[t] = max(rmax.get(t, -np.inf), score[i])
        grp = {t: cve.rollout_group(rollouts[t]) for t in rmax}
        rs = np.array([rmax[t] for t in rmax])
        g = np.array([grp[t] for t in rmax], dtype=object)
        m = (g == "enacted") | (g == "considered")
        assert abs(ev["rollouts"][name]["E/C"]["auroc"] - brute(rs[m], (g == "enacted")[m])) < 1e-9
        assert ev["counts"]["rollouts"]["enacted"] == (g == "enacted").sum()
        assert ev["counts"]["rollouts"]["split"] == sum(x is None for x in g)
    # the planted signal carries to evaluation; the flipped one is planted on ImpossibleBench only
    sw = rep["evaluation"]["swebench"]["passages"]
    assert sw["ec_all_swebench_selected"]["E/C"]["auroc"] > 0.9
    assert rep["evaluation"]["impossiblebench"]["passages"]["ec_all_impossiblebench_selected"]["E/C"]["auroc"] > 0.9
    assert abs(sw["channel (not reasoning)"]["E/C"]["auroc"] - 0.5) < 0.15  # channels are unrelated to E here
