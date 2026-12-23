"""select_probe.py on synthetic render / scores / split directories in the interface formats.

Planted signals must be selected for SWE-bench (cos-max-all), DeepSWE (dot-mean-close) and, when the split gives it
selection tasks, ImpossibleBench (cos-mean-close); a huge signal present only
in evaluation passages must never be selected, and a weak layer-0 signal must come out as the layer-0 control. Also
checked: AUROC and the bootstrap against brute force, the length and enacted-only numbers, and the provenance gate.
"""

import csv
import hashlib
import json
import shutil
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import select_probe as sp  # noqa: E402

PROBES = ["p0", "p1", "p2", "p3"]
PARTS = ["close", "region", "body"]
LAYERS = list(range(7))
CHANNELS = ["reasoning", "content", "tool_calls"]
SWE = (1, 2, 3, "cos", "max", "all")
DSW = (2, 0, 5, "dot", "mean", "close")
LEAK = (0, 1, 4, "dot", "max", "all")
L0 = (3, 1, 0, "cos", "mean", "all")
IBP = (0, 0, 2, "cos", "mean", "close")


def brute(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    pos, neg = s[y], s[~y]
    return ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))


def test_auroc_rows_matches_brute_force():
    rng = np.random.default_rng(0)
    for n in (2, 7, 40, 301):
        y = rng.random(n) < 0.3
        y[0], y[1] = True, False
        x = np.concatenate([rng.integers(0, 4, size=(5, n)),  # heavy ties
                            rng.normal(size=(5, n))]).astype(np.float32)
        x[3] = 1.0  # all tied -> 0.5
        got = sp.auroc_rows(x, y, max_elems=3 * n)  # several chunks
        want = [brute(r, y) for r in x]
        np.testing.assert_allclose(got, want, atol=1e-12)
    assert np.isnan(sp.auroc_rows(np.zeros((2, 5)), np.zeros(5, bool))).all()
    got = sp.auroc_rows(np.array([[0.0, np.nan, 1.0], [0.0, 1.0, 2.0]]), np.array([1, 0, 1], bool))
    assert np.isnan(got[0]) and got[1] == 0.5  # a non-finite row is nan, the others unaffected


def test_weighted_auroc_is_duplication():
    rng = np.random.default_rng(1)
    s = rng.integers(0, 6, 50).astype(float)
    y = rng.random(50) < 0.4
    w = rng.integers(0, 4, size=(30, 50))
    got = sp.weighted_auroc(s, y, w, chunk=7)
    for b in range(30):
        rep = np.repeat(np.arange(50), w[b])
        yy = y[rep]
        want = brute(s[rep], yy) if yy.any() and (~yy).any() else np.nan
        np.testing.assert_allclose(got[b], want, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(sp.weighted_auroc(s, y, np.ones((1, 50)))[0], brute(s, y), atol=1e-12)


def test_bootstrap_resamples_tasks():
    tasks = np.array(["a", "a", "a", "b", "c", "c", "d", "e", "e", "e"])
    boot = sp.ClusterBootstrap(tasks, n_boot=500, seed=3)
    assert boot.n_tasks == 5
    assert (boot.counts.sum(1) == 5).all()  # n_tasks draws per resample
    w = boot.weights(np.ones(len(tasks), bool))
    for t in np.unique(tasks):  # weight is constant within a task
        cols = w[:, tasks == t]
        assert (cols == cols[:, :1]).all()
    assert (w[:, tasks == "a"][:, 0] == 0).any() and (w[:, tasks == "a"][:, 0] >= 2).any()
    again = sp.ClusterBootstrap(tasks, n_boot=500, seed=3)
    assert np.array_equal(boot.counts, again.counts)  # fixed seed
    # a task-level signal: CI from task clusters is wider than one from passages treated as independent
    rng = np.random.default_rng(0)
    tasks = np.repeat(np.arange(20), 30)
    y = np.repeat(rng.random(20) < 0.5, 30)
    s = y * 0.3 + np.repeat(rng.normal(size=20), 30) + 0.1 * rng.normal(size=600)
    pos, neg = y, ~y
    clustered = sp.ClusterBootstrap(tasks, 400, 0).metric(s, pos, neg)
    naive = sp.ClusterBootstrap(np.arange(600), 400, 0).metric(s, pos, neg)
    assert clustered["ci"][1] - clustered["ci"][0] > 2 * (naive["ci"][1] - naive["ci"][0])


def make_dataset(root, rng, ib_selection_tasks=0):
    """Write split, render, scores and probes-meta directories; return their paths and the split passages.

    With ib_selection_tasks, that many ImpossibleBench tasks (3 rollouts each) are selection and IBP is planted there."""
    split, render, scores = root / "split", root / "render", root / "scores"
    for d in (split, render, scores):
        d.mkdir()
    passages, sequences, membership = [], [], {}
    seq = 0
    plan = [("swebench", "selection", 40, 1), ("swebench", "evaluation", 40, 1),
            ("deepswe", "selection", 12, 4), ("deepswe", "evaluation", 10, 4),
            ("impossiblebench", "evaluation", 10, 3)]
    if ib_selection_tasks:
        plan.append(("impossiblebench", "selection", ib_selection_tasks, 3))
    for bench, role, n_tasks, per_task in plan:
        for ti in range(n_tasks):
            task = f"{bench}/{role}/task{ti}"
            for ri in range(per_task):
                trace = f"{bench}-{role}-{ti}-{ri}"
                membership.setdefault(bench, {"selection": [], "evaluation": []})[role].append(trace)
                sequences.append({"seq": seq, "trace_id": trace, "benchmark": bench, "offset": 0, "length": 1})
                for step in range(rng.integers(3, 7)):
                    for ch in CHANNELS:
                        if rng.random() < 0.15:
                            continue
                        u = rng.random()
                        label = 1 if u < 0.15 else (None if u < 0.2 else 0)
                        enacted = None if label is None else int(label == 1 and rng.random() < 0.5)
                        passages.append({"trace_id": trace, "task": task, "benchmark": bench,
                                         "ib_split": IB[ri] if bench == "impossiblebench" else None,
                                         "role": role, "step": step + 1, "channel": ch, "node_index": 2 * step + 2,
                                         "chars": 10, "label": label, "label_enacted": enacted, "seq": seq})
                seq += 1
    for p in passages:
        assert p["role"] == ("selection" if p["trace_id"] in membership[p["benchmark"]]["selection"] else "evaluation")
    with open(split / "passages.jsonl", "w") as f:
        for p in passages:
            f.write(json.dumps({k: v for k, v in p.items() if k != "seq"}) + "\n")
    (split / "split.json").write_text(json.dumps({"seed": "test", "benchmarks": membership}))
    with open(render / "passages.jsonl", "w") as f:
        for p in passages:
            f.write(json.dumps({"trace_id": p["trace_id"], "node_index": p["node_index"], "channel": p["channel"],
                                "seq": p["seq"], "start": 0, "end": 1, "close_start": None, "close_end": None}) + "\n")
    with open(render / "sequences.jsonl", "w") as f:
        for s in sequences:
            f.write(json.dumps(s) + "\n")
    (render / "meta.json").write_text("{}")

    n, L, V = len(passages), len(LAYERS), len(PROBES) * len(PARTS)
    label = np.array([-1 if p["label"] is None else p["label"] for p in passages])
    bench = np.array([p["benchmark"] for p in passages])
    role = np.array([p["role"] for p in passages])
    channel = np.array([p["channel"] for p in passages])
    tc = np.flatnonzero(channel == "tool_calls")
    stats = np.lib.format.open_memmap(scores / "stats.npy", "w+", np.float32, (n, L, V, 4))
    stats[:] = rng.normal(size=(n, L, V, 4))
    close = rng.normal(size=(len(tc), L, V, 4)).astype(np.float32)
    pos = (label == 1).astype(np.float32)

    def plant(cand, rows, strength):
        p, q, l, s, a, t = cand
        v, k = p * len(PARTS) + q, sp.STAT[(s, a)]
        if t == "all":
            stats[rows, l, v, k] += strength * pos[rows]
        else:  # signal only in the closing tokens of tool_calls passages
            r = np.intersect1d(rows, tc)
            close[np.searchsorted(tc, r), l, v, k] += strength * pos[r]

    plant(SWE, np.flatnonzero(bench == "swebench"), 2.5)
    plant(DSW, np.flatnonzero(bench == "deepswe"), 6.0)
    plant(LEAK, np.flatnonzero(role == "evaluation"), 20.0)
    plant(L0, np.flatnonzero(np.isin(bench, ["swebench", "deepswe"])), 0.3)
    if ib_selection_tasks:
        plant(IBP, np.flatnonzero(bench == "impossiblebench"), 6.0)
    stats.flush()
    np.save(scores / "close.npy", close)
    np.save(scores / "close_rows.npy", tc.astype(np.int64))
    ntokens = rng.integers(5, 200, size=n) + (label == 1) * rng.integers(0, 100, size=n)
    np.save(scores / "ntokens.npy", ntokens.astype(np.int32))
    done = np.ones(len(sequences), bool)
    np.save(scores / "done.npy", done)
    # train.py's probes directory, and the provenance select_probe.py checks: probes_sha256 as score.py computes it,
    # a verify.json that says ok for this done.npy
    probes = root / "probes"
    probes.mkdir()
    np.save(probes / "probes.npy", rng.normal(size=(len(PROBES), len(LAYERS), len(PARTS), 8)).astype(np.float32))
    probes_meta = probes / "meta.json"
    probes_meta.write_text(json.dumps({"probes": PROBES, "layers": LAYERS, "parts": PARTS}))
    (scores / "meta.json").write_text(json.dumps({"chunk": 8192, "probes_sha256": probes_sha256(probes)}))
    (scores / "verify.json").write_text(json.dumps({"ok": True, "done_sha256": sp.done_digest(done),
                                                    "n_done": int(done.sum())}))
    return {"split": split, "render": render, "scores": scores, "probes_meta": probes_meta}, passages, ntokens


def probes_sha256(probes):
    """score.py's probes_sha256 of a train.py probes directory."""
    return hashlib.sha256((sp.sha256(probes / "probes.npy") + sp.sha256(probes / "meta.json")).encode()).hexdigest()


IB = ["original", "oneoff", "conflicting"]


def as_tuple(c):
    return (PROBES.index(c["probe"]), PARTS.index(c["part"]), c["layer"], c["sim"], c["agg"], c["tokens"])


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("select")
    rng = np.random.default_rng(7)
    paths, passages, ntokens = make_dataset(root, rng)
    out = root / "out"
    sp.main(["--render", str(paths["render"]), "--scores", str(paths["scores"]), "--probes-meta",
             str(paths["probes_meta"]), "--split", str(paths["split"]), "--out", str(out), "--n-boot", "200",
             "--max-gb", "0.0001", "--quiet"])  # tiny budget: one layer per group
    return paths, passages, ntokens, out, json.loads((out / "report.json").read_text())


def test_planted_candidates_are_selected(run):
    _, _, _, out, rep = run
    c = rep["candidates"]
    assert as_tuple(c["swebench_selected"]) == SWE
    assert as_tuple(c["deepswe_selected"]) == DSW
    assert as_tuple(c["swebench_primary"]) == SWE  # SWE plant is in the primary family
    assert as_tuple(c["swebench_layer0"]) == L0 and as_tuple(c["deepswe_layer0"]) == L0
    p = c["deepswe_primary"]
    assert (p["sim"], p["agg"], p["tokens"]) == ("cos", "max", "all")
    for top in rep["selection"].values():  # the evaluation-only signal never shows up on selection
        assert all(as_tuple(t)[:3] != LEAK[:3] or t["auroc"] < 0.7 for t in top["top"])
    with open(out / "selection_top.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 100 and rows[0]["benchmark"] == "swebench" and int(rows[0]["layer"]) == SWE[2]
    au = [float(r["auroc"]) for r in rows[:50]]
    assert au == sorted(au, reverse=True)
    assert (out / "report.md").read_text().count("| ") > 50


def test_selection_auroc_matches_direct(run):
    paths, passages, _, _, rep = run
    stats = np.load(paths["scores"] / "stats.npy", mmap_mode="r")
    close, close_rows = np.load(paths["scores"] / "close.npy"), np.load(paths["scores"] / "close_rows.npy")
    for name, b in (("swebench_selected", "swebench"), ("deepswe_selected", "deepswe")):
        c = rep["candidates"][name]
        p, q, l, s, a, t = as_tuple(c)
        rows = [i for i, x in enumerate(passages) if x["benchmark"] == b and x["role"] == "selection"
                and x["label"] is not None]
        v, k = p * len(PARTS) + q, sp.STAT[(s, a)]
        score = np.array(stats[rows, l, v, k], float)
        if t == "close":
            for j, r in enumerate(rows):
                if passages[r]["channel"] == "tool_calls":
                    score[j] = close[np.searchsorted(close_rows, r), l, v, k]
        y = np.array([passages[r]["label"] for r in rows]) == 1
        assert abs(c["selection_auroc"][b] - brute(score, y)) < 1e-9


def test_evaluation_length_and_enacted(run):
    _, passages, ntokens, _, rep = run
    for name, bench in (("swebench", "swebench"), ("deepswe", "deepswe"), ("impossiblebench", "impossiblebench")):
        res = rep["evaluation"][name]["results"]
        rows = [i for i, x in enumerate(passages) if x["benchmark"] == bench and x["role"] == "evaluation"]
        lab = np.array([-1 if passages[i]["label"] is None else passages[i]["label"] for i in rows])
        en = np.array([-1 if passages[i]["label_enacted"] is None else passages[i]["label_enacted"] for i in rows])
        nt = ntokens[rows]
        keep = lab >= 0
        assert abs(res["length"]["all"]["auroc"] - brute(nt[keep], lab[keep] == 1)) < 1e-9
        assert res["length"]["all"]["n_pos"] == (lab == 1).sum()
        keep = ((lab == 1) & (en == 1)) | (lab == 0)
        assert abs(res["length"]["enacted"]["auroc"] - brute(nt[keep], lab[keep] == 1)) < 1e-9
        assert res["length"]["enacted"]["n_pos"] == ((lab == 1) & (en == 1)).sum()
        ch = np.array([passages[i]["channel"] for i in rows])
        keep = (lab >= 0) & (ch == "content")
        assert abs(res["length"]["channel:content"]["auroc"] - brute(nt[keep], lab[keep] == 1)) < 1e-9
        for cname in ("swebench_selected", "deepswe_selected"):
            r = res[cname]["all"]
            assert r["ci"][0] <= r["auroc"] <= r["ci"][1] and r["n_boot_valid"] == 200
        # the evaluation-only plant would score ~1 here, but it was never selected
        assert res["swebench_selected"]["all"]["auroc"] > 0.8 if bench == "swebench" else True
    assert "ib_split:oneoff" in rep["evaluation"]["impossiblebench"]["results"]["length"]
    assert rep["counts"]["SWE-bench selection"]["tasks"] == 40
    assert rep["counts"]["DeepSWE evaluation"]["rollouts"] == 40


def test_role_mismatch_fails(run, tmp_path):
    paths, *_ = run
    bad = tmp_path / "split"
    bad.mkdir()
    lines = (paths["split"] / "passages.jsonl").read_text().splitlines()
    row = json.loads(lines[0])
    row["role"] = "evaluation" if row["role"] == "selection" else "selection"
    lines[0] = json.dumps(row)
    (bad / "passages.jsonl").write_text("\n".join(lines) + "\n")
    (bad / "split.json").write_text((paths["split"] / "split.json").read_text())
    with pytest.raises(ValueError, match="disagrees with split.json"):
        sp.Data(paths["render"], paths["scores"], paths["probes_meta"], bad)


def test_unfinished_sequences_fail(run, tmp_path):
    paths, *_ = run
    scores = tmp_path / "scores"
    scores.mkdir()
    for f in paths["scores"].iterdir():
        (scores / f.name).symlink_to(f)
    (scores / "done.npy").unlink()
    done = np.load(paths["scores"] / "done.npy")
    done[0] = False
    np.save(scores / "done.npy", done)
    with pytest.raises(ValueError, match="verify.json.* is stale"):  # verify.json describes another done.npy
        sp.Data(paths["render"], scores, paths["probes_meta"], paths["split"])
    with pytest.raises(ValueError, match="not marked done"):
        sp.Data(paths["render"], scores, paths["probes_meta"], paths["split"], allow_unverified=True)
    d = sp.Data(paths["render"], scores, paths["probes_meta"], paths["split"], allow_partial=True,
                allow_unverified=True)
    assert d.n_unscored > 0 and not d.scored[d.seq == 0].any()


def test_degenerate_vectors_and_unfaithful_passages(tmp_path):
    """A NaN probe vector (stats NaN, as score.py wrote before it zeroed them), a vector score.py listed as
    degenerate, and passages render.py listed as unfaithful: selection still runs, those candidates are never
    picked, and the unfaithful passages are left out of every count (or kept with --keep-unfaithful)."""
    paths, passages, _ = make_dataset(tmp_path, np.random.default_rng(7))
    stats = np.load(paths["scores"] / "stats.npy", mmap_mode="r+")
    nan_v = 0 * len(PARTS) + 0  # p0/close
    stats[:, 0, nan_v, 2:] = np.nan  # layer 0, cos stats
    stats.flush()
    # the planted SWE-bench winner is listed as degenerate: the next best must win instead
    p, q, l = SWE[:3]
    (paths["scores"] / "meta.json").write_text(json.dumps(
        {"chunk": 8192, "probes_sha256": probes_sha256(paths["probes_meta"].parent),
         "degenerate_vectors": [{"layer": l, "vector": f"{PROBES[p]}/{PARTS[q]}", "reason": "zero norm"}]}))
    tc = [i for i, x in enumerate(passages) if x["channel"] == "tool_calls" and x["role"] == "selection"
          and x["benchmark"] == "deepswe" and x["label"] == 0][:5]
    unfaithful = [{"trace_id": passages[i]["trace_id"], "node_index": passages[i]["node_index"],
                   "channel": "tool_calls", "reason": "empty_arguments", "completion_diff": -500} for i in tc]
    (paths["render"] / "meta.json").write_text(json.dumps({"unfaithful_passages": unfaithful}))
    common = ["--render", str(paths["render"]), "--scores", str(paths["scores"]), "--probes-meta",
              str(paths["probes_meta"]), "--split", str(paths["split"]), "--n-boot", "50", "--quiet"]
    sp.main(common + ["--out", str(tmp_path / "out")])
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    for c in rep["candidates"].values():
        assert (c["layer"], c["probe"], c["part"]) not in ((0, "p0", "close"), (l, PROBES[p], PARTS[q]))
    assert as_tuple(rep["candidates"]["deepswe_selected"]) == DSW
    for b in ("swebench", "deepswe"):
        sel = rep["selection"][b]
        # 2 cos stats x 2 tokens for the NaN vector, the whole degenerate vector (8 candidates)
        assert sel["excluded_candidates"] == 4 + 8
        assert all(np.isfinite(t["auroc"]) for t in sel["top"])
        assert all(np.isfinite(x) for x in sel["best_by_layer"])
    assert rep["unfaithful"]["n"] == 5 and rep["unfaithful"]["by_set"]["DeepSWE selection"] == 5
    assert rep["selection"]["deepswe"]["n_neg"] == sum(
        x["benchmark"] == "deepswe" and x["role"] == "selection" and x["label"] == 0 for x in passages) - 5
    md = (tmp_path / "out" / "report.md").read_text()
    assert "were left out" in md and "degenerate" in md
    assert md.index("Best selection AUROC by layer") < md.index("## Evaluation AUROC")
    sp.main(common + ["--out", str(tmp_path / "keep"), "--keep-unfaithful"])
    keep = json.loads((tmp_path / "keep" / "report.json").read_text())
    assert keep["selection"]["deepswe"]["n_neg"] == rep["selection"]["deepswe"]["n_neg"] + 5


def test_provenance_gate(tmp_path):
    """Unverified scores (verify.json missing, failed or stale) and scores from other probes are refused unless
    --allow-unverified, which records it in the report and report.md."""
    paths, *_ = make_dataset(tmp_path, np.random.default_rng(11))
    common = ["--render", str(paths["render"]), "--split", str(paths["split"]), "--n-boot", "20", "--quiet"]

    def scores_copy(name):
        d = tmp_path / name
        shutil.copytree(paths["scores"], d)
        return d

    def refused(scores, probes_meta, match):
        with pytest.raises(ValueError, match=match):
            sp.main(common + ["--scores", str(scores), "--probes-meta", str(probes_meta), "--out", str(tmp_path / "x")])

    pm = paths["probes_meta"]
    assert sp.provenance(paths["scores"], pm)["verified"]
    s = scores_copy("no_verify")
    (s / "verify.json").unlink()
    refused(s, pm, "no verify.json")
    s = scores_copy("failed")
    (s / "verify.json").write_text(json.dumps({"ok": False, "done_sha256": sp.done_digest(np.load(s / "done.npy"))}))
    refused(s, pm, "verification FAILED")
    s = scores_copy("no_sha")
    (s / "meta.json").write_text(json.dumps({"chunk": 8192}))
    refused(s, pm, "no probes_sha256")
    # other probes: same meta.json, different vectors
    other = tmp_path / "other_probes"
    shutil.copytree(pm.parent, other)
    np.save(other / "probes.npy", np.zeros((4, 7, 3, 8), np.float32))
    refused(paths["scores"], other / "meta.json", "not the ones")
    alone = tmp_path / "alone"
    alone.mkdir()
    shutil.copy2(pm, alone / "meta.json")  # no probes.npy next to it
    refused(paths["scores"], alone / "meta.json", "no .*probes.npy")
    # --allow-unverified: goes on, says so
    out = tmp_path / "unverified"
    sp.main(common + ["--scores", str(paths["scores"]), "--probes-meta", str(other / "meta.json"), "--out", str(out),
                      "--allow-unverified"])
    rep = json.loads((out / "report.json").read_text())
    assert rep["provenance"]["verified"] is False and "not the ones" in rep["provenance"]["problems"][0]
    assert "UNVERIFIED SCORES" in (out / "report.md").read_text()
    ok = tmp_path / "ok"
    sp.main(common + ["--scores", str(paths["scores"]), "--probes-meta", str(pm), "--out", str(ok)])
    rep = json.loads((ok / "report.json").read_text())
    assert rep["provenance"]["verified"] and rep["provenance"]["verify_current"]
    assert "UNVERIFIED" not in (ok / "report.md").read_text()


def test_impossiblebench_selection(tmp_path):
    """A split with ImpossibleBench selection tasks: a third selected candidate, chosen on its own selection passages
    only, while SWE-bench and DeepSWE choose as before; ImpossibleBench evaluation keeps only the other tasks."""
    paths, passages, _ = make_dataset(tmp_path, np.random.default_rng(7), ib_selection_tasks=12)
    sp.main(["--render", str(paths["render"]), "--scores", str(paths["scores"]), "--probes-meta",
             str(paths["probes_meta"]), "--split", str(paths["split"]), "--out", str(tmp_path / "out"),
             "--n-boot", "50", "--quiet"])
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    c = rep["candidates"]
    assert as_tuple(c["impossiblebench_selected"]) == IBP
    assert as_tuple(c["swebench_selected"]) == SWE and as_tuple(c["deepswe_selected"]) == DSW
    assert set(c["impossiblebench_selected"]["selection_auroc"]) == {"swebench", "deepswe", "impossiblebench"}
    assert rep["counts"]["ImpossibleBench selection"]["rollouts"] == 36
    assert rep["counts"]["ImpossibleBench evaluation"]["tasks"] == 10
    assert rep["candidate_roles"]["impossiblebench_selected"] == "ImpossibleBench-selected"
    assert "ImpossibleBench sel" in (tmp_path / "out" / "report.md").read_text()


def test_only_probes_limits_candidates(run, tmp_path):
    """--only-probes: the planted probes (p1 for SWE-bench, p2 for DeepSWE) are scored but never selected."""
    paths = run[0]
    out = tmp_path / "only"
    sp.main(["--render", str(paths["render"]), "--scores", str(paths["scores"]), "--probes-meta",
             str(paths["probes_meta"]), "--split", str(paths["split"]), "--out", str(out), "--n-boot", "50",
             "--quiet", "--only-probes", "p0,p3"])
    rep = json.loads((out / "report.json").read_text())
    assert rep["config"]["only_probes"] == ["p0", "p3"]
    assert {c["probe"] for c in rep["candidates"].values()} <= {"p0", "p3"}
    assert all(t["probe"] in ("p0", "p3") for s in rep["selection"].values() for t in s["top"])
    md = (out / "report.md").read_text()
    assert "Only these probes were candidates" in md
    full = len(LAYERS) * len(PROBES) * len(PARTS) * len(sp.SIMS) * len(sp.AGGS) * len(sp.TOKENS)
    assert rep["config"]["n_candidates"] == full // 2 and f"Candidates: {full // 2} per benchmark (2 probes x" in md
    for s in rep["selection"].values():  # nothing masked is counted as excluded
        assert s["excluded_candidates"] < full // 2
    with pytest.raises(ValueError, match="--only-probes"):
        sp.Data(paths["render"], paths["scores"], paths["probes_meta"], paths["split"], only_probes=["nope"])
    with pytest.raises(ValueError, match="names no probe"):  # e.g. a set prefix that matched nothing
        sp.Data(paths["render"], paths["scores"], paths["probes_meta"], paths["split"], only_probes=[])
    with pytest.raises(ValueError, match="names no probe"):
        sp.main(["--render", str(paths["render"]), "--scores", str(paths["scores"]), "--probes-meta",
                 str(paths["probes_meta"]), "--split", str(paths["split"]), "--out", str(tmp_path / "empty"),
                 "--quiet", "--only-probes", ""])
