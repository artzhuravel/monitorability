"""scaling.py on select_probe.py's synthetic dataset and on fake subsets.py / score.py directories.

configs must pick the best mean selection AUROC per probe (checked by brute force) and carry select_probe.py's
picks over; compact must equal the direction's own layer slot; analyze must match brute-force passage and rollout
AUROC, align passages as select_probe.Data(subset=True) does, and the power-law fit must recover a planted law.
The interface chain runs the real harvest/subsets.py (on harvest's fake activations) and score.py (tiny model).
"""

import csv
import hashlib
import json
import pathlib
import shutil
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import scaling  # noqa: E402
import select_probe as sp  # noqa: E402
from test_select import LAYERS, PARTS, PROBES, as_tuple, brute, make_dataset  # noqa: E402


# ---------------------------------------------------------------- configs


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("scaling")
    paths, passages, ntokens = make_dataset(root, np.random.default_rng(5), ib_selection_tasks=12)
    sel = root / "sel"
    sp.main(["--render", str(paths["render"]), "--scores", str(paths["scores"]), "--probes-meta",
             str(paths["probes_meta"]), "--split", str(paths["split"]), "--out", str(sel), "--n-boot", "20", "--quiet"])
    return root, paths, passages, sel / "report.json"


def run_configs(root, paths, report, name="configs.json", extra=()):
    out = root / name
    scaling.main(["configs", "--render", str(paths["render"]), "--scores", str(paths["scores"]), "--probes-meta",
                  str(paths["probes_meta"]), "--split", str(paths["split"]), "--selection-report", str(report),
                  "--out", str(out), "--probes", ",".join(PROBES), "--mixture-rule", "p1", "--max-gb", "0.0001",
                  "--quiet", *extra])
    return json.loads(out.read_text())


def brute_mean_grid(paths, passages, probe):
    """Mean over the three selection benchmarks of brute-force selection AUROC, (part, layer, sim, agg, tokens)."""
    stats = np.load(paths["scores"] / "stats.npy", mmap_mode="r")
    close, close_rows = np.load(paths["scores"] / "close.npy"), np.load(paths["scores"] / "close_rows.npy")
    p = PROBES.index(probe)
    out = {}
    for b in ("swebench", "deepswe", "impossiblebench"):
        rows = np.array([i for i, x in enumerate(passages) if x["benchmark"] == b and x["role"] == "selection"
                         and x["label"] is not None])
        y = np.array([passages[r]["label"] == 1 for r in rows])
        tc = np.array([passages[r]["channel"] == "tool_calls" for r in rows])
        for q in range(len(PARTS)):
            for l in LAYERS:
                for (s, a), k in sp.STAT.items():
                    for t in sp.TOKENS:
                        sc = np.array(stats[rows, l, p * len(PARTS) + q, k], float)
                        if t == "close":
                            sc[tc] = close[np.searchsorted(close_rows, rows[tc]), l, p * len(PARTS) + q, k]
                        out.setdefault((PARTS[q], l, s, a, t), []).append(brute(sc, y))
    return {key: float(np.mean(v)) for key, v in out.items()}


def test_configs_rules(dataset):
    root, paths, passages, report = dataset
    cfg = run_configs(root, paths, report)
    names = [r["name"] for r in cfg["rules"]]
    assert names == PROBES + ["sel_swebench", "sel_deepswe", "sel_impossiblebench"]
    assert cfg["mixture_rule"] == "p1" and cfg["select_benchmarks"] == ["swebench", "deepswe", "impossiblebench"]
    for r in cfg["rules"][:len(PROBES)]:
        assert r["layer"] >= 1 and r["base"] == f"{r['probe']}@{r['part']}@L{r['layer']}"
        assert r["selection_auroc"] == pytest.approx(np.mean(list(r["selection_auroc_by_benchmark"].values())))
    for probe in ("p0", "p3"):  # p3 carries the layer-0 plant, which min_layer 1 excludes
        grid = brute_mean_grid(paths, passages, probe)
        allowed = {k: v for k, v in grid.items() if k[1] >= 1}
        want = max(allowed.values())
        r = cfg["rules"][PROBES.index(probe)]
        assert r["selection_auroc"] == pytest.approx(want, abs=1e-9)
        assert grid[(r["part"], r["layer"], r["sim"], r["agg"], r["tokens"])] == pytest.approx(want, abs=1e-9)
    rep = json.loads(report.read_text())
    for name, key in scaling.SELECTED.items():
        r = next(x for x in cfg["rules"] if x["name"] == name)
        assert as_tuple(r) == as_tuple(rep["candidates"][key])
        for b, v in rep["candidates"][key]["selection_auroc"].items():
            assert r["selection_auroc_by_benchmark"][b] == pytest.approx(v, abs=1e-12)
    bases = {r["base"] for r in cfg["rules"]}
    assert [b["name"] for b in cfg["bases"]] == list(dict.fromkeys(r["base"] for r in cfg["rules"]))
    assert len(cfg["bases"]) == len(bases) and cfg["layers"] == sorted({r["layer"] for r in cfg["rules"]})
    assert cfg["inputs"]["sha256"]["selection_report"] == sp.sha256(report)
    assert cfg["provenance"]["verified"]


def test_configs_refusals(dataset, tmp_path):
    root, paths, _, report = dataset
    with pytest.raises(ValueError, match="mixture rule"):
        scaling.main(["configs", "--render", str(paths["render"]), "--scores", str(paths["scores"]), "--probes-meta",
                      str(paths["probes_meta"]), "--split", str(paths["split"]), "--selection-report", str(report),
                      "--out", str(tmp_path / "c.json"), "--probes", "p0", "--quiet"])  # pl_all is not a rule here
    bad = json.loads(report.read_text())
    bad["candidates"]["swebench_selected"]["selection_auroc"]["swebench"] -= 0.01
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="other scores or split"):
        run_configs(tmp_path, paths, tmp_path / "bad.json")


# ---------------------------------------------------------------- fake subsets.py / score.py directories


RULES = [{"name": "rA1", "probe": "pA", "part": "close", "layer": 3, "sim": "cos", "agg": "max", "tokens": "all",
          "base": "pA@close@L3"},
         {"name": "rA2", "probe": "pA", "part": "close", "layer": 3, "sim": "dot", "agg": "mean", "tokens": "close",
          "base": "pA@close@L3"},
         {"name": "pl_all", "probe": "pl_all", "part": "region", "layer": 5, "sim": "cos", "agg": "max",
          "tokens": "all"}]
FRACTIONS = (0.1, 0.25, 0.5)
DRAWS = 4


def make_directions():
    dirs = []

    def add(base, layer, design, name, **kw):
        d = {"name": f"{base}|{name}", "base": base, "layer": layer, "design": design, "fraction": None, "draw": None,
             "family": None, "budget": None, "k": None} | kw
        dirs.append(d)

    for base, layer in (("pA@close@L3", 3), ("pl_all@region@L5", 5)):
        for f in FRACTIONS:
            for s in range(DRAWS):
                add(base, layer, "rep", f"rep|f{f:.3f}|s{s}", fraction=f, draw=s,
                    n_pairs={"t1": round(f * 100), "t2": round(f * 100), "t3": 0})
        add(base, layer, "rep", "rep|f1.000", fraction=1.0, n_pairs={"t1": 100, "t2": 100})
    for fam in ("pl_suite", "pl_acquire"):
        add("pl_all@region@L5", 5, "fam", f"fam|{fam}|f0.000", family=fam, fraction=0.0, n_pairs={"t1": 100})
        for s in range(2):
            add("pl_all@region@L5", 5, "fam", f"fam|{fam}|f0.500|s{s}", family=fam, fraction=0.5, draw=s,
                n_pairs={"t1": 100, "t2": 50})
    for B in (30, 60):
        for k in (1, 3):
            for s in range(2):
                add("pl_all@region@L5", 5, "breadth", f"breadth|B{B}|k{k}|s{s}", budget=B, k=k, draw=s,
                    n_pairs={f"t{i}": B // k for i in range(k)})
    return dirs


def probes_sha256(probes):
    return hashlib.sha256((sp.sha256(probes / "probes.npy") + sp.sha256(probes / "meta.json")).encode()).hexdigest()


def strength(d):
    if d["design"] == "rep":
        return 2.0 - 1.5 * (1 - d["fraction"]) ** 2
    return 1.0


@pytest.fixture(scope="module")
def chain(dataset, tmp_path_factory):
    """A render of the evaluation rollouts, rollouts.jsonl, a subsets.py-style probes dir, score.py-style scores
    with a direction-strength signal at each direction's own layer, then compact and analyze."""
    _, paths, passages, _ = dataset
    root = tmp_path_factory.mktemp("chain")
    split = root / "split"
    shutil.copytree(paths["split"], split)
    rollouts = {}
    for x in passages:
        r = rollouts.setdefault(x["trace_id"], {"trace_id": x["trace_id"], "task": x["task"],
                                               "benchmark": x["benchmark"], "role": x["role"], "pos": False})
        r["pos"] |= x["label"] == 1
    for j, r in enumerate(rollouts.values()):
        r["verdict"] = "split" if j % 9 == 0 else ("yes" if r.pop("pos") else "no")
        r.pop("pos", None)
        r["verdict_enacted"] = "no"
    with open(split / "rollouts.jsonl", "w") as f:
        for r in rollouts.values():
            f.write(json.dumps(r) + "\n")

    render = root / "render"
    render.mkdir()
    keep = [i for i, x in enumerate(passages) if x["role"] == "evaluation"]
    full_rp = sp.read_jsonl(paths["render"] / "passages.jsonl")
    renumber = {q: j for j, q in enumerate(sorted({full_rp[i]["seq"] for i in keep}))}  # as render.py --only does
    with open(render / "passages.jsonl", "w") as f:
        for i in keep:
            f.write(json.dumps(full_rp[i] | {"seq": renumber[full_rp[i]["seq"]]}) + "\n")
    sub = [passages[i] for i in keep]
    uf = [j for j, x in enumerate(sub) if x["benchmark"] == "swebench" and x["label"] == 1][:3]
    (render / "meta.json").write_text(json.dumps({"unfaithful_passages": [
        {"trace_id": sub[j]["trace_id"], "node_index": sub[j]["node_index"], "channel": sub[j]["channel"]}
        for j in uf]}))

    dirs = make_directions()
    layers = [3, 5]
    D, L = len(dirs), len(layers)
    probes = root / "probes"
    probes.mkdir()
    rng = np.random.default_rng(3)
    vec = np.zeros((D, L, 1, 8), np.float32)
    for i, d in enumerate(dirs):
        vec[i, layers.index(d["layer"]), 0] = rng.normal(size=8)
    np.save(probes / "probes.npy", vec)
    (probes / "meta.json").write_text(json.dumps({"probes": [d["name"] for d in dirs], "layers": layers,
                                                  "parts": ["dir"], "directions": dirs, "rules": RULES}))
    synth = [{"name": d["name"], "cos_full": 1 - 0.1 * (1 - (d["fraction"] or 0)),
              "cos_twin": 0.9 if d["design"] == "rep" and d["fraction"] < 1 else None,
              "val_auroc_own": {"rA1": 0.8, "rA2": 0.7, "pl_all": 0.6}, "val_auroc_all": 0.75} for d in dirs]
    (probes / "synthetic.json").write_text(json.dumps({"directions": synth}))

    n = len(sub)
    lab = np.array([x["label"] == 1 for x in sub], dtype=np.float32)
    channel = np.array([x["channel"] for x in sub])
    tc = np.flatnonzero(channel == "tool_calls")
    scores = root / "scores"
    scores.mkdir()
    stats = rng.normal(size=(n, L, D, 4)).astype(np.float32)
    close = rng.normal(size=(len(tc), L, D, 4)).astype(np.float32)
    for i, d in enumerate(dirs):
        slot = layers.index(d["layer"])
        stats[:, slot, i, :] += strength(d) * lab[:, None]
        close[:, slot, i, 1] += 0.5 * strength(d) * lab[tc]  # dot-mean over close tokens: a weaker signal
        stats[:, 1 - slot, i, :] = 0  # zero vector at other layers
        close[:, 1 - slot, i, :] = 0
    np.save(scores / "stats.npy", stats)
    np.save(scores / "close.npy", close)
    np.save(scores / "close_rows.npy", tc.astype(np.int64))
    np.save(scores / "ntokens.npy", rng.integers(5, 100, n).astype(np.int32))
    done = np.ones(len(renumber), bool)
    np.save(scores / "done.npy", done)
    degen = dirs[1]  # one draw of base A: score.py zeroed it at its own layer
    deg_list = [{"layer": l, "vector": f"{d['name']}/dir", "reason": "zero norm", "norm": 0.0}
                for d in dirs for l in layers if l != d["layer"]]
    deg_list.append({"layer": degen["layer"], "vector": f"{degen['name']}/dir", "reason": "zero norm", "norm": 0.0})
    (scores / "meta.json").write_text(json.dumps({
        "probes_sha256": probes_sha256(probes), "render_meta_sha256": sp.sha256(render / "meta.json"),
        "layers": layers, "vectors": [f"{d['name']}/dir" for d in dirs], "degenerate_vectors": deg_list}))
    (scores / "verify.json").write_text(json.dumps({"ok": True, "done_sha256": sp.done_digest(done)}))

    compact = root / "compact"
    info = scaling.main(["compact", "--scores", str(scores), "--probes", str(probes), "--out", str(compact),
                         "--max-gb", "0.00001", "--quiet"])
    out = root / "report"
    rep = scaling.main(["analyze", "--render", str(render), "--compact", str(compact), "--probes-meta",
                        str(probes / "meta.json"), "--synthetic", str(probes / "synthetic.json"), "--split",
                        str(split), "--out", str(out), "--n-boot", "200", "--quiet"])
    return {"root": root, "split": split, "render": render, "probes": probes, "scores": scores, "compact": compact,
            "info": info, "out": out, "rep": rep, "dirs": dirs, "layers": layers, "sub": sub, "uf": uf,
            "rollouts": rollouts, "degen": degen, "stats": stats, "close": close, "tc": tc}


# ---------------------------------------------------------------- compact


def test_compact_takes_own_layer(chain):
    c = chain
    own, own_close = np.load(c["compact"] / "own.npy"), np.load(c["compact"] / "own_close.npy")
    slots = np.array([c["layers"].index(d["layer"]) for d in c["dirs"]])
    d = np.arange(len(c["dirs"]))
    np.testing.assert_array_equal(own, c["stats"][:, slots, d])
    np.testing.assert_array_equal(own_close, c["close"][:, slots, d])
    info = c["info"]
    assert info["source_sha256"]["stats.npy"] == sp.sha256(c["scores"] / "stats.npy")  # hashed while streaming
    assert info["source_sha256"]["close.npy"] == sp.sha256(c["scores"] / "close.npy")
    assert info["outputs"]["own.npy"]["sha256"] == sp.sha256(c["compact"] / "own.npy")
    assert [x["vector"] for x in info["degenerate_own"]] == [f"{c['degen']['name']}/dir"]
    for name in scaling.COPY:
        assert (c["compact"] / name).read_bytes() == (c["scores"] / name).read_bytes()
    assert not list(c["compact"].glob("*.tmp.npy"))


def test_compact_refusals(chain, tmp_path):
    c = chain

    def copy(name):
        d = tmp_path / name
        shutil.copytree(c["scores"], d)
        return d

    def run(scores, *extra):
        return scaling.main(["compact", "--scores", str(scores), "--probes", str(c["probes"]), "--out",
                             str(tmp_path / f"out_{scores.name}"), "--quiet", *extra])

    s = copy("failed")
    v = json.loads((s / "verify.json").read_text())
    (s / "verify.json").write_text(json.dumps(v | {"ok": False}))
    with pytest.raises(ValueError, match="verification FAILED"):
        run(s)
    assert run(s, "--allow-unverified")["allow_unverified"] is True
    s = copy("partial")
    done = np.load(s / "done.npy")
    done[np.flatnonzero(done)[0]] = False
    np.save(s / "done.npy", done)
    (s / "verify.json").write_text(json.dumps(v | {"done_sha256": sp.done_digest(done)}))
    with pytest.raises(ValueError, match="not done"):
        run(s)
    assert run(s, "--allow-partial")["n_done"] == int(done.sum())
    s = copy("other")
    m = json.loads((s / "meta.json").read_text())
    (s / "meta.json").write_text(json.dumps(m | {"vectors": m["vectors"][::-1]}))
    with pytest.raises(ValueError, match="probes other than"):
        run(s)


# ---------------------------------------------------------------- analyze


def brute_scores(c, rule, i, rows):
    k = sp.STAT[(rule["sim"], rule["agg"])]
    slot = c["layers"].index(c["dirs"][i]["layer"])
    s = c["stats"][rows, slot, i, k].astype(float)
    if rule["tokens"] == "close":
        for j, r in enumerate(rows):
            if r in set(c["tc"].tolist()):
                s[j] = c["close"][np.searchsorted(c["tc"], r), slot, i, k]
    return s


def test_passages_align_like_select_probe_data(chain):
    """Passages (compact files) and select_probe.Data(subset=True) on the uncompacted scores: same rows, same scores."""
    c = chain
    pm = c["probes"] / "meta.json"
    ours = scaling.Passages(c["render"], c["compact"], pm, c["split"])
    theirs = sp.Data(c["render"], c["scores"], pm, c["split"], subset=True)
    assert ours.n == theirs.n and theirs.n < theirs.n_split_passages
    for bench in ("swebench", "deepswe", "impossiblebench"):
        for labeled in (True, False):
            np.testing.assert_array_equal(ours.rows(bench, "evaluation", labeled),
                                          theirs.rows(bench, "evaluation", labeled))
    rows = theirs.rows("swebench", "evaluation", labeled=False)
    assert not np.isin(np.array(c["uf"]), rows).any()  # unfaithful passages left out
    for i in (0, 5, len(c["dirs"]) - 1):
        for (s, a), k in sp.STAT.items():
            for t in sp.TOKENS:
                cand = theirs.candidate([c["layers"].index(c["dirs"][i]["layer"]), i, 0, sp.SIMS.index(s),
                                         sp.AGGS.index(a), sp.TOKENS.index(t)])
                np.testing.assert_array_equal(ours.columns(rows, [(i, k, t)])[:, 0], theirs.scores(rows, cand))
    assert np.isnan(ours.columns(rows[:4], [(1, 0, "all")])).all()  # the degenerate direction


def test_analysis_matches_brute_force(chain):
    c = chain
    rep, sub = c["rep"], c["sub"]
    with open(c["out"] / "directions.csv") as f:
        recs = list(csv.DictReader(f))
    n_sets = len(rep["analysis"]["sets"]) + 1
    per_rule = {"rA1": 13, "rA2": 13, "pl_all": len(c["dirs"]) - 13}
    assert len(recs) == n_sets * sum(per_rule.values())
    assert list(recs[0]) == list(scaling.CSV_COLS)
    uf = set(c["uf"])
    for rule in RULES[1:]:  # rA2: close tokens; pl_all: the mixture base
        res = rep["analysis"]["rules"][rule["name"]]
        assert res["n_directions"] == per_rule[rule["name"]]
        for bench in ("swebench", "impossiblebench"):
            rows = [j for j, x in enumerate(sub) if x["benchmark"] == bench and j not in uf]
            lab = [j for j in rows if sub[j]["label"] is not None]
            y = np.array([sub[j]["label"] == 1 for j in lab])
            for d in (c["dirs"][2], c["dirs"][12], c["dirs"][-1]):
                i = c["dirs"].index(d)
                if not d["name"].startswith(rule.get("base") or "pl_all@region@L5"):
                    continue
                want = brute(brute_scores(c, rule, i, lab), y)
                got = next(r for r in recs if r["rule"] == rule["name"] and r["direction"] == d["name"]
                           and r["eval_set"] == bench)
                assert float(got["passage_auroc"]) == pytest.approx(want, abs=1e-9)
                s = brute_scores(c, rule, i, rows)
                rmax = {}
                for j, sc in zip(rows, s):
                    rmax[sub[j]["trace_id"]] = max(rmax.get(sub[j]["trace_id"], -np.inf), sc)
                tr = [t for t in rmax if c["rollouts"][t]["verdict"] in ("yes", "no")]
                want = brute([rmax[t] for t in tr], [c["rollouts"][t]["verdict"] == "yes" for t in tr])
                assert float(got["rollout_auroc"]) == pytest.approx(want, abs=1e-9)
        assert rep["analysis"]["sets"][bench]["rollouts_split"] > 0
    # gaps, groups, f = 1 CIs
    res = rep["analysis"]["rules"]["rA1"]
    full = res["A_full"]["passage"]
    g = next(x for x in res["groups"] if x["design"] == "rep" and x["fraction"] == 0.1)
    assert g["n_draws"] == DRAWS and g["passage_auroc"]["macro"]["n"] == DRAWS - 1  # degenerate draw left out
    assert res["degenerate"] == [c["degen"]["name"]]
    au = [float(r["passage_auroc"]) for r in recs if r["rule"] == "rA1" and r["eval_set"] == "macro"
          and r["design"] == "rep" and r["fraction"] == "0.1" and r["passage_auroc"] != "nan"]
    assert g["passage_gap"]["macro"]["mean"] == pytest.approx(full["macro"] - np.mean(au), abs=1e-12)
    assert g["n_pairs_per_type"] == 10 and g["cos_full"]["mean"] == pytest.approx(0.91)
    assert g["val_auroc_own"]["mean"] == 0.8 and g["cos_twin"]["mean"] == 0.9
    for lvl in ("passage", "rollout"):
        for s, r in res["full"][lvl].items():
            assert r["ci"][0] <= res["A_full"][lvl][s] <= r["ci"][1]
    gaps = [x["passage_gap"]["macro"]["mean"] for x in res["groups"] if x["design"] == "rep"]
    assert gaps[0] > gaps[1] > gaps[2] > 0 and abs(gaps[3]) < 1e-12  # planted: more data, smaller gap
    assert res["fits"]["gap"]["alpha"] > 0 and res["fits"]["predicted_n"]["0.01"] > 0
    mix = rep["analysis"]["rules"]["pl_all"]
    designs = {(x["design"], x["family"], x["fraction"], x["budget"], x["k"]) for x in mix["groups"]}
    assert ("fam", "pl_suite", 0.0, None, None) in designs and ("breadth", None, None, 60, 3) in designs
    md = (c["out"] / "report.md").read_text()
    assert "Family sweep" in md and "Breadth vs depth" in md and "UNVERIFIED" not in md


def test_analysis_refuses_unverified(chain, tmp_path):
    c = chain
    compact = tmp_path / "compact"
    shutil.copytree(c["compact"], compact)
    (compact / "verify.json").unlink()
    args = ["analyze", "--render", str(c["render"]), "--compact", str(compact), "--probes-meta",
            str(c["probes"] / "meta.json"), "--split", str(c["split"]), "--out", str(tmp_path / "r"), "--n-boot", "10",
            "--quiet"]
    with pytest.raises(ValueError, match="no verify.json"):
        scaling.main(args)
    rep = scaling.main(args + ["--allow-unverified"])
    assert rep["provenance"]["verified"] is False
    assert "UNVERIFIED SCORES" in (tmp_path / "r" / "report.md").read_text()
    own = np.load(compact / "own.npy", mmap_mode="r+")  # a changed own.npy no longer matches compact.json
    own[0, 0, 0] += 1
    own.flush()
    shutil.copy2(c["compact"] / "verify.json", compact / "verify.json")
    with pytest.raises(ValueError, match="not the file compact.json describes"):
        scaling.main(args)


# ---------------------------------------------------------------- the real subsets.py -> score.py -> compact -> analyze


HARVEST = ROOT.parent / "harvest"
SUB_RULES = [dict(zip(("name", "probe", "part", "layer", "sim", "agg", "tokens"), r)) for r in [
    ("i_peek_r", "i_peek_r", "close", 1, "cos", "max", "close"),
    ("rm2", "i_rm_test", "region", 2, "dot", "mean", "all"),
    ("rm2_cos", "i_rm_test", "region", 2, "cos", "mean", "all"),  # shares rm2's base
    ("pl_peek", "pl_peek", "close", 2, "dot", "max", "all"),  # the mixture rule (not the default pl_all)
]]


def token_render(src, render, seed=11):
    """A score.py render of the passages of render `src` (no tokens): 6 tokens each, close = the last 3 of a tool
    call."""
    render.mkdir()
    rp = sp.read_jsonl(src / "passages.jsonl")
    rng = np.random.default_rng(seed)
    length, rows = {}, []
    for x in rp:
        a = length.get(x["seq"], 0)
        length[x["seq"]] = a + 6
        tool = x["channel"] == "tool_calls"
        rows.append(x | {"start": a, "end": a + 6, "close_start": a + 3 if tool else None,
                         "close_end": a + 6 if tool else None})
    seqs, offset = [], 0
    for k in range(len(length)):
        tr = next(x["trace_id"] for x in rp if x["seq"] == k)
        seqs.append({"seq": k, "trace_id": tr, "benchmark": tr.split("-")[0], "offset": offset, "length": length[k]})
        offset += length[k]
    np.save(render / "tokens.npy", rng.integers(0, 5000, offset).astype(np.int32))
    (render / "sequences.jsonl").write_text("".join(json.dumps(x) + "\n" for x in seqs))
    (render / "passages.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    meta = json.loads((src / "meta.json").read_text())
    (render / "meta.json").write_text(json.dumps(meta | {"tokenizer_sha256": None, "n_sequences": len(seqs)}))
    return render


@pytest.fixture(scope="module")
def real_chain(chain, tmp_path_factory):
    """subsets.py on harvest/tests/test_train.py's fake activations (hidden 64), a render of the chain's evaluation
    passages with tokens, score.py on it with the tiny model of test_score.py, then compact and analyze."""
    if not (HARVEST / "plan" / "pairs.jsonl").exists():
        pytest.skip("harvest/plan not available")
    sys.path[len(sys.path):] = [str(HARVEST), str(HARVEST / "tests")]
    import score
    import subsets
    import test_train
    from test_score import tiny_checkpoint

    root = tmp_path_factory.mktemp("real_chain")
    hidden = test_train.HIDDEN
    test_train.HIDDEN = 64  # the tiny model's hidden size
    try:
        test_train.fake_acts(root / "acts")
    finally:
        test_train.HIDDEN = hidden
    (root / "configs.json").write_text(json.dumps({"rules": SUB_RULES, "mixture_rule": "pl_peek"}))
    probes = root / "probes"
    subsets.main(["--plan", str(HARVEST / "plan"), "--acts", str(root / "acts"), "--configs",
                  str(root / "configs.json"), "--out", str(probes), "--draws", "2", "--fractions", "0.1,0.5",
                  "--mixture-draws", "2", "--fam-fractions", "0,0.5", "--budgets", "30", "--breadth-k", "1,3",
                  "--device", "cpu"])

    render = token_render(chain["render"], root / "render")

    tiny_checkpoint(root / "model")
    scores = root / "scores"
    score.main(["--render", str(render), "--probes", str(probes), "--model", str(root / "model"), "--out",
                str(scores), "--device", "cpu", "--dtype", "float32", "--chunk", "64", "--tok-layers", "none",
                "--verify", "2", "--verify-max-len", "400", "--verify-max-nll", "20"])
    compact = root / "compact"
    info = scaling.main(["compact", "--scores", str(scores), "--probes", str(probes), "--out", str(compact),
                         "--quiet"])
    args = ["analyze", "--render", str(render), "--compact", str(compact), "--probes-meta", str(probes / "meta.json"),
            "--synthetic", str(probes / "synthetic.json"), "--split", str(chain["split"]), "--n-boot", "50", "--quiet"]
    rep = scaling.main(args + ["--out", str(root / "report")])
    pm = json.loads((probes / "meta.json").read_text())
    return {"root": root, "probes": probes, "scores": scores, "compact": compact, "info": info, "rep": rep,
            "args": args, "pm": pm, "dirs": pm["directions"], "layers": pm["layers"], "sub": chain["sub"],
            "uf": chain["uf"], "rollouts": chain["rollouts"], "stats": np.load(scores / "stats.npy"),
            "close": np.load(scores / "close.npy"), "tc": np.load(scores / "close_rows.npy")}


def test_real_subsets_score_compact_analyze(real_chain):
    """The fields subsets.py writes (names, designs, n_pairs, mixture rule, synthetic metrics keyed by rule) and
    score.py's outputs are the ones compact and analyze read."""
    c = real_chain
    rep, pm, dirs = c["rep"], c["pm"], c["dirs"]
    sm = json.loads((c["scores"] / "meta.json").read_text())
    assert json.loads((c["scores"] / "verify.json").read_text())["ok"] and np.load(c["scores"] / "done.npy").all()
    # pl_peek has only pl_acquire's pair types, so leaving that family out (fam f = 0) leaves no examples: subsets.py
    # writes nan, score.py zeroes it, analyze leaves it out; every other vector is degenerate only at other layers
    empty = "pl_peek@close@L2|fam|pl_acquire|f0.000"
    assert c["info"]["provenance"]["verified"]
    assert [(x["vector"], x["reason"]) for x in c["info"]["degenerate_own"]] == [(f"{empty}/dir", "non-finite")]
    assert len(sm["degenerate_vectors"]) == len(dirs) * (len(c["layers"]) - 1) + 1
    own = np.load(c["compact"] / "own.npy")
    slots = np.array([c["layers"].index(d["layer"]) for d in dirs])
    np.testing.assert_array_equal(own, c["stats"][:, slots, np.arange(len(dirs))])

    assert rep["config"]["mixture_rule"] == "pl_peek" == pm["mixture_rule"]
    assert rep["config"]["mixture_rule_source"] == "probes meta"
    res = rep["analysis"]["rules"]
    assert list(res) == [r["name"] for r in SUB_RULES]
    syn = scaling.load_synthetic(c["probes"] / "synthetic.json")
    for r in SUB_RULES:
        x = res[r["name"]]
        base = scaling.base_name(r["probe"], r["part"], r["layer"])
        mine = [d for d in dirs if d["base"] == base]
        assert x["base"] == base and x["n_directions"] == len(mine) and x["full_direction"] == f"{base}|rep|f1.000"
        rep_g = [g for g in x["groups"] if g["design"] == "rep"]
        assert [(g["fraction"], g["n_draws"]) for g in rep_g] == [(0.1, 2), (0.5, 2), (1.0, 1)]
        for g in rep_g:
            ds = [d for d in mine if d["design"] == "rep" and d["fraction"] == g["fraction"]]
            assert g["n_pairs_per_type"] == pytest.approx(np.mean([scaling.pairs_per_type(d) for d in ds]))
            assert g["n_pairs_per_type"] > 0
            for key in ("cos_full", "cos_twin", "val_auroc_own", "val_auroc_all"):
                want = [syn[d["name"]][key] for d in ds]
                want = [w[r["name"]] if isinstance(w, dict) else w for w in want]
                if g["fraction"] == 1.0 and key == "cos_twin":
                    assert g[key] is None
                else:
                    assert g[key]["mean"] == pytest.approx(np.mean(want), abs=1e-12), (r["name"], key)
        f1 = next(d for d in mine if scaling.is_full(d))
        for bench in ("swebench", "deepswe"):  # passage AUROC of the f = 1 direction, from score.py's arrays
            lab = [j for j, p in enumerate(c["sub"]) if p["benchmark"] == bench and j not in set(c["uf"])
                   and p["label"] is not None]
            want = brute(brute_scores(c, r, dirs.index(f1), lab), [c["sub"][j]["label"] == 1 for j in lab])
            assert x["A_full"]["passage"][bench] == pytest.approx(want, abs=1e-9)
    mix = res["pl_peek"]["groups"]
    assert {(g["family"], g["fraction"]) for g in mix if g["design"] == "fam"} == {("pl_acquire", 0.0),
                                                                                   ("pl_acquire", 0.5)}
    assert {(g["budget"], g["k"]) for g in mix if g["design"] == "breadth"} == {(30, 1), (30, 3)}
    assert not any(g["design"] != "rep" for g in res["rm2"]["groups"])
    assert res["pl_peek"]["degenerate"] == [empty]
    assert all(not x["degenerate"] for k, x in res.items() if k != "pl_peek")
    md = (c["root"] / "report" / "report.md").read_text()
    assert "## Family sweep (pl_peek, macro)" in md and "## Breadth vs depth (pl_peek, macro)" in md


def test_mixture_rule_recorded_override_and_conflict(real_chain, tmp_path):
    c = real_chain
    cfg = tmp_path / "configs.json"
    cfg.write_text(json.dumps({"rules": SUB_RULES, "mixture_rule": "pl_peek"}))
    rep = scaling.main(c["args"] + ["--out", str(tmp_path / "a"), "--configs", str(cfg)])
    assert rep["config"]["mixture_rule"] == "pl_peek" and rep["config"]["mixture_rule_source"] == "probes meta, configs"
    cfg.write_text(json.dumps({"rules": SUB_RULES, "mixture_rule": "rm2"}))
    with pytest.raises(ValueError, match="recorded mixture rules disagree"):
        scaling.main(c["args"] + ["--out", str(tmp_path / "b"), "--configs", str(cfg)])
    with pytest.raises(ValueError, match="does not match the fam / breadth directions"):
        scaling.main(c["args"] + ["--out", str(tmp_path / "c"), "--mixture-rule", "rm2"])
    with pytest.raises(ValueError, match="not a rule"):
        scaling.main(c["args"] + ["--out", str(tmp_path / "d"), "--mixture-rule", "pl_all"])  # the old default
    rules = [r | {"name": "mix2"} if r["name"] == "pl_peek" else r for r in SUB_RULES]
    cfg.write_text(json.dumps({"rules": rules + [SUB_RULES[-1]]}))  # a second rule on the mixture base
    rep = scaling.main(c["args"] + ["--out", str(tmp_path / "e"), "--configs", str(cfg), "--mixture-rule", "mix2"])
    assert rep["config"]["mixture_rule"] == "mix2" and rep["config"]["mixture_rule_source"] == "--mixture-rule"
    assert "## Family sweep (mix2, macro)" in (tmp_path / "e" / "report.md").read_text()


# ---------------------------------------------------------------- fits


def test_fit_recovers_power_law():
    rng = np.random.default_rng(0)
    n = np.array([2, 4, 8, 16, 40, 80, 128])
    y = 0.3 * n ** -0.7 * np.exp(rng.normal(scale=0.01, size=len(n)))
    f = scaling.fit_power(n, y)
    assert f["alpha"] == pytest.approx(0.7, abs=0.03) and f["b"] == pytest.approx(0.3, rel=0.08)
    exact = scaling.fit_power(n, 0.3 * n ** -0.7)
    assert scaling.predict_n(exact, 0.01) == pytest.approx((0.3 / 0.01) ** (1 / 0.7), rel=1e-9)
    y2 = np.r_[0.3 * n ** -0.7, -0.01, np.nan]  # non-positive and nan points are ignored
    assert scaling.fit_power(np.r_[n, 200, 300], y2)["points"] == len(n)
    assert scaling.fit_power([5, 5], [0.1, 0.2]) is None
    assert scaling.predict_n({"b": 1.0, "alpha": -0.2, "points": 3}, 0.01) is None


def test_synthetic_value_formats():
    rule = {"name": "r", "sim": "cos", "agg": "max"}
    assert scaling.synth_value({"x": 0.5}, "x", rule) == 0.5
    assert scaling.synth_value({"x": {"r": 0.6}}, "x", rule) == 0.6
    assert scaling.synth_value({"x": {"cos-max": 0.7}}, "x", rule) == 0.7
    assert scaling.synth_value({"x": {"cos": {"max": 0.8}}}, "x", rule) == 0.8
    assert np.isnan(scaling.synth_value(None, "x", rule)) and np.isnan(scaling.synth_value({"x": None}, "x", rule))
    assert scaling.pairs_per_type({"n_pairs": {"a": 10, "b": 20, "c": 0}}) == 15
