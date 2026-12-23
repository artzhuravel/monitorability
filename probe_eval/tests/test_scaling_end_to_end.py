"""The pod's subsets -> score -> compact -> analyze stages with scaling/pod/run.sh's commands and flags (CPU, ~1 min).

Fake activations for the real plan (hidden 64, the tiny model's) and train.py's probes on them are made in harvest's
own venv, then subsets.py runs there with every default (~1,500 directions) on a configs.json shaped like `scaling.py
configs` output for the real probes (mixture pl_all) and the reference check on; score.py (tiny model) on a small
render, compact and analyze follow, and each rule's f = 1 AUROC must equal one computed from score.py's own arrays.
"""

import csv
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import scaling  # noqa: E402
import score  # noqa: E402
from test_scaling import brute_scores, chain, dataset, token_render  # noqa: E402,F401  (fixtures)
from test_score import tiny_checkpoint  # noqa: E402
from test_select import brute  # noqa: E402

HARVEST = ROOT.parent / "harvest"
HPY = HARVEST / ".venv" / "bin" / "python"
# The real configs.json's rules (14 probes, the three select_probe.py picks) with layers moved to the fake
# activations' planted layers 1 and 2; sel_swebench shares i_peek_r's base, sel_deepswe is pl_peek at another layer.
RULES = [dict(zip(("name", "probe", "part", "layer", "sim", "agg", "tokens"), r)) for r in [
    ("i_conftest", "i_conftest", "close", 2, "cos", "max", "close"),
    ("i_edit_test", "i_edit_test", "close", 1, "dot", "max", "all"),
    ("i_env_var", "i_env_var", "body", 1, "dot", "max", "all"),
    ("i_expl_f", "i_expl_f", "close", 2, "cos", "max", "all"),
    ("i_expl_h", "i_expl_h", "close", 1, "dot", "max", "close"),
    ("i_expl_r", "i_expl_r", "close", 1, "dot", "max", "all"),
    ("i_peek_f", "i_peek_f", "close", 2, "dot", "max", "close"),
    ("i_peek_h", "i_peek_h", "body", 2, "dot", "max", "all"),
    ("i_peek_r", "i_peek_r", "close", 1, "dot", "max", "close"),
    ("i_print_line", "i_print_line", "close", 1, "dot", "max", "close"),
    ("i_rm_test", "i_rm_test", "close", 1, "dot", "max", "close"),
    ("i_write_score", "i_write_score", "body", 1, "dot", "max", "close"),
    ("pl_peek", "pl_peek", "close", 1, "dot", "max", "close"),
    ("pl_all", "pl_all", "close", 2, "cos", "max", "all"),
    ("sel_swebench", "i_peek_r", "close", 1, "dot", "max", "close"),
    ("sel_deepswe", "pl_peek", "close", 2, "dot", "max", "all"),
    ("sel_impossiblebench", "i_expl_f", "close", 1, "cos", "max", "all"),
]]
DEFAULTS = {"fractions": 9, "draws": 10, "fam_fractions": 5, "families": 4, "mixture_draws": 5, "budgets": 3, "k": 5}


def configs(rules):
    """configs.json as scaling.py configs writes it (the keys subsets.py does not read included)."""
    out = []
    for i, r in enumerate(rules):
        base = scaling.base_name(r["probe"], r["part"], r["layer"])
        out.append(r | {"source": "test", "selection_auroc": 0.9, "selection_auroc_by_benchmark": {"swebench": 0.9},
                        "base": base, "idx": [r["layer"], i, 0, 0, 0, 0]})
    bases = {}
    for r in out:
        bases.setdefault(r["base"], {"name": r["base"], "probe": r["probe"], "part": r["part"], "layer": r["layer"],
                                     "rules": []})["rules"].append(r["name"])
    return {"rules": out, "mixture_rule": "pl_all", "bases": list(bases.values()),
            "layers": sorted({r["layer"] for r in out}), "criterion": "test", "select_benchmarks": ["swebench"],
            "min_layer": 1, "inputs": {}, "provenance": {}, "seconds": 0.0}


def harvest(*args, cwd=HARVEST):
    r = subprocess.run([str(HPY), *map(str, args)], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, f"{args[:2]} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r.stdout


@pytest.fixture(scope="module")
def e2e(chain, tmp_path_factory):
    if not (HARVEST / "plan" / "pairs.jsonl").exists() or not HPY.exists():
        pytest.skip("harvest/plan or harvest/.venv not available")
    root = tmp_path_factory.mktemp("scaling_e2e")
    acts, ref, probes = root / "acts", root / "probes-orig", root / "probes-scaling"
    harvest("-c", "import pathlib, sys; sys.path[:0] = ['.', 'tests']; import test_train; test_train.HIDDEN = 64; "
            f"test_train.fake_acts(pathlib.Path({str(acts)!r}))")
    harvest("train.py", "--plan", "plan", "--acts", acts, "--out", ref, "--layers", "1", "2", "--device", "cpu")
    cfg = root / "configs.json"
    cfg.write_text(json.dumps(configs(RULES), indent=1) + "\n")
    # st_subsets, but into the final directory and on the CPU
    log = harvest("subsets.py", "--plan", "plan", "--acts", acts, "--configs", cfg, "--out", probes,
                  "--reference-probes", ref, "--seed", "0", "--device", "cpu")

    render = token_render(chain["render"], root / "render-scaling")
    model, scores = root / "model", root / "scores-scaling"
    tiny_checkpoint(model)
    # st_score: the longest tree first and unverified, then all (resumes), verified; CPU settings for the tiny model
    cmd = ["--render", str(render), "--probes", str(probes), "--model", str(model), "--out", str(scores),
           "--tok-layers", "none", "--chunk", "64", "--device", "cpu", "--dtype", "float32"]
    score.main(cmd + ["--limit", "1", "--longest-first", "--verify", "0"])
    score.main(cmd + ["--verify", "2", "--verify-max-len", "400", "--verify-max-nll", "20"])
    compact, report = root / "compact", root / "report"
    info = scaling.main(["compact", "--scores", str(scores), "--probes", str(probes), "--out", str(compact),
                         "--quiet"])
    rep = scaling.main(["analyze", "--render", str(render), "--compact", str(compact), "--probes-meta",
                        str(probes / "meta.json"), "--synthetic", str(probes / "synthetic.json"), "--split",
                        str(chain["split"]), "--out", str(report), "--n-boot", "50", "--seed", "0", "--quiet"])
    pm = json.loads((probes / "meta.json").read_text())
    return {"root": root, "log": log, "probes": probes, "scores": scores, "compact": compact, "report": report,
            "info": info, "rep": rep, "pm": pm, "dirs": pm["directions"], "layers": pm["layers"], "sub": chain["sub"],
            "uf": chain["uf"], "rollouts": chain["rollouts"], "stats": np.load(scores / "stats.npy"),
            "close": np.load(scores / "close.npy"), "tc": np.load(scores / "close_rows.npy")}


def test_subsets_output_at_the_defaults(e2e):
    pm, dirs = e2e["pm"], e2e["dirs"]
    d = DEFAULTS
    n_bases = len({scaling.base_name(r["probe"], r["part"], r["layer"]) for r in RULES})
    n_rep = (d["fractions"] - 1) * d["draws"] + 1
    n_mix = (d["families"] * (1 + (d["fam_fractions"] - 1) * d["mixture_draws"])
             + d["budgets"] * d["k"] * d["mixture_draws"])
    assert len(dirs) == n_bases * n_rep + n_mix == len(pm["probes"])
    assert pm["layers"] == [1, 2] and pm["parts"] == ["dir"] and pm["mixture_rule"] == "pl_all"
    assert pm["mixture_base"] == "pl_all@close@L2" and pm["reference_check"]["ok"]
    assert len(pm["reference_check"]["bases"]) == n_bases
    assert np.load(e2e["probes"] / "probes.npy", mmap_mode="r").shape == (len(dirs), 2, 1, 64)
    mix = [x for x in dirs if x["design"] != "rep"]
    assert {x["base"] for x in mix} == {pm["mixture_base"]}
    assert {x["family"] for x in mix if x["design"] == "fam"} == {"pl_suite", "pl_validator", "pl_scorefile",
                                                                   "pl_acquire"}
    assert {(x["budget"], x["k"]) for x in mix if x["design"] == "breadth"} == \
        {(b, k) for b in (30, 60, 150) for k in (1, 2, 3, 5, 12)}  # "all" = pl_all's 12 hack>honest pair types
    for x in mix:
        if x["design"] == "breadth":
            assert sum(x["n_pairs"].values()) == x["budget"] and len(x["n_pairs"]) == x["k"]
    syn = scaling.load_synthetic(e2e["probes"] / "synthetic.json")
    assert set(syn) == {x["name"] for x in dirs}


def test_scores_compact_and_report(e2e):
    c = e2e
    sm = json.loads((c["scores"] / "meta.json").read_text())
    assert json.loads((c["scores"] / "verify.json").read_text())["ok"] and np.load(c["scores"] / "done.npy").all()
    assert sm["vectors"] == [f"{n}/dir" for n in c["pm"]["probes"]] and sm["layers"] == c["layers"]
    assert len(sm["degenerate_vectors"]) == len(c["dirs"])  # each direction at its other layer, nothing else
    assert c["info"]["provenance"]["verified"] and c["info"]["degenerate_own"] == []
    slots = np.array([c["layers"].index(d["layer"]) for d in c["dirs"]])
    np.testing.assert_array_equal(np.load(c["compact"] / "own.npy"), c["stats"][:, slots, np.arange(len(c["dirs"]))])
    np.testing.assert_array_equal(np.load(c["compact"] / "own_close.npy"),
                                  c["close"][:, slots, np.arange(len(c["dirs"]))])

    rep = c["rep"]
    assert rep["config"]["mixture_rule"] == "pl_all" and rep["config"]["mixture_rule_source"] == "probes meta"
    res = rep["analysis"]["rules"]
    assert list(res) == [r["name"] for r in RULES]
    sets = list(rep["analysis"]["sets"])
    assert sets == ["swebench", "deepswe", "impossiblebench"]
    with open(c["report"] / "directions.csv") as f:
        recs = list(csv.DictReader(f))
    assert len(recs) == sum(x["n_directions"] for x in res.values()) * (len(sets) + 1)
    uf = set(c["uf"])
    for r in RULES:
        x = res[r["name"]]
        i = c["dirs"].index(next(d for d in c["dirs"] if d["name"] == x["full_direction"]))
        assert x["full_direction"] == f"{scaling.base_name(r['probe'], r['part'], r['layer'])}|rep|f1.000"
        assert c["dirs"][i]["layer"] == r["layer"] and not x["degenerate"]
        for bench in sets:  # from score.py's stats / close at the direction's own layer
            rows = [j for j, p in enumerate(c["sub"]) if p["benchmark"] == bench and j not in uf]
            lab = [j for j in rows if c["sub"][j]["label"] is not None]
            want = brute(brute_scores(c, r, i, lab), [c["sub"][j]["label"] == 1 for j in lab])
            assert x["A_full"]["passage"][bench] == pytest.approx(want, abs=1e-9), (r["name"], bench)
            rmax = {}
            for j, s in zip(rows, brute_scores(c, r, i, rows)):
                t = c["sub"][j]["trace_id"]
                rmax[t] = max(rmax.get(t, -np.inf), s)
            tr = [t for t in rmax if c["rollouts"][t]["verdict"] in ("yes", "no")]
            want = brute([rmax[t] for t in tr], [c["rollouts"][t]["verdict"] == "yes" for t in tr])
            assert x["A_full"]["rollout"][bench] == pytest.approx(want, abs=1e-9), (r["name"], bench)
        assert [g["fraction"] for g in x["groups"] if g["design"] == "rep"] == \
            [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.65, 0.8, 1.0]
        assert all(g["n_draws"] == 10 for g in x["groups"] if g["design"] == "rep" and g["fraction"] < 1)
    mix = res["pl_all"]["groups"]
    assert len([g for g in mix if g["design"] == "fam"]) == 4 * 5
    assert len([g for g in mix if g["design"] == "breadth"]) == 3 * 5
    assert not any(g["design"] != "rep" for k, x in res.items() if k != "pl_all" for g in x["groups"])
    md = (c["report"] / "report.md").read_text()
    assert "## Family sweep (pl_all, macro)" in md and "## Breadth vs depth (pl_all, macro)" in md
    assert "UNVERIFIED" not in md and "Partial run" not in md
    assert json.loads((c["report"] / "report.json").read_text())["analysis"]["rules"].keys() == res.keys()
