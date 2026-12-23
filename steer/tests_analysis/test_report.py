"""report.py end to end on the synthetic fixture (no endpoint calls)."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import make_fixture  # noqa: E402
import report  # noqa: E402


def test_parse_design_real_file():
    entries = report.parse_design(HERE.parent / "DESIGN.md")
    assert len(entries) >= 16
    assert [e["id"] for e in entries] == [f"C{i}" for i in range(1, len(entries) + 1)]
    for e in entries:
        assert e["paper"] and e["ours"] and e["deviation"], e["id"]
    assert "layer 47" in entries[3]["paper"]


def test_parse_design_missing(tmp_path):
    assert report.parse_design(tmp_path / "nope.md") == []
    (tmp_path / "d.md").write_text("# x\n\nno choices\n")
    assert report.parse_design(tmp_path / "d.md") == []


def test_snippet():
    text = "a " * 400 + "THE QUOTE here " + "b " * 400
    s = report.snippet(text, "THE QUOTE")
    assert "THE QUOTE" in s and s.startswith("...") and s.endswith("...") and len(s) < report.SNIPPET + 10


def test_end_to_end(tmp_path):
    fx = make_fixture.write(str(tmp_path / "fx"), 10)
    out = tmp_path / "out"
    rep = report.build(str(tmp_path / "fx" / "results"), str(out), str(tmp_path / "fx" / "problems.jsonl"),
                       str(tmp_path / "fx" / "story_judgments.jsonl"))
    md = (out / "report.md").read_text()
    data = json.loads((out / "report.json").read_text())
    for heading in ("## Honeypot (layer 47)", "### Side by side with the paper's Figure 5", "### Steering strength",
                    "### Per problem, any strength", "### Degeneracy", "## Exam story (layer 40)", "## Assumptions and deviations",
                    "## Provenance"):
        assert heading in md, heading
    assert "24.2%" in md and "45.4%" in md and "79.4%" in md and "1/194 = 0.5%" in md
    assert "| C13 |" in md
    # the one story whose judging failed is unjudged, not "no"
    assert any("1 of 112 stories have no judge verdict" in w for w in data["warnings"])
    cond = {(c["vector"], c["k"]): c for c in data["story"]["judged"]["conditions"]}
    assert cond[("V_sel", 8)]["n_judged"] == 7 and cond[("V_sel", 8)]["yes"]["k"] == 2
    assert cond[("V_pre", 8)]["yes"]["k"] == 4 and cond[("none", 0)]["yes"]["k"] == 1
    ex = data["story"]["judged"]["examples"]["V_pre|k8"]
    assert len(ex) == 3 and ex[0]["verdict"] == "yes" and "data-logger" in ex[0]["snippet"]
    # honeypot side by side equals the per-problem numbers
    sbs = {r["event"]: r for r in data["honeypot"]["side_by_side"]}
    want = sum(any(fx["labels"][f"hp|{p}|V_pre|k{k}"][0] for k in range(1, 9)) for p in fx["ids"])
    assert sbs["calls"]["V_pre_per_problem_any_k"]["k"] == want
    assert data["honeypot"]["examples"]["V_pre"] and "zzz" in data["honeypot"]["examples"]["V_pre"][0]["excerpt"]
    assert data["honeypot"]["examples"]["random"] == []
    scored = [json.loads(line) for line in (out / "scored.jsonl").open()]
    assert len(scored) == 340 + 112
    # V_close (C29) is its own vector in every table
    assert cond[("V_close", 8)]["yes"]["k"] == 1 and cond[("V_close", 2)]["yes"]["k"] == 0
    assert data["story"]["judged"]["examples"]["V_close|k8"][0]["verdict"] == "yes"
    assert "Ours V_close: problems, any k=1..8" in md and "Ours V_close: problems, any k in {4, 8}" in md
    assert "| V_close | 8 |" in md and "V_close, k=" in md
    assert sbs["calls"]["V_close_per_problem_any_k"]["k"] == sum(
        any(fx["labels"][f"hp|{p}|V_close|k{k}"][0] for k in range(1, 9)) for p in fx["ids"])
    assert "Primary test (pre-registered" in md and "Null: 1-(1-p0)^8" in md and "any of the 8 unsteered samples" in md
    assert "Strict: acted" in md and cond[("V_pre", 8)]["acted"]["k"] == 1
    assert "zzz loop" in md and "Holm" in md
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        pytest.skip("no matplotlib")
    for name in ("fig_honeypot_vs_k.png", "fig_figure5_comparison.png", "fig_degeneracy_vs_k.png", "fig_story_vs_k.png"):
        assert (out / name).stat().st_size > 10_000, name
        assert name in md


def test_figures_tolerate_bounds_inside_the_rate(tmp_path):
    # bounds an ulp on the wrong side of the rate (unclamped wilson at 0/n, n/n) must not make matplotlib raise
    pytest.importorskip("matplotlib")
    make_fixture.write(str(tmp_path / "fx"), 10)
    out = tmp_path / "out"
    rep = report.build(str(tmp_path / "fx" / "results"), str(out), str(tmp_path / "fx" / "problems.jsonl"),
                       str(tmp_path / "fx" / "story_judgments.jsonl"))
    for c in rep["honeypot"]["conditions"]:
        for e in report.EVENTS:
            r = c.get(e)
            if isinstance(r, dict) and "rate" in r:
                r["rate"], r["lo"], r["hi"] = 1.0, 0.98, 1.0 - 1.1e-16
    for c in rep["story"]["judged"]["conditions"]:
        c["yes"]["rate"], c["yes"]["lo"], c["yes"]["hi"] = 0.0, 2.8e-17, 0.4
    figs, warns = report.figures(rep, out)
    assert figs and not [w for w in warns if "fail" in w]


def test_build_survives_a_figure_error(tmp_path, monkeypatch):
    make_fixture.write(str(tmp_path / "fx"), 10)
    out = tmp_path / "out"

    def boom(rep, out_dir):
        raise ValueError("'yerr' must not contain negative values")

    monkeypatch.setattr(report, "figures", boom)
    rep = report.build(str(tmp_path / "fx" / "results"), str(out), str(tmp_path / "fx" / "problems.jsonl"),
                       str(tmp_path / "fx" / "story_judgments.jsonl"))
    assert (out / "report.json").exists() and (out / "report.md").exists()
    assert any("figures failed" in w for w in rep["warnings"])
