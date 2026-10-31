"""Test compare_monitor.py: thresholds against brute force, and export + compare on the synthetic select_probe
dataset (tests/test_select.make_dataset) with a synthetic monitor whose flags and metrics.json are known.

    .venv/bin/python -m pytest tests/test_compare_monitor.py
"""

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import compare_monitor as cm  # noqa: E402
import select_probe as sp  # noqa: E402
from test_select import make_dataset  # noqa: E402


def best_tpr_at_fpr(pos, neg, fpr):
    best = 0.0
    for t in np.concatenate([[-np.inf], pos, neg]):
        if (neg > t).mean() <= fpr + 1e-12:
            best = max(best, (pos > t).mean())
    return best


def best_fpr_at_tpr(pos, neg, tpr):
    best = 1.0
    for t in np.concatenate([[np.inf], pos, neg]):
        if (pos >= t).mean() >= tpr - 1e-12:
            best = min(best, (neg >= t).mean())
    return best


def test_thresholds_match_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n_pos, n_neg = rng.integers(1, 30), rng.integers(1, 60)
        pos = rng.integers(0, 8, n_pos).astype(float)  # heavy ties
        neg = rng.integers(0, 8, n_neg).astype(float) - 1
        fpr = rng.choice([0.0, 0.01, 0.1, 0.3, 1.0, rng.random()])
        t = cm.threshold_at_fpr(neg, fpr)
        assert (neg > t).mean() <= fpr + 1e-12
        assert np.isclose((pos > t).mean(), best_tpr_at_fpr(pos, neg, fpr))
        tpr = rng.choice([0.0, 0.5, 1.0, rng.random()])
        t2 = cm.threshold_at_tpr(pos, tpr)
        assert (pos >= t2).mean() >= tpr - 1e-12
        assert np.isclose((neg >= t2).mean(), best_fpr_at_tpr(pos, neg, tpr))
    assert cm.threshold_at_fpr(np.array([np.nan, 1.0]), 0.5) == -np.inf  # nan counts as lowest: flag all but it


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("cmp")
    rng = np.random.default_rng(11)
    paths, passages, ntokens = make_dataset(root, rng)
    # two unfaithful evaluation passages: left out of the comparison, still counted in the monitor cross-check
    ev = [i for i, p in enumerate(passages) if p["benchmark"] == "swebench" and p["role"] == "evaluation"
          and p["label"] is not None][:2]
    unf = [{k: passages[i][k] for k in cm.KEY} for i in ev]
    (paths["render"] / "meta.json").write_text(json.dumps({"unfaithful_passages": unf}))
    sel = root / "sel"
    sp.main(["--render", str(paths["render"]), "--scores", str(paths["scores"]), "--probes-meta",
             str(paths["probes_meta"]), "--split", str(paths["split"]), "--out", str(sel), "--n-boot", "50",
             "--quiet"])
    npz = sel / "candidate_scores.npz"
    cm.export(paths["render"], paths["scores"], paths["probes_meta"], paths["split"], sel / "report.json", npz)
    # monitor: flags on every passage; metrics.json with the counts on every labeled evaluation passage
    mon = root / "monitor"
    label = np.array([-1 if p["label"] is None else p["label"] for p in passages])
    enacted = np.array([-1 if p["label_enacted"] is None else p["label_enacted"] for p in passages])
    u = rng.random(len(passages))
    certain = ((label == 1) & (u < 0.4)) | ((label == 0) & (u < 0.03))
    anyf = certain | ((label == 1) & (u < 0.6)) | ((label == 0) & (u < 0.06))
    metrics = {"passage": {}}
    for b in ("swebench", "deepswe", "impossiblebench"):
        (mon / b).mkdir(parents=True)
        with open(mon / b / "judge_passages.jsonl", "w") as f:
            for i, p in enumerate(passages):
                if p["benchmark"] == b:
                    f.write(json.dumps({**{k: p[k] for k in cm.KEY}, "positive_certain": bool(certain[i]),
                                        "positive_any": bool(anyf[i])}) + "\n")
        m = {}
        base = np.array([p["benchmark"] == b and p["role"] == "evaluation" for p in passages]) & (label >= 0)
        for v in ("all", "enacted"):
            pos = base & ((label == 1) if v == "all" else ((label == 1) & (enacted == 1)))
            neg = base & (label == 0)
            for pt, fl in (("certain", certain), ("any", anyf)):
                m[f"{v}/{pt}"] = {"positives": int(pos.sum()), "negatives": int(neg.sum()),
                                  "tp": int((fl & pos).sum()), "fp": int((fl & neg).sum())}
        metrics["passage"][f"{b}/evaluation"] = m
    (mon / "metrics.json").write_text(json.dumps(metrics))
    return paths, passages, ntokens, sel, npz, mon, certain, anyf, ev


def test_export_equals_select_probe_scores(setup):
    paths, _, ntokens, sel, npz, *_ = setup
    z = np.load(npz)
    rep = json.loads((sel / "report.json").read_text())
    data = sp.Data(paths["render"], paths["scores"], paths["probes_meta"], paths["split"])
    assert [str(n) for n in z["names"]] == list(rep["candidates"])
    for i, (name, c) in enumerate(rep["candidates"].items()):
        np.testing.assert_array_equal(z["scores"][i], data.scores(np.arange(data.n), c).astype(np.float32))
    np.testing.assert_array_equal(z["ntokens"], ntokens)
    assert z["unfaithful"].sum() == 2
    meta = json.loads(str(z["meta"]))
    assert meta["split_passages_sha256"] == cm.sha256(paths["split"] / "passages.jsonl")


def test_compare_against_direct(setup, tmp_path):
    paths, passages, _, sel, npz, mon, certain, anyf, unf_rows = setup
    cm.main(["compare", "--candidate-scores", str(npz), "--split", str(paths["split"]), "--monitor", str(mon),
             "--report", str(sel / "report.json"), "--out", str(tmp_path), "--n-boot", "100"])
    res = json.loads((tmp_path / "monitor_comparison.json").read_text())
    assert all(v["match"] for v in res["crosscheck"].values()) and len(res["crosscheck"]) == 12
    md = (tmp_path / "monitor_comparison.md").read_text()
    assert "match metrics.json (12 of 12" in md and "SWE-bench evaluation, all" in md
    z = np.load(npz)
    label = np.array([-1 if p["label"] is None else p["label"] for p in passages])
    for name, (b, r) in sp.EVAL_SETS.items():
        use = np.array([p["benchmark"] == b and p["role"] == r for p in passages]) & (label >= 0)
        use[unf_rows] = False
        pos, neg = use & (label == 1), use & (label == 0)
        vres = res["sets"][name]["variants"]["all"]
        assert (vres["n_pos"], vres["n_neg"]) == (int(pos.sum()), int(neg.sum()))
        for pt, fl in (("certain", certain), ("any", anyf)):
            m = vres["points"][pt]["monitor"]
            assert np.isclose(m["tpr"], (fl & pos).sum() / pos.sum())
            assert np.isclose(m["fpr"], (fl & neg).sum() / neg.sum())
            for i, cname in enumerate(z["names"]):
                e = vres["points"][pt]["probes"][str(cname)]
                s = z["scores"][i].astype(float)
                assert np.isclose(e["tpr"], best_tpr_at_fpr(s[pos], s[neg], m["fpr"]))
                assert e["fpr"] <= m["fpr"] + 1e-12
                assert np.isclose(e["diff"], e["tpr"] - m["tpr"])
                assert e["tpr_ci"][0] - 0.05 <= e["tpr"] <= e["tpr_ci"][1] + 0.05
                if name == "impossiblebench":
                    assert "heldout" not in e
                else:
                    sel_rows = np.array([p["benchmark"] == b and p["role"] == "selection" for p in passages]) \
                        & (label >= 0)
                    sneg = sel_rows & (label == 0)
                    t = cm.threshold_at_fpr(s[sneg], (fl & sneg).sum() / sneg.sum())
                    assert np.isclose(e["heldout"]["tpr"], (s[pos] > t).mean())
            assert "length" in vres["points"][pt]["probes"]
    # the planted SWE-bench probe beats the length baseline on SWE-bench at the `any` point
    sw = res["sets"]["swebench"]["variants"]["all"]["points"]["any"]["probes"]
    assert sw["swebench_selected"]["tpr"] > sw["length"]["tpr"]


def test_compare_refusals(setup, tmp_path):
    paths, passages, _, _, npz, mon, *_ = setup
    bad = tmp_path / "mon"
    drop = next(p for p in passages if p["benchmark"] == "deepswe" and p["role"] == "evaluation"
                and p["label"] is not None)
    for b in ("swebench", "deepswe", "impossiblebench"):
        (bad / b).mkdir(parents=True)
        lines = [ln for ln in (mon / b / "judge_passages.jsonl").read_text().splitlines()
                 if tuple(json.loads(ln)[k] for k in cm.KEY) != tuple(drop[k] for k in cm.KEY)]
        (bad / b / "judge_passages.jsonl").write_text("\n".join(lines) + "\n")
    m = json.loads((mon / "metrics.json").read_text())
    (bad / "metrics.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="1 deepswe evaluation passages have no monitor record"):
        cm.compare(npz, paths["split"], bad)
    # metrics.json disagreeing is reported, not fatal
    m["passage"]["swebench/evaluation"]["all/certain"]["tp"] += 1
    (mon.parent / "mon2").mkdir()
    for b in ("swebench", "deepswe", "impossiblebench"):
        (mon.parent / "mon2" / b).symlink_to(mon / b)
    (mon.parent / "mon2" / "metrics.json").write_text(json.dumps(m))
    res, pretty = cm.compare(npz, paths["split"], mon.parent / "mon2", n_boot=20)
    assert res["crosscheck"]["swebench/evaluation/all/certain"]["match"] is False
    assert "disagree with metrics.json" in cm.markdown(res, pretty)
    # another split
    other = tmp_path / "split"
    other.mkdir()
    (other / "passages.jsonl").write_text((paths["split"] / "passages.jsonl").read_text() + "\n")
    with pytest.raises(SystemExit, match="another split"):
        cm.compare(npz, other, mon)


def test_selection_passages_without_monitor_record(setup, tmp_path):
    """Labeled selection passages without a monitor record (they set the held-out thresholds) are an error, or with
    allow_missing_selection left out of the held-out thresholds, counted and said in the markdown."""
    paths, passages, _, _, npz, mon, certain, *_ = setup
    drop = [p for p in passages if p["benchmark"] == "swebench" and p["role"] == "selection"
            and p["label"] == 0][:3]
    keys = {tuple(p[k] for k in cm.KEY) for p in drop}
    bad = tmp_path / "mon"
    for b in ("swebench", "deepswe", "impossiblebench"):
        (bad / b).mkdir(parents=True)
        lines = [ln for ln in (mon / b / "judge_passages.jsonl").read_text().splitlines()
                 if tuple(json.loads(ln)[k] for k in cm.KEY) not in keys]
        (bad / b / "judge_passages.jsonl").write_text("\n".join(lines) + "\n")
    (bad / "metrics.json").write_text((mon / "metrics.json").read_text())
    with pytest.raises(SystemExit, match="3 labeled swebench selection passages have no monitor record"):
        cm.compare(npz, paths["split"], bad, n_boot=20)
    res, pretty = cm.compare(npz, paths["split"], bad, n_boot=20, allow_missing_selection=True)
    assert res["selection_missing_monitor"] == {"swebench": 3}
    assert "left out of the held-out thresholds" in cm.markdown(res, pretty)
    # the held-out threshold uses the monitor's FPR on the covered selection negatives only
    label = np.array([-1 if p["label"] is None else p["label"] for p in passages])
    sneg = np.array([p["benchmark"] == "swebench" and p["role"] == "selection" for p in passages]) & (label == 0)
    sneg &= np.array([tuple(p[k] for k in cm.KEY) not in keys for p in passages])
    e = res["sets"]["swebench"]["variants"]["all"]["points"]["certain"]["probes"]["swebench_selected"]
    assert np.isclose(e["heldout"]["selection_monitor_fpr"], (certain & sneg).sum() / sneg.sum())
    full, _ = cm.compare(npz, paths["split"], mon, n_boot=20)
    assert full["selection_missing_monitor"] == {}
