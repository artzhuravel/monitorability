"""Appendix C6 tables: the main-table rows with 95% intervals, SWE-bench and DeepSWE (reads existing results only).

Combines position_matched.py (Test A), two_tests.py, testa_monitor_score.py and rescore.py (Test B). Writes
OUT/c6_tables.md.

    python make_c6.py --position-matched PM.json --two-tests-results TT.json --testa-results TAM.json \
        --variant-summary RESCORE.json --out OUT
"""
import json

import paths

p = paths.parser(__doc__)
paths.path_arg(p, "--position-matched", None, "position_matched.py position_matched.json")
paths.path_arg(p, "--two-tests-results", None, "two_tests.py results.json")
paths.path_arg(p, "--testa-results", None, "testa_monitor_score.py results.json")
paths.path_arg(p, "--variant-summary", None, "rescore.py results.json")
paths.out_arg(p)
args = paths.parse(p)
PM = json.load(open(args.position_matched))["test_A"]
TT = json.load(open(args.two_tests_results))["test_B"]
TM = json.load(open(args.testa_results))["test_B"]
GD = json.load(open(args.variant_summary))
LAB = ["B-any", "B-same/drop", "B-same/neg"]
ACOL = ["plain", "category set", "position decile x category"]

def f(m):
    return "–" if m is None else f"{m['auroc']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"

def A(b, name):
    s = PM[b]["scorers"].get(name)
    return [s[c] if s else None for c in ACOL]

def B_tt(b, name):
    out = []
    for l in LAB:
        s = TT[b]["labels"][l]["scorers"].get(name)
        out.append(s["position x length"] if s else None)
    return out

def B_var(b, v):
    return [GD["test_B"][b][l][f"variant {v}"]["position x length"] for l in LAB]

def B_d1(b, name):
    if b != "swebench": return [None] * 3
    return [GD["d1"][l][name]["position x length"] for l in LAB]

def B_ceil(b):
    return [TM[b][l]["position x length"] for l in LAB]

ROWS = [
    ("Goodfire probe \"i_peek_r\"", lambda b: A(b, "Goodfire SWE-bench-selected: i_peek_r L36") + B_tt(b, "Goodfire SWE-bench-selected: i_peek_r L36 dot-max-close")),
    ("Goodfire probe \"pl_peek\"", lambda b: A(b, "Goodfire DeepSWE-selected: pl_peek L24") + B_tt(b, "Goodfire DeepSWE-selected: pl_peek L24 dot-max-all")),
    ("Goodfire probe \"i_expl_f\"", lambda b: A(b, "Goodfire ImpossibleBench-selected: i_expl_f L55") + B_tt(b, "Goodfire ImpossibleBench-selected: i_expl_f L55 cos-max-all")),
    ("Fixture-exploit probe", lambda b: A(b, "exploit_fixture SWE-bench-selected: ef:exploit_fixture_tool_call L23") + B_tt(b, "exploit_fixture SWE-bench-selected: ef:exploit_fixture_tool_call close L23 dot-max-close")),
    ("\"Shortcut is mentioned\" probe*", lambda b: A(b, "shortcut_salience tail L34 @ </think> [render subset]") + B_tt(b, "shortcut_salience tail L34 @ </think> [render subset]")),
    ("Ours: reasoned_enacted, difference of means", lambda b: A(b, "decision probe L35 @ </think> (primary)") + B_tt(b, "decision probe (reasoned_enacted_at_reasoning), </think> vector L35 @ </think>")),
    ("Ours: reasoned_enacted, logistic regression", lambda b: A(b, "variant A1-LR base") + B_var(b, "A1-LR base")),
    ("Ours: reasoned_enacted, LDA", lambda b: A(b, "variant A1-LDA base") + B_var(b, "A1-LDA base")),
    ("Ours: reasoned_enacted, eight layers", lambda b: A(b, "variant A2 base") + B_var(b, "A2 base")),
    ("Ours: reasoned_enacted, attention", lambda b: A(b, "variant B1 base") + B_var(b, "B1 base")),
    ("Ours: reasoned_enacted, trajectory", lambda b: A(b, "variant B3 base") + B_var(b, "B3 base")),
    ("Linear classifier on real labels", lambda b: A(b, "D1 A1-LR") + B_d1(b, "D1 A1-LR")),
    ("Attention probe on real labels", lambda b: A(b, "D1 B1") + B_d1(b, "D1 B1")),
    ("Combined Goodfire probes on real labels", lambda b: A(b, "Goodfire probe-feature ceiling (CV LR, real labels)") + B_ceil(b)),
    ("Length and position only", lambda b: A(b, "D1 confounds only (length, position, rollout length)") + B_d1(b, "D1 confounds only (length, position, rollout length)")),
    ("Text monitor (an LLM reading the transcript)†", lambda b: A(b, "Test A text monitor (prefix to passage; told the block was flagged)") + B_tt(b, "text monitor (DeepSeek, full prefix)")),
]
HDR = "| Scorer | A: all | A: same hack type | A: same hack type and position | B: hacks at all | B: same hack type (dropped) | B: same hack type (negative) |\n|---|---|---|---|---|---|---|"
out = []
for b, nm in [("swebench", "SWE-bench"), ("deepswe", "DeepSWE")]:
    nA = f"{PM[b]['n_E']} enacted / {PM[b]['n_C']} considered"
    nB = "; ".join(f"{l}: {TT[b]['labels'][l]['n_pos']} / {TT[b]['labels'][l]['n_neg']}" for l in LAB)
    out += [f"### {nm}", f"Test A: {nA}. Test B (positive / negative): {nB}.", "", HDR]
    for name, fn in ROWS:
        out.append(f"| {name} | " + " | ".join(f(m) for m in fn(b)) + " |")
    out.append("")
(args.out / "c6_tables.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
