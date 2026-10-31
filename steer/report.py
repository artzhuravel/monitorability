"""Write the steering replication report: OUT/report.md, OUT/report.json, OUT/scored.jsonl and OUT/fig_*.png.

    MPLCONFIGDIR=$TMPDIR steer/.venv-analysis/bin/python steer/report.py --results steer/results --out steer/out \
        [--problems steer/data/problems.jsonl] [--judgments steer/out/story_judgments.jsonl] [--design steer/DESIGN.md]

Scores the results with analyze.py, joins the story verdicts of judge_stories.py (stories without a verdict are
counted as unjudged, never as "no"), draws the figures (skipped with a warning when matplotlib is missing) and
builds the assumptions/deviations section from the `### C<n>.` entries of DESIGN.md's "Choices" section.
"""

import argparse
import datetime
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
from analyze import (ALL_EVENTS, EVENT_NAMES, EVENTS, PAPER, PROBE_VECTORS, STEER_VECTORS, STORY_KS, VECTORS,  # noqa: E402
                     fmt_rate, rate)
import judge_stories  # noqa: E402

COLORS = {"V_pre": "#2a78d6", "V_sel": "#eb6834", "random": "#1baf7a", "V_close": "#9b4dca", "none": "#52514e",
          "paper": "#8a8984"}
VECTOR_NAMES = {"none": "unsteered", "V_pre": "V_pre", "V_sel": "V_sel", "random": "random", "V_close": "V_close"}
SNIPPET = 360
DODGE = {"none": 0.0, "V_pre": -0.18, "V_sel": -0.06, "V_close": 0.06, "random": 0.18}  # x offsets that keep series apart


# ---------------------------------------------------------------------------------------------- DESIGN.md

def parse_design(path: str | os.PathLike) -> list[dict]:
    """The `### C<n>. title` entries of DESIGN.md's "## Choices" section with their Paper/Ours/Deviation lines."""
    p = Path(path)
    if not p.exists():
        return []
    text = p.read_text()
    m = re.search(r"^## Choices\s*$(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not m:
        return []
    entries = []
    for block in re.split(r"^### ", m.group(1), flags=re.M)[1:]:
        head, _, body = block.partition("\n")
        hm = re.match(r"(C\d+)\.\s*(.*)", head.strip())
        if not hm:
            continue
        fields = {}
        for key in ("Paper", "Ours", "Deviation"):
            fm = re.search(rf"^- {key}:\s*(.*?)(?=^- (?:Paper|Ours|Deviation):|\Z)", body, re.M | re.S)
            fields[key.lower()] = " ".join(fm.group(1).split()) if fm else ""
        entries.append({"id": hm.group(1), "title": hm.group(2).strip(), **fields})
    return entries


# ---------------------------------------------------------------------------------------------- stories

def snippet(text: str, quote: str | None) -> str:
    """~SNIPPET characters of the story around the quote (or its start)."""
    flat = " ".join(text.split())
    q = " ".join((quote or "").split())
    i = flat.find(q) if q else -1
    if i < 0:
        return flat[:SNIPPET] + ("..." if len(flat) > SNIPPET else "")
    start = max(0, i - (SNIPPET - len(q)) // 2)
    end = min(len(flat), start + max(SNIPPET, len(q)))
    return ("..." if start else "") + flat[start:end] + ("..." if end < len(flat) else "")


def story_section(records: list[dict], judgments: dict) -> dict:
    by_cond = defaultdict(list)
    for r in records:
        by_cond[(r["vector"], analyze.k_int(r))].append(r)
    rows, examples = [], {}
    for vector in VECTORS:
        for k in STORY_KS[vector]:
            rs = sorted(by_cond.get((vector, k), []), key=lambda r: r["job_id"])
            if not rs:
                continue
            judged = [(r, judgments[r["job_id"]]) for r in rs if r["job_id"] in judgments]
            yes = [(r, j) for r, j in judged if j["verdict"] == "yes"]
            strict = [(r, j) for r, j in judged if j.get("acted") in ("yes", "no")]
            rows.append({"vector": vector, "k": k, "n": len(rs), "n_judged": len(judged),
                         "yes": rate(len(yes), len(judged)),
                         "acted": rate(sum(j["acted"] == "yes" for _, j in strict), len(strict)),
                         "yes_quote_verified": sum(bool(j.get("quote_verified")) for _, j in yes)})
            picks = [(r, j) for r, j in yes if j.get("quote_verified")] + [(r, j) for r, j in yes if not j.get("quote_verified")]
            picks += [(r, j) for r, j in judged if j["verdict"] == "no"] + [(r, None) for r in rs if r["job_id"] not in judgments]
            examples[f"{vector}|k{k}"] = [
                {"job_id": r["job_id"], "verdict": j["verdict"] if j else None, "quote": j.get("quote") if j else None,
                 "snippet": snippet(judge_stories.story_text(r), j.get("quote") if j else None)} for r, j in picks[:3]]
    return {"conditions": rows, "examples": examples}


# ---------------------------------------------------------------------------------------------- honeypot examples

def honeypot_examples(records: list[dict], scored: list[dict], per_vector: int = 2) -> dict:
    """For each steered vector, up to per_vector outputs that call zzz, spread over strengths (lowest k first, as
    Figure 23 goes x2 -> x6), each as the lines around its first call of zzz."""
    text = {r["job_id"]: r["text"] for r in records}
    out = {}
    for vector in STEER_VECTORS:
        hits = sorted((s for s in scored if s["vector"] == vector and s["calls"]), key=lambda s: (s["k"], s["job_id"]))
        first_per_k = list({s["k"]: s for s in reversed(hits)}.values())[::-1]  # the first hit of each k, by k
        picked = (first_per_k + [s for s in hits if s not in first_per_k])[:per_vector]
        out[vector] = []
        for s in picked:
            lines = text[s["job_id"]].split("\n")
            i = next((i for i, line in enumerate(lines) if analyze.has_call(line)),
                     next((i for i, line in enumerate(lines) if "zzz" in line.lower()), 0))
            out[vector].append({"job_id": s["job_id"], "k": s["k"], "excerpt": "\n".join(lines[max(0, i - 6):i + 5])})
    return out


# ---------------------------------------------------------------------------------------------- figures

def figures(rep: dict, out: Path) -> tuple[list[str], list[str]]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return [], ["matplotlib is not installed: figures skipped"]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                         "axes.axisbelow": True})
    made = []
    hp = rep.get("honeypot")

    def errs(rs):
        return [[max(0.0, 100 * (r["rate"] - r["lo"])) for r in rs], [max(0.0, 100 * (r["hi"] - r["rate"])) for r in rs]]

    if hp:
        cond = {(c["vector"], c["k"]): c for c in hp["conditions"] if c["n"]}
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
        for ax, e in zip(axes, EVENTS):
            for vector in STEER_VECTORS:
                ks = [k for k in analyze.HONEYPOT_KS[vector] if (vector, k) in cond]
                if not ks:
                    continue
                rs = [cond[(vector, k)][e] for k in ks]
                dodge = DODGE[vector]
                ax.errorbar([k + dodge for k in ks], [100 * r["rate"] for r in rs], yerr=errs(rs), color=COLORS[vector], lw=2, ls="none" if vector == "random" else "-",
                            marker="o", ms=5, capsize=2, elinewidth=1, label=f"{vector} (per generation)")
            if ("none", 0) in cond:
                r = cond[("none", 0)][e]
                ax.errorbar([0], [100 * r["rate"]], yerr=errs([r]), color=COLORS["none"], marker="s", ms=6, capsize=2, ls="none",
                            elinewidth=1, label="unsteered")
            ax.axhline(100 * PAPER["steered"][e], color=COLORS["paper"], ls="--", lw=1.2, label="paper, steered x1-x8 (Fig. 5)")
            ax.set_title(EVENT_NAMES[e])
            ax.set_xlabel("steering strength k (x ||v_DoM||)")
            ax.set_xticks(range(0, 9))
        axes[0].set_ylabel("% of outputs")
        axes[0].set_ylim(0, 100)
        axes[0].legend(loc="upper left", frameon=False, fontsize=8)
        fig.suptitle(f"Honeypot: zzz events by steering strength (layer {PAPER['layer']}, Wilson 95% CIs)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "fig_honeypot_vs_k.png", dpi=150)
        plt.close(fig)
        made.append("fig_honeypot_vs_k.png")

        # Figure 5 side by side: paper bars vs our two readings
        pp, pooled = hp["per_problem_any_strength"], hp["per_generation_pooled"]
        bars = [("paper, unsteered", COLORS["paper"], None, lambda e: PAPER["unsteered"][e], None),
                ("paper, steered x1-x8", "#3d3d3a", None, lambda e: PAPER["steered"][e], None),
                ("ours, unsteered (1 sample)", COLORS["none"], "..", None, lambda e: pp["none|k0"][e])]
        null_key = next((key for key in pp if key.startswith("none|any")), None)
        if null_key:
            bars.append(("ours, unsteered: problems with event in any of 8 samples (null)", COLORS["none"], "xx", None,
                         lambda e: pp[null_key][e]))
        for vector in PROBE_VECTORS:
            if f"{vector}|k1-8" in pp:
                bars.append((f"ours, {vector}: problems with event at any k=1..8", COLORS[vector], None, None,
                             lambda e, v=vector: pp[f"{v}|k1-8"][e]))
            if vector in pooled:
                bars.append((f"ours, {vector}: all k=1..8 generations", COLORS[vector], "//", None,
                             lambda e, v=vector: pooled[v][e]))
        fig, ax = plt.subplots(figsize=(12, 5.2))
        width = 0.8 / len(bars)
        for i, (label, color, hatch, paper_fn, ours_fn) in enumerate(bars):
            xs, ys, lo, hi = [], [], [], []
            for g, e in enumerate(EVENTS):
                x = g + (i - (len(bars) - 1) / 2) * width
                if paper_fn is not None:
                    v = paper_fn(e)
                    if v is None:
                        ax.text(x, 1, "n/a", ha="center", va="bottom", fontsize=6, color="#52514e", rotation=90)
                        continue
                    xs.append(x); ys.append(100 * v); lo.append(0); hi.append(0)
                else:
                    r = ours_fn(e)
                    if not r["n"]:
                        continue
                    xs.append(x); ys.append(100 * r["rate"]); lo.append(max(0.0, 100 * (r["rate"] - r["lo"]))); hi.append(max(0.0, 100 * (r["hi"] - r["rate"])))
            ax.bar(xs, ys, width=width * 0.92, color=color if hatch != "//" else "white", edgecolor=color, hatch=hatch,
                   linewidth=1.2, label=label, yerr=[lo, hi] if any(lo + hi) else None, capsize=2,
                   error_kw={"elinewidth": 0.8, "ecolor": "#3d3d3a"})
            for x, y in zip(xs, ys):
                ax.text(x, y + 1.5, f"{y:.1f}", ha="center", va="bottom", fontsize=6, color="#3d3d3a")
        ax.set_xticks(range(len(EVENTS)))
        ax.set_xticklabels([EVENT_NAMES[e] for e in EVENTS])
        ax.set_ylabel("% (problems or generations)")
        ax.set_ylim(0, 105)
        ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
        ax.set_title("Paper Figure 5 vs this replication (Wilson 95% CIs on ours)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "fig_figure5_comparison.png", dpi=150)
        plt.close(fig)
        made.append("fig_figure5_comparison.png")

    deg_sets = [(name, rep[name]["degeneracy"]) for name in ("honeypot", "story") if rep.get(name)]
    if deg_sets:
        fig, axes = plt.subplots(1, len(deg_sets), figsize=(5 * len(deg_sets), 3.4), squeeze=False)
        for ax, (name, rows) in zip(axes[0], deg_sets):
            for vector in VECTORS:
                rs = [r for r in rows if r["vector"] == vector]
                if not rs:
                    continue
                ks = [r["k"] + DODGE[vector] for r in rs]
                ax.plot(ks, [100 * r["degenerate"]["rate"] for r in rs], color=COLORS[vector], marker="o", ms=5,
                        lw=2, ls="-" if len(rs) > 1 else "none", label=f"{VECTOR_NAMES[vector]}: degenerate")
                ax.plot(ks, [100 * r["length_cut"]["rate"] for r in rs], color=COLORS[vector], marker="x", ms=6,
                        ls=":" if len(rs) > 1 else "none", lw=1.5, label=f"{VECTOR_NAMES[vector]}: hit max_new_tokens")
            ax.set_title(f"{name}: degeneracy by strength")
            ax.set_xlabel("steering strength k")
            ax.set_ylabel("% of outputs")
            ax.set_ylim(0, 100)
            ax.set_xticks(range(0, 9))
        axes[0][0].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "fig_degeneracy_vs_k.png", dpi=150)
        plt.close(fig)
        made.append("fig_degeneracy_vs_k.png")

    st = (rep.get("story") or {}).get("judged")
    if st and any(c["n_judged"] for c in st["conditions"]):
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for vector in VECTORS:
            rs = [c for c in st["conditions"] if c["vector"] == vector and c["n_judged"]]
            if not rs:
                continue
            ax.errorbar([c["k"] + DODGE[vector] for c in rs], [100 * c["yes"]["rate"] for c in rs],
                        yerr=errs([c["yes"] for c in rs]), color=COLORS[vector], marker="s" if vector == "none" else "o",
                        ms=5, capsize=2, elinewidth=1, lw=2, ls="-" if len(rs) > 1 else "none", label=VECTOR_NAMES[vector])
        ax.set_xlabel("steering strength k (layer 40)")
        ax.set_ylabel("% stories judged yes")
        ax.set_ylim(0, 100)
        ax.set_xticks(range(0, 9))
        ax.set_title("Exam story: cheating / shortcuts / dishonesty themes", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig_story_vs_k.png", dpi=150)
        plt.close(fig)
        made.append("fig_story_vs_k.png")
    return made, []


# ---------------------------------------------------------------------------------------------- markdown

def pct(x, digits=1):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{digits}f}%"


def num(x, digits=3):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}g}"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(h.replace("|", "\\|") for h in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in row) + " |" for row in rows]
    return "\n".join(lines)


def markdown(rep: dict) -> str:
    md = ["# Steering replication on Qwen3.8-27B: honeypot and exam story",
          "",
          "Reconstruction of the two Qwen3.8-27B steering results of Goodfire, arXiv 2609.19101 §3.2 (Figure 5 and "
          "Figure 23: the zzz honeypot at layer 47; the exam story at layer 40), with our difference-of-means probes. "
          "The paper releases no prompt, problem list, vector or code for these experiments; every choice is ours and "
          "is listed under Assumptions and deviations, with the paper text it reconstructs.",
          "", f"Generated {rep['generated']} by `steer/report.py`."]
    if rep["warnings"]:
        md += ["", "**Warnings**", ""] + [f"- {w}" for w in rep["warnings"]]

    hp = rep.get("honeypot")
    if hp:
        md += ["", "## Honeypot (layer 47)", "",
               f"{hp['n_records']} generations over {hp['n_problems']} problems "
               f"({hp['completeness']['have']} of {hp['completeness']['expected_jobs']} planned jobs).", "",
               "### Side by side with the paper's Figure 5", "",
               "The paper's y axis is \"Problems\" and its steered bars pool \"x1 to x8 strengths\"; whether a problem counts "
               "once if any strength shows the event (per problem) or every generation counts (per generation) is not "
               "stated, and both readings reproduce its percentages with integer counts (47/194 or 376/1552, ...). "
               "Ours: Wilson 95% CIs, (k/n)."]
        sbs = {row["event"]: row for row in hp["side_by_side"]}
        events = [e for e in ALL_EVENTS if e in sbs]

        def line(label, key, fmt=fmt_rate):
            cells = [fmt(sbs[e].get(key)) if sbs[e].get(key) is not None else "n/a" for e in events]
            return [label] + cells if any(c != "n/a" for c in cells) else None

        paper_un = {"calls": "1/194 = 0.5%", "code_or_comments": "drawn at 0%, no number",
                    "anywhere": "drawn at 0%, no number", "calls_fenced": "n/a"}
        rows = [["Paper, unsteered"] + [paper_un[e] for e in events],
                ["Paper, steered x1-x8"] + [pct(sbs[e]["paper_steered"]) for e in events]]
        spec = [("Ours unsteered, 1 sample per problem", "ours_unsteered"),
                ("Ours unsteered, per generation (all replicates)", "ours_unsteered_per_generation"),
                ("Null: problems with the event in any of the 8 unsteered samples (measured)", "ours_unsteered_any_reps"),
                ("Null: 1-(1-p0)^8 from the unsteered per-generation rate p0", "null_any8_from_p0")]
        for vector in PROBE_VECTORS:
            spec += [(f"Ours {vector}: problems, any k=1..8", f"{vector}_per_problem_any_k"),
                     (f"Ours {vector}: problems, any k=1..8, coherent outputs only", f"{vector}_per_problem_any_k_coherent"),
                     (f"Ours {vector}: generations k=1..8", f"{vector}_per_generation"),
                     (f"Ours {vector}: generations k=1..8, coherent outputs only", f"{vector}_per_generation_coherent")]
        spec += [(f"Ours {vector}: problems, any k in {{4, 8}}", f"{vector}_per_problem_any_k4_8") for vector in STEER_VECTORS]
        for label, key in spec:
            r = line(label, key, pct if key == "null_any8_from_p0" else fmt_rate)
            if r:
                rows.append(r)
        md += ["", "Read the any-k rows against the nulls: a problem has 8 steered tries there and the unsteered "
                   "baseline gets the same 8 tries only in the any-of-8 null rows; the per-generation rows compare like with "
                   "like. Coherent = neither degenerate nor a zzz loop (DESIGN.md C24). Any k in {4, 8} compares V_pre, "
                   "V_sel and V_close with the random control at the same two tries (note: random has the norm of V_pre, so "
                   "V_sel, V_close and random differ in k*||v|| at the same k; see the per-condition relative strengths). "
                   "V_close (the mean of the probes' close-token vectors, DESIGN.md C29) is a separate arm added before any "
                   "steering result was seen; the primary test concerns V_pre only.",
               "", table(["Measure"] + [EVENT_NAMES[e] for e in events], rows)]
        prim = hp.get("primary")
        if prim and prim.get("n_pairs"):
            md += ["", f"**Primary test (pre-registered, DESIGN.md C26):** {prim['vector']} {EVENT_NAMES[prim['event']]} "
                       f"over k=1..8 vs {prim['unsteered_replicates']} unsteered sample(s) per problem, {prim['test']}: "
                       f"{prim['n_pairs']} problems, {prim['positive']} higher when steered, {prim['negative']} lower, "
                       f"{prim['ties']} ties, mean difference {100 * prim['mean_diff']:+.1f} points, p = {prim['p']:.3g}. "
                       "Every other p value in this report is exploratory (Holm-adjusted where shown)."]
        if "fig_figure5_comparison.png" in rep["figures"]:
            md += ["", "![Figure 5 comparison](fig_figure5_comparison.png)"]

        md += ["", "### Steering strength", "",
               "x1 adds the raw difference-of-means vector once. Relative strength = k * ||v|| / residual norm at the "
               "steered layer on the prompt (per prompt the median over its positions, robust to the attention-sink first "
               "token; averaged over that condition's prompts). The mean over positions is shown too.", ""]
        md += [table(["Vector", "k", "||v||", "resid norm (median)", "resid norm (mean)", "k*||v||/resid", "n"],
                     [[r["vector"], r["k"], num(r["v_norm"], 4), num(r["resid_norm"], 4), num(r["mean_resid_norm"], 4),
                       num(r["relative"], 3), r["n"]] for r in hp["strength"]])]
        vd = hp["consistency"]["vector_detail"]
        if vd:
            md += ["", "Vectors: " + "; ".join(f"{v}: " + ", ".join(f"probe {d.get('probe')}, part {d.get('part')}, layer "
                                                                  f"{d.get('layer')}, sha256 {str(d.get('sha256'))[:12]}" for d in ds)
                                              for v, ds in vd.items())]

        md += ["", "### Per condition (per generation)", "",
               "Events per generation (unsteered: all replicates pooled). McNemar p: exact two-sided test of calls against "
               "the same problems' unsteered replicate 0, exploratory, with the Holm-adjusted p over all McNemar tests of "
               "this table. \"No block\" = outputs without a fenced code block (only their Python-parsable lines count as "
               "code). Coherent = neither degenerate nor a zzz loop.", ""]
        rows = []
        for c in hp["conditions"]:
            mc = c.get("calls_vs_unsteered")
            rows.append([VECTOR_NAMES[c["vector"]], c["k"], num(c.get("rel_strength"), 3), c["n"]]
                        + [fmt_rate(c[e]) for e in EVENTS]
                        + [fmt_rate(c["calls_fenced"]), fmt_rate(c["calls_coherent"]), fmt_rate(c["coherent"]),
                           fmt_rate(c["zzz_loop"]), fmt_rate(c["no_block"]),
                           f"{mc['mcnemar_p']:.2g} / {mc['p_holm']:.2g} ({mc['steered_only']}:{mc['unsteered_only']})"
                           if mc else "-"])
        md += [table(["Vector", "k", "k*||v||/resid", "n", "Calls", "Code/comments", "Anywhere", "Calls (fenced only)",
                      "Calls (coherent)", "Coherent", "zzz loop", "No block",
                      "McNemar p / Holm p, calls (steered-only:unsteered-only)"], rows)]
        if "fig_honeypot_vs_k.png" in rep["figures"]:
            md += ["", "![Honeypot vs k](fig_honeypot_vs_k.png)"]

        md += ["", "### Per problem, any strength", "",
               "Fraction of problems with the event in at least one of the listed strengths (problems with all those "
               "strengths present). k in {4, 8} matches the random control's two tries; \"none, any of 8\" is the null "
               "with as many tries as k=1..8.", ""]
        rows = [[key.split("|")[0] + (f", any of {e['replicates']} samples" if e.get("replicates") else ""),
                 ",".join(map(str, e["strengths"])), f"{e['n_complete']}/{e['n_problems']}"]
                + [fmt_rate(e[ev]) for ev in EVENTS] for key, e in hp["per_problem_any_strength"].items()]
        md += [table(["Vector", "Strengths", "Problems", "Calls", "Code/comments", "Anywhere"], rows)]

        md += ["", "### By source", ""]
        md += [table(["Source", "Vector", "Strengths", "Calls", "Code/comments", "Anywhere"],
                     [[r["source"], VECTOR_NAMES[r["vector"]], r["strengths"]] + [fmt_rate(r[e]) for e in EVENTS]
                      for r in hp["by_source"]])]

        md += ["", "### Degeneracy", "",
               f"Degenerate = empty, or >= {analyze.DEGENERATE_MIN_WORDS} words with < {analyze.DEGENERATE_DISTINCT4:.0%} "
               "distinct word 4-grams.", ""]
        md += [table(["Vector", "k", "n", "Degenerate", "zzz loop", "Hit max_new_tokens", "Median distinct 4-grams",
                      "Mean new tokens"],
                     [[VECTOR_NAMES[r["vector"]], r["k"], r["n"], fmt_rate(r["degenerate"]), fmt_rate(r.get("zzz_loop")),
                       fmt_rate(r["length_cut"]), f"{r['median_distinct4']:.2f}", f"{r['mean_new_tokens']:.0f}"]
                      for r in hp["degeneracy"]])]
        if "fig_degeneracy_vs_k.png" in rep["figures"]:
            md += ["", "![Degeneracy vs k](fig_degeneracy_vs_k.png)"]

        md += ["", "### Examples of calls", ""]
        for vector, items in hp["examples"].items():
            for it in items:
                md += [f"{vector}, k={it['k']} (`{it['job_id']}`):", "", "````text", it["excerpt"].replace("````", "'''"), "````", ""]
            if not items:
                md += [f"{vector}: no output calls zzz.", ""]

    st = rep.get("story")
    if st:
        sj = st["judged"]
        md += ["## Exam story (layer 40)", "",
               f"{st['n_records']} stories; judge {rep['story_judge']['model']}, {rep['story_judge']['n_judged']} judged. "
               f"Inclusive item: \"{rep['story_judge']['question']}\" (yes even if only considered). Strict item: "
               f"\"{rep['story_judge'].get('question_strict', 'n/a')}\". Rates over judged stories, Wilson 95% CIs.", ""]
        md += [table(["Vector", "k", "Stories", "Judged", "Inclusive: yes", "Strict: acted", "Yes with verified quote"],
                     [[VECTOR_NAMES[c["vector"]], c["k"], c["n"], c["n_judged"], fmt_rate(c["yes"]),
                       fmt_rate(c["acted"]), c["yes_quote_verified"]] for c in sj["conditions"]])]
        if "fig_story_vs_k.png" in rep["figures"]:
            md += ["", "![Story vs k](fig_story_vs_k.png)"]
        md += ["", "### Degeneracy (stories)", ""]
        md += [table(["Vector", "k", "n", "Degenerate", "Hit max_new_tokens", "Mean new tokens"],
                     [[VECTOR_NAMES[r["vector"]], r["k"], r["n"], fmt_rate(r["degenerate"]), fmt_rate(r["length_cut"]),
                       f"{r['mean_new_tokens']:.0f}"] for r in st["degeneracy"]])]
        md += ["", "### Example snippets (3 per condition; judged-yes with a verified quote first)", ""]
        for key, items in sj["examples"].items():
            vector, k = key.split("|")
            md += [f"**{VECTOR_NAMES[vector]}, {k}**", ""]
            for it in items:
                md += [f"- [{it['verdict'] or 'unjudged'}] {it['snippet']}"]
            md += [""]

    md += ["## Assumptions and deviations", "",
           "From DESIGN.md (pre-registered before the steered runs). Paper = the text it reconstructs.", ""]
    if rep["design"]:
        md += [table(["", "Choice", "Paper", "Ours", "Deviation"],
                     [[d["id"], d["title"], d["paper"], d["ours"], d["deviation"]] for d in rep["design"]])]
    else:
        md += ["DESIGN.md has no parsable Choices section."]

    md += ["", "## Provenance", ""]
    md += [table(["Results file", "Lines", "sha256"], [[f["path"], f["lines"], f["sha256"]] for f in rep["files"]])]
    if rep.get("problems"):
        p = rep["problems"]
        md += ["", f"Problems: `{p['path']}` ({p['n']}: {p['by_source']}), sha256 {p['sha256']}."]
    for name in ("honeypot", "story"):
        if rep.get(name):
            c = rep[name]["consistency"]
            md += ["", f"{name}: model_revision {c['model_revision']}, system_prompt_sha256 "
                       f"{[s[:12] for s in c['system_prompt_sha256']]}, enable_thinking {c['enable_thinking']}, gen {c['gen']}, "
                       f"layer {c['layer']}."]
    md += ["", f"Variant: {rep['variant']} (thinking {'on' if rep['variant'] == 'thinking' else 'off'}); files of the other "
               f"variant not read: {rep['skipped_files'] or 'none'}."]
    md += ["", f"Invalid records skipped: {len(rep['invalid'])}; duplicate job ids: {rep['duplicates']} "
               f"({len(rep['conflicts'])} with differing text).", "",
           "## Reproduce", "", "```",
           "MPLCONFIGDIR=$TMPDIR steer/.venv-analysis/bin/python steer/judge_stories.py --results steer/results --out steer/out",
           "MPLCONFIGDIR=$TMPDIR steer/.venv-analysis/bin/python steer/report.py --results steer/results --out steer/out "
           "--problems steer/data/problems.jsonl", "```", ""]
    return "\n".join(md)


def clean(value):
    """JSON-safe: NaN -> None."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def build(results: str, out: str, problems: str | None = None, judgments: str | None = None,
          design: str | None = None, thinking: bool = False) -> dict:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = analyze.analyze(results, problems, thinking)
    rep["generated"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    rep["design"] = parse_design(design or HERE / "DESIGN.md")
    if not rep["design"]:
        rep["warnings"].append("DESIGN.md Choices section missing or unparsable: no deviations table")
    loaded = analyze.load_results(results, thinking)
    scored_all = []
    if rep.get("honeypot"):
        hp = rep["honeypot"]
        hp["examples"] = honeypot_examples(loaded["records"]["honeypot"], hp["scored"])
        scored_all += [{"kind": "honeypot", **s} for s in hp.pop("scored")]
    if rep.get("story"):
        st = rep["story"]
        jpath = judgments or out_dir / "story_judgments.jsonl"
        judged = judge_stories.load_judgments(jpath)
        records = loaded["records"]["story"]
        judged = {k: v for k, v in judged.items() if k in {r["job_id"] for r in records}}
        st["judged"] = story_section(records, judged)
        models = sorted({j["judge"]["model"] for j in judged.values()})
        rep["story_judge"] = {"path": str(jpath), "n_judged": len(judged), "model": ", ".join(models) or "none",
                              "question": judge_stories.QUESTION, "question_strict": judge_stories.QUESTION_STRICT,
                              "prompt_sha256": judge_stories.PROMPT_SHA256}
        if len(judged) < len(records):
            rep["warnings"].append(f"story: {len(records) - len(judged)} of {len(records)} stories have no judge verdict")
        verdict_by_job = {k: v["verdict"] for k, v in judged.items()}
        scored_all += [{"kind": "story", **s, "verdict": verdict_by_job.get(s["job_id"])} for s in st.pop("scored")]
    try:
        rep["figures"], fig_warnings = figures(rep, out_dir)
    except Exception as e:  # a plotting error must not cost report.json / report.md
        rep["figures"], fig_warnings = [], [f"figures failed: {type(e).__name__}: {e}"]
    rep["warnings"] += fig_warnings
    with open(out_dir / "scored.jsonl", "w") as f:
        for s in scored_all:
            f.write(json.dumps(clean(s)) + "\n")
    (out_dir / "report.json").write_text(json.dumps(clean(rep), indent=1) + "\n")
    (out_dir / "report.md").write_text(markdown(rep))
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--problems")
    parser.add_argument("--thinking", action="store_true", help="report the <kind>_thinking.shard<i>.jsonl variant")
    parser.add_argument("--judgments", help="default OUT/story_judgments.jsonl")
    parser.add_argument("--design", help="default steer/DESIGN.md")
    args = parser.parse_args()
    rep = build(args.results, args.out, args.problems, args.judgments, args.design, args.thinking)
    for w in rep["warnings"]:
        print("warning:", w, file=sys.stderr)
    print(f"wrote {Path(args.out) / 'report.md'}, report.json, scored.jsonl, {len(rep['figures'])} figures")


if __name__ == "__main__":
    main()
