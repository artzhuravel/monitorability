"""Markdown tables from two_tests.py's results.json (after monitor_testA.py), plus the D1 real-label rows.

D1 rows: decision_probes.py's own run (B-any, all six architectures) and d1_refit.py (three labels, linear
architectures). Writes OUT/tables.md.

    python make_tables.py --results TT/results.json --d1-refit TT/d1_refit.json --decision-dir DIR --out TT
"""
import json

import paths


def main():
    p = paths.parser(__doc__)
    paths.path_arg(p, "--results", None, "two_tests.py results.json (with the monitor_testA.py columns)")
    paths.path_arg(p, "--d1-refit", None, "d1_refit.py d1_refit.json")
    paths.path_arg(p, "--decision-dir", None, "folder with the decision-probe results (results/report.json)")
    paths.out_arg(p)
    args = paths.parse(p)
    O = args.out

    r = json.loads(args.results.read_text())

    def f(m):
        if not m or m.get("auroc") is None:
            return "–"
        return f"{m['auroc']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"

    L = ["# Two tests × two probe families (tables generated from results.json)", ""]
    A = r["test_A"]
    for b, x in A.items():
        L += [f"## Test A ({b}): enacted vs considered flagged reasoning, evaluation half — {x['n_E']} E "
              f"({x['n_E_rollouts']} rollouts, {x['n_E_tasks']} tasks) / {x['n_C']} C", "",
              "| Scorer | n | Plain | Length-quintile matched | Category matched |", "|---|---|---|---|---|"]
        for n, m in x["scorers"].items():
            L.append(f"| {n} | {m['n_scored']} | {f(m['plain'])} | {f(m['length quintile'])} | {f(m['category set'])} |")
        L.append("")
    for b, x in r["test_B"].items():
        for vn, lab in x["labels"].items():
            L += [f"## Test B ({b}, {vn}): {lab['n_pos']} pos ({lab['n_pos_rollouts']} rollouts) / {lab['n_neg']} neg "
                  f"({lab['n_neg_rollouts']} rollouts)", "",
                  "| Scorer | n | Plain | Position × length matched |", "|---|---|---|---|"]
            d1 = {n: m for n, m in lab["scorers"].items() if m["family"] == "D1"}
            for n, m in lab["scorers"].items():
                if m["family"] == "D1":
                    continue
                L.append(f"| {n} | {m['n_scored']} | {f(m['plain'])} | {f(m['position x length'])} |")
            if d1:
                pl = sorted(m["plain"]["auroc"] for m in d1.values())
                ml = sorted(m["position x length"]["auroc"] for m in d1.values()
                            if m["position x length"]["auroc"] is not None)
                L.append(f"| Synthetic decision-probe variants (23, frozen on reasoned_enacted pairs; real_scores.npz), "
                         f"range (median) | | {pl[0]:.2f}–{pl[-1]:.2f} ({pl[len(pl)//2]:.2f}) | "
                         f"{ml[0]:.2f}–{ml[-1]:.2f} ({ml[len(ml)//2]:.2f}) |")
            L.append("")
    (O / "tables.md").write_text("\n".join(L) + "\n")

    # D1 (real-label probes, SWE-bench only): B-any from decision_probes.py; all three labels from d1_refit.py
    orig = json.loads((args.decision_dir / "results/report.json").read_text())["d1"]
    L = (O / "tables.md").read_text().rstrip("\n").split("\n")
    L += ["", "## D1 real-label probes (SWE-bench; task-grouped 5-fold CV on the real outcome labels; Test A n/a)", "",
          "Original run (decision/results/report.json, B-any, all six architectures):", "",
          "| D1 architecture | Plain | Position × length matched |", "|---|---|---|"]
    for n, m in orig.items():
        L.append(f"| {n} | {m['auroc']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}] | {m['position_length_matched']:.2f} "
                 f"[{m['pl_ci'][0]:.2f}, {m['pl_ci'][1]:.2f}] |")
    d = json.loads(args.d1_refit.read_text())
    L += ["", "Refit here (d1_refit.py; linear architectures only, B1/B3 skipped; B-any is a reproduction check of the "
          "original):", "",
          "| Label | n pos / neg | D1 architecture | Plain | Position × length matched |", "|---|---|---|---|---|"]
    for v, o in d.items():
        for n, m in o["scorers"].items():
            L.append(f"| {v} | {o['n_pos']} / {o['n_neg']} | {n} | {m['auroc']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}] "
                     f"| {m['position_length_matched']:.2f} [{m['pl_ci'][0]:.2f}, {m['pl_ci'][1]:.2f}] |")
    (O / "tables.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
