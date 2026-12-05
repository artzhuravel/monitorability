"""Data locations shared by the two_tests scripts.

Every input is a command-line path. A default is relative to the data root (--data, else $MONITORABILITY_DATA, else
~/data/monitorability); inputs without a default must be given. Outputs always go to --out.
"""
import argparse
import os
import pathlib

DATA = pathlib.Path(os.environ.get("MONITORABILITY_DATA", "~/data/monitorability")).expanduser()
TT = "probe-eval/two-tests-2026-12-04"  # inputs prepared for these analyses (units, Goodfire features)


class Rel:
    """A default path relative to the data root, resolved after parsing."""

    def __init__(self, rel):
        self.rel = rel

    def __repr__(self):
        return f"DATA/{self.rel}"


def parser(doc):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=pathlib.Path, default=DATA,
                   help="data root (default $MONITORABILITY_DATA or ~/data/monitorability)")
    return p


def path_arg(p, flag, rel=None, help=""):
    """--flag PATH, defaulting to DATA/rel; rel None makes it required."""
    if rel is None:
        p.add_argument(flag, type=pathlib.Path, required=True, help=help)
    else:
        p.add_argument(flag, type=pathlib.Path, default=Rel(rel), help=f"{help} (default DATA/{rel})")


def out_arg(p):
    p.add_argument("--out", type=pathlib.Path, required=True, help="output folder (created)")


def goodfire_args(p):
    """The split, render, Goodfire scores and probe selection the probe_eval analyses use."""
    path_arg(p, "--split", "probe-eval/split-v2", "split.py output (passages.jsonl, rollouts.jsonl)")
    path_arg(p, "--render", "probe-eval/render-v1", "render.py output")
    path_arg(p, "--scores", "probe-eval/scores-v1", "score.py output for the Goodfire probes")
    path_arg(p, "--probes-meta", "pod-a100-2026-10-24/probes/meta.json", "Goodfire probes meta.json")
    path_arg(p, "--selection-report", "probe-eval/selection-v2/report.json", "select_probe.py report")


def contrast_args(p):
    """Scores and selection of the synthetic exploit_fixture probes (contrastgen pairs)."""
    path_arg(p, "--ef-scores", "ef-probes-v1/full-subset/scores", "score.py output for the exploit_fixture probes")
    path_arg(p, "--ef-meta", "ef-probes-v1/full-subset/probes/meta.json", "exploit_fixture probes meta.json")
    path_arg(p, "--ef-report", "ef-probes-v1/selection-full-ef/report.json", "exploit_fixture selection report")


def parse(p, argv=None):
    """Parse, resolve DATA-relative defaults, create --out."""
    args = p.parse_args(argv)
    args.data = args.data.expanduser()
    for k, v in vars(args).items():
        if isinstance(v, Rel):
            setattr(args, k, args.data / v.rel)
        elif isinstance(v, pathlib.Path):
            setattr(args, k, v.expanduser())
    if getattr(args, "out", None) is not None:
        args.out.mkdir(parents=True, exist_ok=True)
    return args


def goodfire_data(args):
    """select_probe.Data over the Goodfire scores."""
    import select_probe as sp
    return sp.Data(args.render, args.scores, args.probes_meta, args.split)
