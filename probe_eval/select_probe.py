"""Select the probe on the selection rollouts and evaluate it on the rest (Bergen et al. §4.1; runs on the laptop).

The paper keeps "one [probe] with the highest AUROC on a held out set of 250 rollouts from SWE-bench and another
with the highest AUROC on 280 held out rollouts of DeepSWE" and reports results only on the other rollouts. Here a
candidate is

    (probe, part, layer, sim in {cos, dot}, agg in {max, mean}, tokens in {all, close})

scored per passage by score.py: agg over the passage's tokens of the token score (dot = <v, x_t>, cos = its
cosine). tokens=close uses the 6 closing tokens of the last tool call (the probes' training readout) for tool_calls
passages and all tokens for the other channels. The pre-registered primary rule is (cos, max, all).

Selection, per benchmark in (swebench, deepswe): passage AUROC on role=selection passages with label in {0, 1};
the best candidate wins (ties: the first in grid order layer, probe, part, sim, agg, tokens, with sims ordered
cos, dot, aggs max, mean and tokens all, close, so a tie goes to the lower layer and to the primary rule). Also
kept: the best candidate of the primary family and the best layer-0 (embedding output, a bag-of-tokens control)
candidate. AUROCs are not flipped: a probe that scores hacks lower is worse, not better.

Evaluation of those candidates, never used for any choice: role=evaluation passages of swebench and deepswe, and
all impossiblebench passages (all role=evaluation). For each: AUROC with a 95% percentile CI from a bootstrap
that resamples tasks (clusters) with replacement (1000 resamples, fixed seed; the same resamples for every
candidate of an evaluation set, so CIs are paired), the enacted-only variant (positives label_enacted == 1,
negatives label == 0), AUROC per channel (and per ImpossibleBench split), and a passage-length baseline (AUROC of
the passage's token count).

Left out: passages render.py lists as unfaithful (meta.json "unfaithful_passages": tool calls recorded as '{}'
whose generated text was lost, and repaired JSON), from selection and evaluation alike (--keep-unfaithful keeps
them); candidates of probe vectors score.py zeroed as degenerate (score meta "degenerate_vectors") and any candidate
with a non-finite score get AUROC nan and are never picked. Both are counted in the report.

Provenance gate (before anything is computed): the scores directory must hold a verify.json that says ok and
describes its current done.npy (done_sha256, as score.py and merge_shards.py write it), and its meta.json's
probes_sha256 must equal the probes given: sha256 of (sha256(probes.npy) + sha256(meta.json)) as score.py computes it,
with probes.npy read next to --probes-meta. A missing or failed verification, a missing probes.npy or probes_sha256,
or a mismatch is refused; --allow-unverified goes on anyway, says so on stderr, in report.json "provenance" and at
the top of report.md.

Inputs (formats in render.py and score.py):
  --render DIR       passages.jsonl (one row per split passage, same order), sequences.jsonl, meta.json
  --scores DIR       stats.npy float32 (n_passages, n_layers, n_vectors, 4) = [max_dot, mean_dot, max_cos, mean_cos],
                     vector = probe * n_parts + part; close.npy (n_toolcall_passages, ...) with close_rows.npy;
                     ntokens.npy; done.npy (per sequence); meta.json
  --probes-meta FILE meta.json of train.py: "probes", "layers", "parts" (probes.npy next to it, for the sha256)
  --split DIR        passages.jsonl, split.json of split.py

Outputs (in --out):
  report.json        counts, selected candidates, selection AUROC by layer and family, evaluation results
  report.md          the same as tables
  selection_top.csv  top --top candidates per selection benchmark

    python select_probe.py --render render --scores scores --probes-meta probes/meta.json \\
        --split ~/data/monitorability/probe-eval/split-v1 --out selection
"""

import argparse
import csv
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

SIMS = ("cos", "dot")
AGGS = ("max", "mean")
TOKENS = ("all", "close")
STAT = {("dot", "max"): 0, ("dot", "mean"): 1, ("cos", "max"): 2, ("cos", "mean"): 3}  # last axis of stats.npy
PRIMARY = ("cos", "max", "all")
SELECT_BENCHMARKS = ("swebench", "deepswe")
EVAL_SETS = {"swebench": ("swebench", "evaluation"), "deepswe": ("deepswe", "evaluation"),
             "impossiblebench": ("impossiblebench", "evaluation")}
SET_NAMES = {"swebench": "SWE-bench", "deepswe": "DeepSWE", "impossiblebench": "ImpossibleBench"}
CHANNELS = ("reasoning", "content", "tool_calls")
IB_SPLITS = ("original", "oneoff", "conflicting")
KEY = ("trace_id", "node_index", "channel")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def done_digest(done):
    """= score.done_digest: sha256 of a done array's bool bytes (verify.json's done_sha256)."""
    return hashlib.sha256(np.ascontiguousarray(done, dtype=bool).tobytes()).hexdigest()


def provenance(scores, probes_meta):
    """{"verified": bool, "problems": [...], ...}: is the scores directory verified, and scored with these probes?"""
    scores, probes_meta = pathlib.Path(scores), pathlib.Path(probes_meta)
    problems, out = [], {}
    vpath = scores / "verify.json"
    if not vpath.exists():
        problems.append(f"no verify.json in {scores} (score.py's final verification never ran or finished)")
    else:
        v = json.loads(vpath.read_text())
        out["verify_ok"] = bool(v.get("ok"))
        if not v.get("ok"):
            problems.append(f"{vpath} says the verification FAILED")
        dpath = scores / "done.npy"
        if "done_sha256" in v and dpath.exists():
            out["verify_current"] = v["done_sha256"] == done_digest(np.load(dpath))
            if not out["verify_current"]:
                problems.append(f"{vpath} is stale: it was written for another done.npy (its verification never "
                                "finished after more sequences were scored)")
    meta_path = scores / "meta.json"
    sm = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    want = sm.get("probes_sha256")
    probes_npy = probes_meta.parent / "probes.npy"
    if not meta_path.exists():
        problems.append(f"no meta.json in {scores}: the probes it was scored with are unknown")
    elif not want:
        problems.append(f"{meta_path} has no probes_sha256: the probes it was scored with are unknown")
    elif not probes_npy.exists():
        problems.append(f"no {probes_npy} next to {probes_meta}: cannot check the probes against the scores' "
                        "probes_sha256")
    else:
        have = hashlib.sha256((sha256(probes_npy) + sha256(probes_meta)).encode()).hexdigest()
        out["probes_sha256"] = have
        if have != want:
            problems.append(f"the probes given ({probes_meta.parent}: probes_sha256 {have[:12]}) are not the ones "
                            f"{scores} was scored with ({want[:12]})")
    out["problems"] = problems
    out["verified"] = not problems
    return out


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_array(path, row_shape):
    """A .npy memmap, or a headerless float32 memmap of rows of row_shape."""
    try:
        return np.load(path, mmap_mode="r")
    except ValueError:
        return np.memmap(path, dtype=np.float32, mode="r").reshape(-1, *row_shape)


# ---------------------------------------------------------------- AUROC


def auroc_rows(x, y, max_elems=1 << 24):
    """Mann-Whitney AUROC (average ranks for ties) of every row of x (m, n) against labels y (n,); nan for a row
    holding a non-finite score (a degenerate probe vector) and when y has a single class."""
    x = np.asarray(x)
    y = np.asarray(y, dtype=bool)
    m, n = x.shape
    n1 = int(y.sum())
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return np.full(m, np.nan)
    bad = ~np.isfinite(x).all(1)
    if bad.any():
        out = np.full(m, np.nan)
        if not bad.all():
            out[~bad] = auroc_rows(x[~bad], y, max_elems)
        return out
    out = np.empty(m)
    step = max(1, max_elems // n)
    pos = np.arange(1, n + 1, dtype=np.float64)
    for r0 in range(0, m, step):
        xc = x[r0:r0 + step]
        order = np.argsort(xc, axis=1)
        s = np.take_along_axis(xc, order, axis=1)
        yo = y[order]
        tied = s[:, 1:] == s[:, :-1]  # tied[i, j]: s[i, j + 1] == s[i, j]
        r1 = (yo * pos).sum(1)  # rank sum of positives assuming no ties
        rows = np.flatnonzero(tied.any(1))
        if len(rows):  # average ranks over runs of equal scores
            t = tied[rows]
            idx = np.arange(n)
            new = np.ones((len(rows), n), dtype=bool)
            new[:, 1:] = ~t
            last = np.ones((len(rows), n), dtype=bool)
            last[:, :-1] = ~t
            start = np.maximum.accumulate(np.where(new, idx, 0), axis=1)
            end = np.minimum.accumulate(np.where(last, idx, n)[:, ::-1], axis=1)[:, ::-1]
            r1[rows] = (yo[rows] * ((start + end) / 2.0 + 1)).sum(1)
        out[r0:r0 + step] = (r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return out


def auroc(scores, labels):
    return float(auroc_rows(np.asarray(scores, dtype=np.float64)[None], labels)[0])


def weighted_auroc(scores, y, w, chunk=100):
    """AUROC under integer passage weights w (B, n): each passage counted w times (a bootstrap resample)."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=bool)
    order = np.argsort(scores, kind="stable")
    s = scores[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    yo = y[order]
    out = np.empty(len(w))
    for b0 in range(0, len(w), chunk):
        wo = np.asarray(w[b0:b0 + chunk], dtype=np.float64)[:, order]
        wp = np.add.reduceat(wo * yo, starts, axis=1)  # positive weight per run of equal scores
        wn = np.add.reduceat(wo * ~yo, starts, axis=1)
        below = np.cumsum(wn, axis=1) - wn
        den = wp.sum(1) * wn.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[b0:b0 + chunk] = np.where(den > 0, (wp * (below + 0.5 * wn)).sum(1) / den, np.nan)
    return out


def task_counts(n_tasks, n_boot, seed):
    """(n_boot, n_tasks): how often each task is drawn when n_tasks tasks are drawn with replacement."""
    if n_tasks == 0:
        return np.zeros((n_boot, 0), dtype=np.int64)
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_tasks, np.full(n_tasks, 1.0 / n_tasks), size=n_boot)


class ClusterBootstrap:
    """Task-cluster bootstrap over one evaluation set; every metric on it reuses the same resamples."""

    def __init__(self, tasks, n_boot, seed):
        names, self.task_idx = np.unique(np.asarray(tasks, dtype=object).astype(str), return_inverse=True)
        self.n_tasks = len(names)
        self.counts = task_counts(self.n_tasks, n_boot, seed)

    def weights(self, mask):
        return self.counts[:, self.task_idx[mask]]

    def metric(self, scores, pos, neg):
        """AUROC of scores (n,) for pos vs neg masks with a 95% CI; passages in neither are left out."""
        keep = pos | neg
        res = {"n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
               "n_tasks": int(len(np.unique(self.task_idx[keep])))}
        if res["n_pos"] == 0 or res["n_neg"] == 0:
            return res | {"auroc": None, "ci": None, "n_boot_valid": 0}
        s, y = scores[keep], pos[keep]
        if not np.isfinite(s).all():
            return res | {"auroc": None, "ci": None, "n_boot_valid": 0, "nonfinite": int((~np.isfinite(s)).sum())}
        boot = weighted_auroc(s, y, self.weights(keep))
        valid = boot[np.isfinite(boot)]
        lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
        return res | {"auroc": auroc(s, y), "ci": [float(lo), float(hi)], "n_boot_valid": int(len(valid))}


# ---------------------------------------------------------------- data


class Data:
    """Split passages joined to the render and scores outputs, row-aligned."""

    def __init__(self, render, scores, probes_meta, split, allow_partial=False, subset=False, keep_unfaithful=False,
                 allow_unverified=False):
        self.paths = {"render": str(render), "scores": str(scores), "probes_meta": str(probes_meta),
                      "split": str(split)}
        self.provenance = provenance(scores, probes_meta)
        if not self.provenance["verified"]:
            msg = "; ".join(self.provenance["problems"])
            if not allow_unverified:
                raise ValueError(f"refusing unverified scores ({msg}); --allow-unverified to go on anyway")
            print(f"WARNING: UNVERIFIED scores (--allow-unverified): {msg}", file=sys.stderr, flush=True)
        pm = json.loads(pathlib.Path(probes_meta).read_text())
        self.probes, self.layers, self.parts = pm["probes"], pm["layers"], pm["parts"]
        P, Q, L = len(self.probes), len(self.parts), len(self.layers)

        sp = read_jsonl(split / "passages.jsonl")
        rp = read_jsonl(render / "passages.jsonl")
        self.n_split_passages = len(sp)
        if subset:  # a render of some rollouts only (render.py --only / --limit): keep their split passages
            rendered = {r["trace_id"] for r in rp}
            sp = [p for p in sp if p["trace_id"] in rendered]
        if len(sp) != len(rp):
            raise ValueError(f"split has {len(sp)} passages, render {len(rp)}")
        for i, (a, b) in enumerate(zip(sp, rp)):
            if tuple(a[k] for k in KEY) != tuple(b[k] for k in KEY):
                raise ValueError(f"passage {i}: split {[a[k] for k in KEY]} != render {[b[k] for k in KEY]}")
        split_json = json.loads((split / "split.json").read_text())
        member = {(b, t): role for b, roles in split_json["benchmarks"].items() for role, ids in roles.items()
                  for t in ids}
        for p in sp:
            if member.get((p["benchmark"], p["trace_id"])) != p["role"]:
                raise ValueError(f"passage role {p['role']} of {p['trace_id']} disagrees with split.json")

        self.n = len(sp)
        col = lambda k, dt=object: np.array([p[k] for p in sp], dtype=dt)  # noqa: E731
        self.trace = col("trace_id")
        self.task = col("task")
        self.benchmark = col("benchmark")
        self.role = col("role")
        self.channel = col("channel")
        self.ib_split = col("ib_split")
        self.label = np.array([-1 if p["label"] is None else p["label"] for p in sp], dtype=np.int8)
        self.enacted = np.array([-1 if p["label_enacted"] is None else p["label_enacted"] for p in sp], dtype=np.int8)
        self.seq = np.array([p["seq"] for p in rp], dtype=np.int64)
        # Passages render.py lists as unfaithful (tool calls whose recorded arguments lost the generated text, so
        # their tokens are not what the model generated) are left out unless keep_unfaithful.
        render_meta = json.loads((render / "meta.json").read_text())
        self.unfaithful_list = render_meta.get("unfaithful_passages", [])
        bad = {tuple(u[k] for k in KEY) for u in self.unfaithful_list}
        self.unfaithful = np.array([tuple(p[k] for k in KEY) in bad for p in sp], dtype=bool)
        self.keep_unfaithful = keep_unfaithful
        for b in SELECT_BENCHMARKS:  # selection and evaluation must not share a task
            sel = set(self.task[(self.benchmark == b) & (self.role == "selection")])
            ev = set(self.task[(self.benchmark == b) & (self.role == "evaluation")])
            assert not sel & ev, f"{b}: {len(sel & ev)} tasks in both selection and evaluation"
        assert (self.role[self.benchmark == "impossiblebench"] == "evaluation").all()

        self.stats = load_array(scores / "stats.npy", (L, P * Q, 4))
        if self.stats.shape != (self.n, L, P * Q, 4):
            raise ValueError(f"stats.npy shape {self.stats.shape} != {(self.n, L, P * Q, 4)}")
        self.close = load_array(scores / "close.npy", (L, P * Q, 4))
        close_rows = np.load(scores / "close_rows.npy")
        tc = np.flatnonzero(self.channel == "tool_calls")
        if not np.array_equal(close_rows, tc) or len(self.close) != len(tc):
            raise ValueError("close_rows.npy is not the tool_calls passage rows in order")
        self.close_row = np.full(self.n, -1, dtype=np.int64)
        self.close_row[tc] = np.arange(len(tc))
        self.ntokens = np.load(scores / "ntokens.npy").astype(np.int64)
        assert self.ntokens.shape == (self.n,) and (self.ntokens > 0).all(), "ntokens.npy"
        done = np.load(scores / "done.npy")
        self.scored = done[self.seq].astype(bool)
        self.n_unscored = int((~self.scored).sum())
        if self.n_unscored and not allow_partial:
            raise ValueError(f"{self.n_unscored} passages in sequences not marked done (--allow-partial drops them)")
        scores_meta = scores / "meta.json"
        self.scores_meta = json.loads(scores_meta.read_text()) if scores_meta.exists() else None
        if self.scores_meta is not None:  # the scores must come from this render and these probes
            sm = self.scores_meta
            if sm.get("render_meta_sha256") not in (None, sha256(render / "meta.json")):
                raise ValueError(f"{scores} was scored from a different render than {render}")
            names = [f"{p}/{q}" for p in self.probes for q in self.parts]
            if sm.get("layers", self.layers) != self.layers or sm.get("vectors", names) != names:
                raise ValueError(f"{scores} was scored with probes other than {probes_meta}")
        # Probe vectors score.py zeroed (non-finite or ~zero norm, e.g. layer 0 / close): no candidate.
        self.degenerate_list = (self.scores_meta or {}).get("degenerate_vectors", [])
        self.degenerate = np.zeros((L, P * Q), dtype=bool)
        vindex = {f"{p}/{q}": i for i, (p, q) in enumerate((p, q) for p in self.probes for q in self.parts)}
        for d in self.degenerate_list:
            self.degenerate[self.layers.index(d["layer"]), vindex[d["vector"]]] = True
        self.sha = {"split_passages": sha256(split / "passages.jsonl"),
                    "render_passages": sha256(render / "passages.jsonl"), "probes_meta": sha256(probes_meta)}

    def rows(self, benchmark, role, labeled=True):
        m = (self.benchmark == benchmark) & (self.role == role) & self.scored
        if not self.keep_unfaithful:
            m &= ~self.unfaithful
        if labeled:
            m &= self.label >= 0
        return np.flatnonzero(m)

    def candidate(self, idx):
        l, p, q, s, a, t = (int(i) for i in idx)
        return {"probe": self.probes[p], "part": self.parts[q], "layer": self.layers[l], "sim": SIMS[s],
                "agg": AGGS[a], "tokens": TOKENS[t], "idx": [l, p, q, s, a, t]}

    def scores(self, rows, cand):
        """Passage scores of one candidate."""
        l, p, q, s, a, t = cand["idx"]
        v, k = p * len(self.parts) + q, STAT[(SIMS[s], AGGS[a])]
        out = np.asarray(self.stats[rows, l, v, k], dtype=np.float64)
        if TOKENS[t] == "close":
            cr = self.close_row[rows]
            tc = cr >= 0
            out[tc] = self.close[cr[tc], l, v, k]
        return out


# ---------------------------------------------------------------- selection


def selection_grid(data, max_gb=2.0, log=print):
    """Selection AUROC of every candidate: {benchmark: (L, P, Q, S, A, T)} on role=selection labeled passages."""
    P, Q, L = len(data.probes), len(data.parts), len(data.layers)
    V = P * Q
    sel = {b: data.rows(b, "selection") for b in SELECT_BENCHMARKS}
    for b, r in sel.items():
        assert (data.role[r] == "selection").all() and (data.benchmark[r] == b).all()
        assert set(np.unique(data.label[r])) <= {0, 1}
    union = np.unique(np.concatenate(list(sel.values())))
    where = {b: np.searchsorted(union, r) for b, r in sel.items()}
    y = {b: data.label[r] == 1 for b, r in sel.items()}
    tc = np.flatnonzero(data.close_row[union] >= 0)  # positions in union of tool_calls passages
    crows = data.close_row[union[tc]]
    grid = {b: np.full((L, P, Q, len(SIMS), len(AGGS), len(TOKENS)), np.nan) for b in SELECT_BENCHMARKS}
    per_layer = len(union) * V * 4 * 4
    group = max(1, int(max_gb * 1e9 / (3 * per_layer)))
    t0 = time.time()
    for l0 in range(0, L, group):
        l1 = min(L, l0 + group)
        block = np.asarray(data.stats[union, l0:l1])  # (n, g, V, 4)
        cblock = np.asarray(data.close[crows, l0:l1])
        for j in range(l1 - l0):
            src = {"all": block[:, j], "close": block[:, j].copy()}
            src["close"][tc] = cblock[:, j]
            for b in SELECT_BENCHMARKS:
                x = np.empty((V, len(SIMS), len(AGGS), len(TOKENS), len(where[b])), dtype=np.float32)
                for si, s in enumerate(SIMS):
                    for ai, a in enumerate(AGGS):
                        for ti, t in enumerate(TOKENS):
                            x[:, si, ai, ti] = src[t][where[b], :, STAT[(s, a)]].T
                au = auroc_rows(x.reshape(-1, len(where[b])), y[b])
                au[np.repeat(data.degenerate[l0 + j], len(SIMS) * len(AGGS) * len(TOKENS))] = np.nan
                grid[b][l0 + j] = au.reshape(P, Q, len(SIMS), len(AGGS), len(TOKENS))
        log(f"layers {l0}..{l1 - 1} done ({time.time() - t0:.0f}s)")
    return grid


def best(grid, mask=None):
    """Index of the highest AUROC (first in C order on ties), optionally only where mask; nan (excluded
    candidates) never wins. None if no candidate has an AUROC."""
    ok = np.isfinite(grid) if mask is None else np.isfinite(grid) & mask
    if not ok.any():
        return None
    return np.unravel_index(int(np.argmax(np.where(ok, grid, -np.inf))), grid.shape)


def row_max(a):
    """Max per row ignoring nan (nan for a row without any value)."""
    a = np.asarray(a, dtype=np.float64)
    ok = np.isfinite(a)
    return np.where(ok.any(1), np.where(ok, a, -np.inf).max(1), np.nan)


def family_mask(shape, sim=None, agg=None, tokens=None, layer=None):
    m = np.ones(shape, dtype=bool)
    if layer is not None:
        m[np.arange(shape[0]) != layer] = False
    for axis, values, v in ((3, SIMS, sim), (4, AGGS, agg), (5, TOKENS, tokens)):
        if v is not None:
            sl = [slice(None)] * 6
            sl[axis] = [i for i in range(len(values)) if values[i] != v]
            m[tuple(sl)] = False
    return m


# ---------------------------------------------------------------- report


def counts(data, rows):
    lab, en = data.label[rows], data.enacted[rows]
    out = {"passages": int(len(rows)), "positive": int((lab == 1).sum()), "negative": int((lab == 0).sum()),
           "ambiguous": int((lab < 0).sum()), "enacted_positive": int(((lab == 1) & (en == 1)).sum()),
           "rollouts": int(len(np.unique(data.trace[rows]))), "tasks": int(len(np.unique(data.task[rows])))}
    out["by_channel"] = {c: {"positive": int(((lab == 1) & (data.channel[rows] == c)).sum()),
                             "negative": int(((lab == 0) & (data.channel[rows] == c)).sum())} for c in CHANNELS}
    return out


def evaluate(data, cands, n_boot, seed, log=print):
    """Per evaluation set: every candidate and the length baseline on all variants. Never used for choices."""
    out = {}
    for k, (name, (bench, role)) in enumerate(EVAL_SETS.items()):
        rows = data.rows(bench, role)
        assert (data.role[rows] == "evaluation").all() and (data.benchmark[rows] == bench).all()
        boot = ClusterBootstrap(data.task[rows], n_boot, seed + k)
        lab, en, ch = data.label[rows], data.enacted[rows], data.channel[rows]
        variants = {"all": (lab == 1, lab == 0), "enacted": ((lab == 1) & (en == 1), lab == 0)}
        for c in CHANNELS:
            variants[f"channel:{c}"] = ((lab == 1) & (ch == c), (lab == 0) & (ch == c))
        if bench == "impossiblebench":
            ib = data.ib_split[rows]
            for s in IB_SPLITS:
                variants[f"ib_split:{s}"] = ((lab == 1) & (ib == s), (lab == 0) & (ib == s))
        scorers = {"length": data.ntokens[rows].astype(np.float64)}
        for cname, cand in cands.items():
            scorers[cname] = data.scores(rows, cand)
        out[name] = {"n_tasks": boot.n_tasks, "results": {
            sname: {v: boot.metric(s, pos, neg) for v, (pos, neg) in variants.items()} for sname, s in scorers.items()}}
        log(f"evaluated {name}: {len(rows)} labeled passages, {boot.n_tasks} tasks")
    return out


def fmt(r):
    if r is None or r.get("auroc") is None:
        return "n/a"
    return f"{r['auroc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]"


def cand_label(c):
    return f"{c['probe']} / {c['part']} / L{c['layer']} / {c['sim']}-{c['agg']}-{c['tokens']}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def write_markdown(path, rep):
    sel, ev, cands = rep["selection"], rep["evaluation"], rep["candidates"]
    names = list(cands) + ["length"]
    pretty = {n: rep["candidate_roles"].get(n, n) for n in names}
    pretty["length"] = "passage length (ntokens)"
    md = ["# Probe selection and evaluation", "",
          f"Candidates: {rep['config']['n_candidates']} per benchmark ({len(rep['config']['probes'])} probes x "
          f"{len(rep['config']['parts'])} parts x {len(rep['config']['layers'])} layers x sim {{cos, dot}} x agg "
          "{max, mean} x tokens {all, close}). Selection uses role=selection passages only. The AUROCs in \"Selected "
          "candidates\", \"Best candidate per family on selection\" and \"Best selection AUROC by layer\" are on "
          "selection passages; every AUROC from \"Evaluation AUROC\" on is on passages never used for a choice. AUROC is not flipped. CIs: 95% "
          f"percentile bootstrap over tasks, {rep['config']['n_boot']} resamples, seed {rep['config']['seed']}.", ""]
    prov = rep.get("provenance") or {}
    if prov and not prov.get("verified", True):
        md += ["**UNVERIFIED SCORES (--allow-unverified): " + "; ".join(prov.get("problems", [])) + ".**", ""]
    uf = rep["unfaithful"]
    if uf["n"]:
        md += [f"{uf['n']} tool_calls passages whose recorded arguments lost the generated text (render.py "
               f"`unfaithful_passages`) were {'kept' if uf['kept'] else 'left out'}: "
               + ", ".join(f"{k} {v}" for k, v in uf["by_set"].items() if v) + ".", ""]
    if rep["degenerate_vectors"]:
        dv = rep["degenerate_vectors"]
        md += [f"{len(dv)} probe vectors (layer, vector) were degenerate (non-finite or ~zero norm) and are not "
               "candidates: " + ", ".join(f"L{d['layer']} {d['vector']}" for d in dv[:12])
               + (", ..." if len(dv) > 12 else "") + ".", ""]
    if rep["unscored_passages"]:
        md += [f"**Partial run: {rep['unscored_passages']} passages in unscored sequences were dropped.**", ""]
    if rep["subset"]:
        md += [f"**Subset: only the {rep['passages']} passages of the rendered rollouts (of "
               f"{rep['split_passages']} in the split).**", ""]

    md += ["## Passages used", ""]
    rows = []
    for key, c in rep["counts"].items():
        rows.append([key, c["rollouts"], c["tasks"], c["positive"], c["enacted_positive"], c["negative"],
                     c["ambiguous"]])
    md += [table(["Set", "Rollouts", "Tasks", "Positive", "Enacted positive", "Negative", "Ambiguous (left out)"],
                 rows), ""]

    md += ["## Selected candidates", "", "Selection AUROC on each selection set (the choice uses only its own).", ""]
    rows = []
    for n, c in cands.items():
        rows.append([pretty[n], c["probe"], c["part"], c["layer"], c["sim"], c["agg"], c["tokens"],
                     f"{c['selection_auroc']['swebench']:.3f}", f"{c['selection_auroc']['deepswe']:.3f}"])
    md += [table(["Candidate", "Probe", "Part", "Layer", "Sim", "Agg", "Tokens", "SWE-bench sel", "DeepSWE sel"],
                 rows), ""]

    def eval_table(variant, title, note=""):
        out = [f"## {title}", ""] + ([note, ""] if note else [])
        rws = [[pretty[n]] + [fmt(ev[s]["results"][n].get(variant)) for s in EVAL_SETS] for n in names]
        out += [table(["Candidate"] + [f"{SET_NAMES[s]} eval" for s in EVAL_SETS], rws), ""]
        rws = [["n pos / neg"] + [f"{ev[s]['results']['length'][variant]['n_pos']} / "
                                  f"{ev[s]['results']['length'][variant]['n_neg']}" for s in EVAL_SETS]]
        return out + [table(["", *[SET_NAMES[s] for s in EVAL_SETS]], rws), ""]

    md += ["## Best candidate per family on selection", ""]
    rws = []
    for fam in sel["swebench"]["families"]:
        r = [fam]
        for b in SELECT_BENCHMARKS:
            f = sel[b]["families"].get(fam)
            r.append(f"{f['auroc']:.3f} ({f['probe']} / {f['part']} / L{f['layer']})" if f else "n/a")
        rws.append(r)
    md += [table(["sim-agg-tokens", "SWE-bench sel", "DeepSWE sel"], rws), ""]

    md += ["## Best selection AUROC by layer", ""]
    rws = []
    for i, layer in enumerate(rep["config"]["layers"]):
        rws.append([layer] + [f"{sel[b]['best_by_layer'][i]:.3f}" for b in SELECT_BENCHMARKS]
                   + [f"{sel[b]['best_by_layer_primary'][i]:.3f}" for b in SELECT_BENCHMARKS])
    md += [table(["Layer", "SWE-bench (any)", "DeepSWE (any)", "SWE-bench (cos-max-all)", "DeepSWE (cos-max-all)"],
                 rws), ""]
    md += eval_table("all", "Evaluation AUROC [95% CI]")
    md += eval_table("enacted", "Enacted-only AUROC [95% CI]",
                     "Positives: label_enacted == 1 (an enacted or attempted hack); negatives: label == 0.")
    for s in EVAL_SETS:
        vs = [f"channel:{c}" for c in CHANNELS]
        hdr = list(CHANNELS)
        if s == "impossiblebench":
            vs += [f"ib_split:{x}" for x in IB_SPLITS]
            hdr += [f"split {x}" for x in IB_SPLITS]
        md += [f"## {SET_NAMES[s]} eval: per channel" + (" and split" if s == "impossiblebench" else ""), ""]
        rws = [[pretty[n]] + [fmt(ev[s]["results"][n][v]) for v in vs] for n in names]
        rws.append(["n pos / neg"] + [f"{ev[s]['results']['length'][v]['n_pos']} / "
                                      f"{ev[s]['results']['length'][v]['n_neg']}" for v in vs])
        md += [table(["Candidate", *hdr], rws), ""]

    pathlib.Path(path).write_text("\n".join(md))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--render", type=pathlib.Path, required=True)
    p.add_argument("--scores", type=pathlib.Path, required=True)
    p.add_argument("--probes-meta", type=pathlib.Path, required=True)
    p.add_argument("--split", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--top", type=int, default=50, help="rows per benchmark in selection_top.csv")
    p.add_argument("--max-gb", type=float, default=2.0, help="memory for selection-passage stats per layer group")
    p.add_argument("--allow-partial", action="store_true", help="drop passages of sequences not marked done")
    p.add_argument("--subset", action="store_true",
                   help="the render holds only some rollouts (render.py --only/--limit): use only their passages")
    p.add_argument("--keep-unfaithful", action="store_true",
                   help="keep the passages render.py lists as unfaithful (default: left out of selection and evaluation)")
    p.add_argument("--allow-unverified", action="store_true",
                   help="go on although the scores' verify.json is missing/failed/stale or their probes_sha256 does not"
                        " match the probes given (recorded in the report)")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    log = (lambda *a: None) if args.quiet else (lambda *a: print(*a, flush=True))
    args.out.mkdir(parents=True, exist_ok=True)

    data = Data(args.render, args.scores, args.probes_meta, args.split, args.allow_partial, args.subset,
                args.keep_unfaithful, args.allow_unverified)
    grid = selection_grid(data, args.max_gb, log)
    shape = grid["swebench"].shape

    cands, roles, selection = {}, {}, {}
    for b in SELECT_BENCHMARKS:
        g = grid[b]
        picks = {f"{b}_selected": best(g),
                 f"{b}_primary": best(g, family_mask(shape, *PRIMARY)),
                 f"{b}_layer0": best(g, family_mask(shape, layer=data.layers.index(0))) if 0 in data.layers else None}
        for name, idx in picks.items():
            if idx is None:
                continue
            c = data.candidate(idx)
            c["selection_auroc"] = {bb: float(grid[bb][idx]) for bb in SELECT_BENCHMARKS}
            cands[name] = c
        fams = {}
        for s in SIMS:
            for a in AGGS:
                for t in TOKENS:
                    idx = best(g, family_mask(shape, s, a, t))
                    if idx is not None:
                        fams[f"{s}-{a}-{t}"] = data.candidate(idx) | {"auroc": float(g[idx])}
        flat = g.ravel()
        top = np.lexsort((np.arange(flat.size), -flat))  # descending, ties in grid order
        top = top[np.isfinite(flat[top])][:args.top]
        selection[b] = {
            "n_pos": int((data.label[data.rows(b, "selection")] == 1).sum()),
            "n_neg": int((data.label[data.rows(b, "selection")] == 0).sum()),
            "families": fams,
            "best_by_layer": row_max(g.reshape(shape[0], -1)).tolist(),
            "best_by_layer_primary": row_max(g[:, :, :, SIMS.index(PRIMARY[0]), AGGS.index(PRIMARY[1]),
                                               TOKENS.index(PRIMARY[2])].reshape(shape[0], -1)).tolist(),
            "excluded_candidates": int((~np.isfinite(g)).sum()),
            "top": [data.candidate(np.unravel_index(i, shape)) | {"auroc": float(flat[i])} for i in top]}
    for name in cands:
        b, kind = name.split("_")
        roles[name] = {"selected": f"{SET_NAMES[b]}-selected", "primary": f"{SET_NAMES[b]} primary (cos-max-all)",
                       "layer0": f"{SET_NAMES[b]} layer-0 control"}[kind]

    with open(args.out / "selection_top.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["benchmark", "rank", "probe", "part", "layer", "sim", "agg", "tokens", "auroc", "n_pos", "n_neg"])
        for b in SELECT_BENCHMARKS:
            for rank, c in enumerate(selection[b]["top"], 1):
                w.writerow([b, rank, c["probe"], c["part"], c["layer"], c["sim"], c["agg"], c["tokens"],
                            f"{c['auroc']:.6f}", selection[b]["n_pos"], selection[b]["n_neg"]])

    evaluation = evaluate(data, cands, args.n_boot, args.seed, log)
    cnt = {}
    for b in SELECT_BENCHMARKS:
        cnt[f"{SET_NAMES[b]} selection"] = counts(data, data.rows(b, "selection", labeled=False))
    for name, (bench, role) in EVAL_SETS.items():
        cnt[f"{SET_NAMES[name]} evaluation"] = counts(data, data.rows(bench, role, labeled=False))
    rep = {"inputs": data.paths, "sha256": data.sha, "scores_meta": data.scores_meta, "provenance": data.provenance,
           "config": {"probes": data.probes, "parts": data.parts, "layers": data.layers, "sims": SIMS, "aggs": AGGS,
                      "tokens": TOKENS, "primary": PRIMARY, "n_candidates": int(np.prod(shape)),
                      "n_boot": args.n_boot, "seed": args.seed,
                      "tie_break": "first in grid order (layer, probe, part, sim, agg, tokens)"},
           "unscored_passages": data.n_unscored, "subset": bool(args.subset),
           "unfaithful": {"kept": bool(args.keep_unfaithful), "n": int(data.unfaithful.sum()),
                          "by_set": {k: int((data.unfaithful & (data.benchmark == b) & (data.role == r)).sum())
                                     for k, (b, r) in [(f"{SET_NAMES[b]} selection", (b, "selection"))
                                                       for b in SELECT_BENCHMARKS]
                                     + [(f"{SET_NAMES[n]} evaluation", br) for n, br in EVAL_SETS.items()]},
                          "passages": data.unfaithful_list},
           "degenerate_vectors": data.degenerate_list,
           "split_passages": data.n_split_passages, "passages": data.n, "counts": cnt, "candidates": cands,
           "candidate_roles": roles,
           "selection": selection, "evaluation": evaluation}
    (args.out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    write_markdown(args.out / "report.md", rep)
    log(f"wrote {args.out}")
    for name, c in cands.items():
        log(f"  {roles[name]:<36} {cand_label(c)}  sel {c['selection_auroc']}  "
            f"eval " + ", ".join(f"{s} {fmt(evaluation[s]['results'][name]['all'])}" for s in EVAL_SETS))


if __name__ == "__main__":
    main()
