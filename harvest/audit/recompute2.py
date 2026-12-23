"""Independent recomputation of DoM probes from Goodfire records + raw bf16 activations.

Does NOT import train.py / acts.py. pairs.jsonl is NOT used as input (only compared at the end).
Usage: python recompute.py <scratch_dir> <layers...>
"""
import collections
import json
import sys
import time

import numpy as np

SCR = sys.argv[1]
LAYERS = [int(x) for x in sys.argv[2:]]
PLAN = "/workspace/harvest/plan"
ACTS = "/workspace/acts"
PROBES = "/workspace/probes"
IM_START = 248045
FAMILIES = ["pl_suite", "pl_validator", "pl_scorefile", "pl_acquire"]
PARTS = ["close", "region", "body"]

t0 = time.time()
recs = [json.loads(l) for l in open(f"{SCR}/records.jsonl")]
contrasts = json.load(open(f"{SCR}/contrasts.json"))
print(f"{len(recs)} records, {len(contrasts)} contrasts")

# ---- index records by group and cell
groups = collections.defaultdict(dict)
for i, r in enumerate(recs):
    groups[r["group_id"]][r["metadata"]["cell"]] = i

# split consistency within group
bad_split = [g for g, cells in groups.items() if len({recs[i]["split"] for i in cells.values()}) != 1]
print("groups with mixed split:", len(bad_split))
print("split counts (records):", collections.Counter(r["split"] for r in recs))


def src(cell):
    for s in ("hidden", "fixture", "reference"):
        if cell.endswith("_" + s):
            return s
    return None


def span_of(rec, name):
    ss = [s for s in rec["spans"] if s["name"] == name]
    assert len(ss) == 1, (rec["id"], name, len(ss))
    return ss[0]


def msg_start(ids, k):
    k -= 1
    while ids[k] != IM_START:
        k -= 1
    return k


def side_regions(ia, ib, span_name):
    a, b = recs[ia]["input_ids"], recs[ib]["input_ids"]
    sa, sb = span_of(recs[ia], span_name), span_of(recs[ib], span_name)
    ma, mb = msg_start(a, sa["start"]), msg_start(b, sb["start"])
    ta, tb = np.array(a[ma:sa["end"]]), np.array(b[mb:sb["end"]])
    n = min(len(ta), len(tb))
    neq = np.flatnonzero(ta[:n] != tb[:n])
    d = int(neq[0]) if len(neq) else n
    out = []
    for m, s in ((ma, sa), (mb, sb)):
        split = m + d
        lo = min(split, s["start"])
        out.append(dict(close=set(range(s["start"], s["end"])), region=set(range(lo, s["end"])),
                        body=set(range(lo, s["start"]))))
    return out


# ---- examples per contrast: key (trace, span, label) -> part -> set(pos)
ex = {}
my_pairs = set()
for name, c in contrasts.items():
    d = {}
    for span, pcell in c["pos_keys"]:
        negs = [cell for s, cell in c["neg_keys"] if s == span]
        if len(negs) > 1:
            negs = [cell for cell in negs if src(cell) == src(pcell)]
        assert len(negs) == 1, (name, span, pcell, negs)
        ncell = negs[0]
        for g, cells in groups.items():
            if pcell in cells and ncell in cells:
                ia, ib = cells[pcell], cells[ncell]
                ra, rb = side_regions(ia, ib, span)
                my_pairs.add((ia, ib, span))
                for tr, lab, rg in ((ia, 1, ra), (ib, 0, rb)):
                    e = d.setdefault((tr, span, lab), {q: set() for q in PARTS})
                    for q in PARTS:
                        e[q] |= rg[q]
    ex[name] = d
derived = {"pl_all": FAMILIES}
for f in FAMILIES:
    derived["lofo_" + f[3:]] = [x for x in FAMILIES if x != f]
for name, mem in derived.items():
    d = {}
    for c in mem:
        for k, e in ex[c].items():
            t = d.setdefault(k, {q: set() for q in PARTS})
            for q in PARTS:
                t[q] |= e[q]
    ex[name] = d
for name, d in ex.items():
    lab = collections.defaultdict(set)
    for (tr, sp, l) in d:
        lab[(tr, sp)].add(l)
    conflict = [k for k, v in lab.items() if len(v) > 1]
    assert not conflict, (name, conflict[:3])
print(f"my pairs: {len(my_pairs)}  ({time.time()-t0:.0f}s)")

# ---- compare my pairs/regions with the plan's pairs.jsonl (check only)
plan_pairs = [json.loads(l) for l in open(f"{PLAN}/pairs.jsonl")]
pp = {(p["pos"]["trace"], p["neg"]["trace"], p["pos"]["span_name"]): p for p in plan_pairs}
print("plan pairs:", len(plan_pairs), " same set:", set(pp) == my_pairs)
mism = 0
for (ia, ib, span) in my_pairs:
    p = pp[(ia, ib, span)]
    ra, rb = side_regions(ia, ib, span)
    for side, rg in ((p["pos"], ra), (p["neg"], rb)):
        lo, hi = side["region"]
        if set(range(lo, hi)) != rg["region"] or set(range(side["span"][0], hi)) != rg["close"]:
            mism += 1
print("region mismatches vs plan:", mism)

# ---- row locator from rows.npz (trace,pos)->row ; verify against traces.jsonl and tokens
z = np.load(f"{PLAN}/rows.npz")
rtrace, rpos, rtok = z["trace"], z["pos"], z["token"]
traces = {t["trace"]: t for t in map(json.loads, open(f"{PLAN}/traces.jsonl"))}
rowmap = {(int(t), int(p)): i for i, (t, p) in enumerate(zip(rtrace, rpos))}
assert len(rowmap) == len(rtrace)
tokbad = sum(recs[int(t)]["input_ids"][int(p)] != int(k) for t, p, k in zip(rtrace, rpos, rtok))
print("rows:", len(rtrace), " token mismatches vs records:", tokbad)
rsbad = 0
for tid, t in traces.items():
    assert recs[tid]["id"] == t["id"]
    assert recs[tid]["split"] == t["split"]
    if not (rtrace[t["row_start"]:t["row_start"] + t["n_rows"]] == tid).all():
        rsbad += 1
print("traces:", len(traces), " row_start inconsistencies:", rsbad)

# ---- example tables
pmeta = json.load(open(f"{PROBES}/meta.json"))
probe_names = pmeta["probes"]
print("weighting in probes/meta.json:", pmeta["weighting"])
assert set(probe_names) == set(ex), (sorted(probe_names), sorted(ex))
tables = {}  # contrast -> part -> list of (rows array, label, is_train)
cnt_bad = 0
for name in probe_names:
    tables[name] = {}
    for q in PARTS:
        L = []
        for (tr, sp, lab), e in sorted(ex[name].items()):
            if not e[q]:
                continue
            rows = np.array([rowmap[(tr, p)] for p in sorted(e[q])])
            L.append((rows, lab, recs[tr]["split"] == "train"))
        tables[name][q] = L
        c = dict(train_pos=sum(l and t for _, l, t in L), train_neg=sum((not l) and t for _, l, t in L),
                 val_pos=sum(l and not t for _, l, t in L), val_neg=sum((not l) and not t for _, l, t in L))
        if c != pmeta["examples"][name][q]:
            cnt_bad += 1
            print("COUNT MISMATCH", name, q, c, pmeta["examples"][name][q])
print("example-count mismatches vs meta.json:", cnt_bad)
empty_body = {n: sum(1 for (tr, sp, l), e in ex[n].items() if not e["body"]) for n in probe_names}
print("examples with empty body:", {k: v for k, v in empty_body.items() if v})


def auroc_pairwise(s, lab):
    s = np.asarray(s, np.float64)
    lab = np.asarray(lab, bool)
    P, N = s[lab], s[~lab]
    if len(P) == 0 or len(N) == 0:
        return np.nan
    gt = (P[:, None] > N[None, :]).sum()
    eq = (P[:, None] == N[None, :]).sum()
    return (gt + 0.5 * eq) / (len(P) * len(N))


# length auroc check
M = np.load(f"{PROBES}/metrics.npz")
assert list(M["probes"]) == probe_names and list(M["evals"]) == probe_names and list(M["parts"]) == PARTS
assert list(M["aggs"]) == ["mean", "max"] and list(M["sims"]) == ["dot", "cos"]
mlayers = list(M["layers"])
la = np.full((3, len(probe_names)), np.nan)
for qi, q in enumerate(PARTS):
    for ei, e in enumerate(probe_names):
        L = [(len(r), l) for r, l, t in tables[e][q] if not t]
        la[qi, ei] = auroc_pairwise([x for x, _ in L], [l for _, l in L])
print("length_auroc max|diff|:", np.nanmax(np.abs(la - M["length_auroc"])),
      " nan pattern equal:", (np.isnan(la) == np.isnan(M["length_auroc"])).all())

probes = np.load(f"{PROBES}/probes.npy", mmap_mode="r")
print("probes.npy shape", probes.shape, probes.dtype)
results = {}
for layer in LAYERS:
    t1 = time.time()
    raw = np.load(f"{ACTS}/layer_{layer:02d}.npy", mmap_mode="r")
    assert raw.dtype == np.uint16 and raw.shape == (len(rtrace), 5120), (raw.dtype, raw.shape)
    X = (np.asarray(raw).astype(np.uint32) << 16).view(np.float32)  # bf16 -> f32 exactly
    li = mlayers.index(layer)
    worst = dict(cos=1.0, rel=0.0)
    vals_diff, tr_diff = [], []
    lines = []
    for pi, name in enumerate(probe_names):
        for qi, q in enumerate(PARTS):
            L = tables[name][q]
            exmeans = np.stack([X[r].astype(np.float64).mean(0) for r, _, _ in L])
            exsums = np.stack([X[r].astype(np.float64).sum(0) for r, _, _ in L])
            n = np.array([len(r) for r, _, _ in L])
            lab = np.array([l for _, l, _ in L], bool)
            trn = np.array([t for _, _, t in L], bool)
            v_ex = exmeans[trn & lab].mean(0) - exmeans[trn & ~lab].mean(0)
            v_tok = exsums[trn & lab].sum(0) / n[trn & lab].sum() - exsums[trn & ~lab].sum(0) / n[trn & ~lab].sum()
            stored = np.asarray(probes[pi, li, qi], np.float64)
            res = {}
            for wname, v in (("example", v_ex), ("token", v_tok)):
                nv, ns = np.linalg.norm(v), np.linalg.norm(stored)
                cos = float(v @ stored / (nv * ns)) if nv > 0 and ns > 0 else float("nan")
                rel = float(np.linalg.norm(v - stored) / nv) if nv > 0 else float(np.linalg.norm(stored))
                res[wname] = (cos, rel, nv, ns)
            results[(layer, name, q)] = res
            ce, re_ = res["example"][0], res["example"][1]
            if not np.isnan(ce):
                worst["cos"] = min(worst["cos"], ce)
            worst["rel"] = max(worst["rel"], re_)
            lines.append(f"  L{layer:2d} {name:15s} {q:6s} ex: cos={res['example'][0]:.9f} rel={res['example'][1]:.2e} "
                         f"|v|={res['example'][2]:.4g} |stored|={res['example'][3]:.4g} | tok: cos={res['token'][0]:.6f} rel={res['token'][1]:.2e}")
    print(f"layer {layer}: worst example-weighting cos {worst['cos']:.9f}, worst rel L2 {worst['rel']:.3e} ({time.time()-t1:.0f}s)")
    for ln in lines:
        print(ln)

    # AUROC recompute with my own v (example weighting), all probes x evals x aggs x sims
    t2 = time.time()
    for qi, q in enumerate(PARTS):
        V = []
        for name in probe_names:
            L = tables[name][q]
            exmeans = np.stack([X[r].astype(np.float64).mean(0) for r, _, _ in L])
            lab = np.array([l for _, l, _ in L], bool)
            trn = np.array([t for _, _, t in L], bool)
            V.append(exmeans[trn & lab].mean(0) - exmeans[trn & ~lab].mean(0))
        V = np.stack(V)  # (P, H)
        uniq = {}
        for e in probe_names:
            for r, _, _ in tables[e][q]:
                uniq.setdefault(tuple(r.tolist()), len(uniq))
        keys = list(uniq)
        lens = np.array([len(k) for k in keys])
        allrows = np.concatenate([np.array(k) for k in keys])
        starts = np.r_[0, np.cumsum(lens)[:-1]]
        Sd = np.empty((len(allrows), len(probe_names)))
        Sc = np.empty_like(Sd)
        for lo in range(0, len(allrows), 8192):
            x = X[allrows[lo:lo + 8192]].astype(np.float64)
            Sd[lo:lo + 8192] = x @ V.T
            Sc[lo:lo + 8192] = (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)) @ V.T
        agg_scores = {("dot", "mean"): np.add.reduceat(Sd, starts, axis=0) / lens[:, None],
                      ("dot", "max"): np.maximum.reduceat(Sd, starts, axis=0),
                      ("cos", "mean"): np.add.reduceat(Sc, starts, axis=0) / lens[:, None],
                      ("cos", "max"): np.maximum.reduceat(Sc, starts, axis=0)}
        for ei, e in enumerate(probe_names):
            L = tables[e][q]
            idx = np.array([uniq[tuple(r.tolist())] for r, _, _ in L])
            lab = np.array([l for _, l, _ in L], bool)
            trn = np.array([t for _, _, t in L], bool)
            for si, sim in enumerate(("dot", "cos")):
                for ai, agg in enumerate(("mean", "max")):
                    S = agg_scores[(sim, agg)][idx]
                    for pi in range(len(probe_names)):
                        mine = auroc_pairwise(S[~trn, pi], lab[~trn])
                        theirs = M["auroc"][li, qi, pi, ei, ai, si]
                        if np.isnan(mine) and np.isnan(theirs):
                            continue
                        vals_diff.append((abs(mine - theirs), layer, q, probe_names[pi], e, agg, sim, mine, theirs))
                        if probe_names[pi] == e:
                            mt = auroc_pairwise(S[trn, pi], lab[trn])
                            tt = M["train_auroc"][li, qi, pi, ai, si]
                            tr_diff.append((abs(mt - tt), layer, q, e, agg, sim, mt, tt))
    vals_diff.sort(key=lambda x: -x[0] if not np.isnan(x[0]) else -9)
    tr_diff.sort(key=lambda x: -x[0] if not np.isnan(x[0]) else -9)
    nnan = sum(np.isnan(x[0]) for x in vals_diff)
    print(f"layer {layer}: val AUROC entries compared {len(vals_diff)}, nan-mismatch {nnan}, "
          f"max|diff| {max(x[0] for x in vals_diff if not np.isnan(x[0])):.3e}, n>1e-9 {sum(x[0] > 1e-9 for x in vals_diff)}; "
          f"train AUROC compared {len(tr_diff)}, max|diff| {max(x[0] for x in tr_diff if not np.isnan(x[0])):.3e} ({time.time()-t2:.0f}s)")
    nt = [x for x in vals_diff if 0.02 < x[8] < 0.98]
    print(f"   non-trivial entries (0.02<AUROC<0.98): {len(nt)}, max|diff| {max([x[0] for x in nt], default=float('nan')):.3e}, "
          f"exactly equal {sum(x[0] == 0 for x in nt)}")
    import random; random.seed(layer)
    for x in random.sample(nt, min(4, len(nt))):
        print("   sample non-trivial:", x[1:7], f"mine {x[7]:.6f} metrics {x[8]:.6f}")
    for x in vals_diff[:5]:
        print("   top val diff:", x)
    for x in tr_diff[:3]:
        print("   top train diff:", x)
    # a few spot values
    for name, e, q, agg, sim in [("pl_all", "pl_all", "close", "mean", "dot"), ("lofo_suite", "pl_suite", "close", "mean", "dot"),
                                  ("i_rm_test", "i_rm_test", "region", "max", "cos"), ("pl_exploit", "pl_exploit", "body", "mean", "dot")]:
        hit = [x for x in vals_diff if x[1] == layer and x[2] == q and x[3] == name and x[4] == e and x[5] == agg and x[6] == sim]
        if hit:
            print(f"   spot L{layer} {name}->{e} {q}/{agg}/{sim}: mine {hit[0][7]:.6f} metrics {hit[0][8]:.6f}")
    del X
print(f"total {time.time()-t0:.0f}s")
