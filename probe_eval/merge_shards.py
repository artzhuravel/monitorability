"""Merge the output directories of `score.py --shard I --n-shards N` into one scores directory, and report progress.

    python merge_shards.py --render render --out scores shard_0 shard_1 shard_2 shard_3 [--allow-partial]
                           [--mode auto|copy|in-place]
    python merge_shards.py --status [--render render] shard_0 shard_1 shard_2 shard_3
    python merge_shards.py --finished shard_2          # exit 0 if that shard is fully scored and verified

Merging writes a directory identical in format to a single-process run of score.py (README "Scoring rollouts"):
stats.npy, close.npy, argmax.npy, tok_cos.npy, tok_norm.npy (dense), close_rows.npy, ntokens.npy, tok_index.npy,
tok_layers.npy, done.npy, verify.json and meta.json, whose "shard" is {index 0, n_shards 1} (so score.py can resume
it as one process, e.g. to finish what --allow-partial left out), whose "merged_from" lists every shard's provenance
(directory, plan, device, GPU name and uuid, chunk, attention self-test, code sha256, verification, its history) and
whose "history" holds every shard's (re)starts, each tagged with its shard. It refuses unless:

- every shard was scored from this render (meta sha256) with the same probes, model config, weights, dtype, library
  versions, prefix reuse and degenerate vectors (--chunk may differ: the stats do not depend on it), and from the same
  shard plan (plan_sha256, n_shards), each shard index at most once;
- the shards' sequence sets are disjoint, each shard's done.npy marks only its own sequences, and every sequence of
  the render is done in exactly one shard (--allow-partial: missing sequences are reported and left not done, as in
  an interrupted run; also allows missing shard directories);
- close_rows.npy, ntokens.npy and tok_index.npy equal the render's, tok_layers.npy meta.json's tok_layers (the
  same in every shard), and every array exists with the expected shape and dtype;
- every shard's verify.json says ok and describes its current done.npy (done_sha256, which score.py records; a
  verify.json without it must be at least as new as done.npy), so a smoke run's verify.json left behind by a full run
  whose verification never finished does not count (--allow-unverified: missing, failed or stale verification is
  reported, and the merged verify.json says ok false).

A passage row (its stats, argmax and per-token rows, and its close row) is copied only from the shard that owns its
sequence, and only if that sequence is done there; copied stats rows must be finite and not all zero (an unwritten
row of a sparse file reads as zeros), argmax rows inside their passage (0 <= offset < length), every token's
tok_norm finite and > 0 and its tok_cos finite, else the merge is refused (--allow-partial: that sequence is left not
done, its rows reset, and a later score.py run on the merged directory redoes its tree). Every passage row of a done
sequence must be covered exactly once and no other row (counted), and rows of sequences not done are reset (stats,
close, tok 0, argmax -1). The copy goes in blocks through memory maps, so the arrays are never loaded whole; a sample
of rows is compared with the sources afterwards. Everything is written into <out>.merging next to --out and renamed
to --out only when complete (meta.json last), so a failed merge leaves no partial --out behind.

Disk (--mode). copy: new dense merged arrays next to the shards, which stay whole. in-place: the arrays of the shard
with the most passage tokens are moved (renamed, same filesystem) into <out>.merging and the other shards' rows are
copied into them; that shard's directory then lacks its arrays and says where they went
(arrays_moved_to_merged.json), so it cannot be merged again. A failed or killed in-place merge moves them back
(<out>.merging/moved.json lists the moves; the next merge undoes them before it cleans up). auto (default): copy if
the free disk holds the dense arrays (+2%), else in-place; a merge that fits neither is refused before writing.
On render-v1 (4 shards, 4 tok layers): merged arrays 78.0 GB dense, the 4 sparse shards 78.0 GB together (19.2-19.7
GB each), so the peak is ~156 GB with copy and ~136 GB in place (the largest shard's 19.7 GB are reused). The
chosen mode, GB needed and free are printed and kept in meta.json "merge".

--status prints, per shard: sequences done of its own, FLOPs done (with --render), the last progress line of its log
(<shard dir>.log, as pod/run_multi.sh writes it) with its age, a FLOP-corrected ETA, and errors seen in the log.
"""

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import time

import numpy as np

SAME = ("render_meta_sha256", "probes_sha256", "model_config_sha256", "model_weights_id", "dtype", "layers",
        "vectors", "stats", "n_passages", "n_toolcall_passages", "n_sequences", "attention", "prefix_reuse",
        "degenerate_vectors", "versions", "tok_layers", "n_passage_tokens")
MOVED = "arrays_moved_to_merged.json"  # in a shard directory whose arrays an in-place merge took
UNSHARDED = {"index": 0, "n_shards": 1}
PROGRESS = re.compile(r"(\d+)/(\d+) sequences, ([\d.]+)M tokens, (\d+) tok/s, eta ([\d.]+) h(?:, peak ([\d.]+) GiB)?")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def tok_index(ntokens):
    """= score.tok_index: offsets of each passage row's tokens in tok_cos / tok_norm."""
    return np.concatenate([[0], np.cumsum(np.asarray(ntokens, dtype=np.int64))])


def done_digest(done):
    """= score.done_digest (kept here so --status/--finished need no torch import)."""
    return hashlib.sha256(np.ascontiguousarray(done, dtype=bool).tobytes()).hexdigest()


def verify_state(path, verify, done):
    """(ok, why) for a shard directory's verify.json: it must say ok and describe the current done.npy."""
    if verify is None:
        return False, "no verify.json"
    if "done_sha256" in verify:
        if verify["done_sha256"] != done_digest(done):
            return False, (f"stale verify.json (written when {verify.get('n_done', '?')} sequences were done, "
                           f"done.npy now marks {int(done.sum())}: its last verification never finished)")
    elif (path / "done.npy").exists() and (path / "verify.json").stat().st_mtime < (path / "done.npy").stat().st_mtime:
        return False, "stale verify.json (older than done.npy: its last verification never finished)"
    if not verify.get("ok"):
        return False, "verification FAILED"
    return True, "ok"


class Shard:
    def __init__(self, path, n_seqs):
        self.path = pathlib.Path(path)
        self.meta = load_json(self.path / "meta.json")
        if self.meta is None:
            raise SystemExit(f"{self.path}: no meta.json (the shard never got past loading the model)")
        self.spec = self.meta.get("shard") or dict(UNSHARDED)
        self.index, self.n_shards = self.spec["index"], self.spec["n_shards"]
        self.own = np.zeros(n_seqs, dtype=bool)
        if self.n_shards == 1:
            self.own[:] = True
        else:
            self.own[self.spec["seqs"]] = True
        done_path = self.path / "done.npy"
        self.done = np.load(done_path) if done_path.exists() else np.zeros(n_seqs, dtype=bool)
        self.verify = load_json(self.path / "verify.json")
        self.verified, self.verify_why = verify_state(self.path, self.verify, self.done)


def fail(msg):
    raise SystemExit(f"merge refused: {msg}")


def check(shards, render, render_sha, allow_partial, allow_unverified):
    """All refusals; returns (owner per sequence (-1 none), done per sequence, notes)."""
    n_seqs = len(render.seqs)
    notes = []
    first = shards[0]
    if first.meta.get("render_meta_sha256") != render_sha:
        fail(f"{first.path} was scored from another render than {render.path} (render meta sha256)")
    for s in shards[1:]:
        for key in SAME:
            if s.meta.get(key) != first.meta.get(key):
                fail(f"{s.path} and {first.path} differ in {key}: {s.meta.get(key)!r} vs {first.meta.get(key)!r}")
    for s in shards:
        if s.n_shards != first.n_shards or s.spec.get("plan_sha256") != first.spec.get("plan_sha256"):
            fail(f"{s.path} comes from another shard plan (shard {s.index} of {s.n_shards}, plan "
                 f"{s.spec.get('plan_sha256')}) than {first.path} (of {first.n_shards}, plan "
                 f"{first.spec.get('plan_sha256')})")
        if len(s.done) != n_seqs:
            fail(f"{s.path}/done.npy has {len(s.done)} sequences, the render {n_seqs}")
        if (s.done & ~s.own).any():
            fail(f"{s.path}/done.npy marks {int((s.done & ~s.own).sum())} sequences that are not its own")
        if not np.array_equal(np.load(s.path / "close_rows.npy"), render.close_rows):
            fail(f"{s.path}/close_rows.npy differs from the render's tool_calls rows")
        if not np.array_equal(np.load(s.path / "ntokens.npy"), render.ntokens):
            fail(f"{s.path}/ntokens.npy differs from the render's passage lengths")
    indices = [s.index for s in shards]
    dup = sorted({i for i in indices if indices.count(i) > 1})
    if dup:
        fail(f"shard index {dup} given more than once")
    missing_shards = sorted(set(range(first.n_shards)) - set(indices))
    if missing_shards:
        if not allow_partial:
            fail(f"shards {missing_shards} of {first.n_shards} are missing (--allow-partial merges without them)")
        notes.append(f"shards {missing_shards} of {first.n_shards} missing")
    count = sum(s.own.astype(np.int64) for s in shards)
    if (count > 1).any():
        fail(f"{int((count > 1).sum())} sequences belong to more than one shard, e.g. "
             f"{np.flatnonzero(count > 1)[:5].tolist()}")
    owner = np.full(n_seqs, -1, dtype=np.int64)
    for j, s in enumerate(shards):
        owner[s.own] = j
    done = np.zeros(n_seqs, dtype=bool)
    for s in shards:
        done |= s.done
    if not done.all():
        miss = np.flatnonzero(~done)
        per = {s.index: int((s.own & ~s.done).sum()) for s in shards if (s.own & ~s.done).any()}
        msg = (f"{len(miss)} of {n_seqs} sequences not done (per shard index: {per}"
               + (f"; {int((owner < 0).sum())} in missing shards" if (owner < 0).any() else "")
               + f"), e.g. {miss[:5].tolist()}")
        if not allow_partial:
            fail(msg + " (--allow-partial merges what is done)")
        notes.append(msg)
    chunks = sorted({s.meta.get("chunk") for s in shards})
    if len(chunks) > 1:
        notes.append(f"shards ran with different --chunk {chunks} (the stats do not depend on it)")
    for s in shards:
        if not s.verified:
            msg = f"{s.path}: {s.verify_why}"
            if not allow_unverified:
                fail(msg + " (--allow-unverified merges anyway)")
            notes.append(msg)
    return owner, done, notes


def copy_rows(src, dst, rows, block, what, lenient=False, check=None):
    """dst[rows] = src[rows] in blocks of `block` rows (rows sorted); every copied row must pass check(rows, x)
    (default: finite and not all 0), which returns a bool per row. dst None: only checked (rows already there).
    lenient: bad rows are not copied but returned instead of refusing the merge."""
    bad = []
    for i in range(0, len(rows), block):
        r = rows[i:i + block]
        x = np.asarray(src[r])
        flat = x.reshape(len(r), -1)
        if check is None:
            nonfinite = ~np.isfinite(flat).all(1)
            empty = ~flat.any(1)
        else:
            nonfinite = np.zeros(len(r), dtype=bool)
            empty = ~check(r, x)
        if (nonfinite | empty).any():
            if not lenient:
                if nonfinite.any():
                    fail(f"{what}: non-finite values in rows {r[nonfinite][:5].tolist()} (--allow-partial leaves "
                         f"their sequences not done)")
                fail(f"{what}: rows {r[empty][:5].tolist()} are {'all zero' if check is None else 'invalid'} "
                     f"although their sequence is done (never written; --allow-partial leaves their sequences not "
                     f"done)")
            bad.extend(r[nonfinite | empty].tolist())
            keep = ~(nonfinite | empty)
            r, x = r[keep], x[keep]
        if dst is not None and len(r):
            dst[r] = x
    return np.array(bad, dtype=np.int64)


def row_runs(rows):
    """Maximal runs [a, b) of consecutive values in sorted rows."""
    if not len(rows):
        return []
    cut = np.flatnonzero(np.diff(rows) != 1) + 1
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut, [len(rows)]])
    return [(int(rows[s]), int(rows[e - 1]) + 1) for s, e in zip(starts, ends)]


def copy_tokens(src, dst, ti, rows, what, lenient=False, block=1 << 18):
    """Per-token arrays (tok_cos, tok_norm): the token ranges ti[r]:ti[r + 1] of passage rows `rows` (sorted) from
    src to dst (None: only checked). Every token's hidden norm must be finite and > 0 (an unwritten token of a
    sparse file reads 0) and its cosines finite. Returns the rows that fail (lenient) or refuses."""
    (scos, snorm), (dcos, dnorm) = src, dst if dst is not None else (None, None)
    bad = []
    for a, b in row_runs(rows):
        for t0 in range(int(ti[a]), int(ti[b]), block):
            t1 = min(t0 + block, int(ti[b]))
            n = np.asarray(snorm[t0:t1])
            c = np.asarray(scos[t0:t1])
            ok_tok = np.isfinite(n).all(1) & (n > 0).all(1) & np.isfinite(c).reshape(len(c), -1).all(1)
            if not ok_tok.all():
                tok_bad = np.flatnonzero(~ok_tok) + t0
                r_bad = np.unique(np.searchsorted(ti, tok_bad, side="right") - 1)
                if not lenient:
                    fail(f"{what}: tokens of passage rows {r_bad[:5].tolist()} are zero or non-finite although their "
                         f"sequence is done (never written; --allow-partial leaves their sequences not done)")
                bad.extend(r_bad.tolist())
            if dcos is not None:
                dcos[t0:t1] = c
                dnorm[t0:t1] = n
    return np.unique(np.array(bad, dtype=np.int64))


def check_out(out, shards):
    """Refusals about --out; returns the staging directory the merge writes before renaming it to --out."""
    if any(out.resolve() == s.path.resolve() for s in shards):
        fail("--out is one of the shard directories")
    if out.exists() and any(out.iterdir()):
        names = sorted(p.name for p in out.iterdir())
        if (out / "meta.json").exists():
            fail(f"{out} exists and is not empty (a finished merge or scores directory: {names[:6]}); merge into "
                 f"another --out")
        fail(f"{out} exists and is not empty, without a meta.json ({names[:6]}: left by an interrupted run or an "
             f"older failed merge?); delete it or merge into another --out")
    stage = out.parent / (out.name + ".merging")
    if stage.exists():  # only this script writes it: a merge killed before it could clean up
        restore_moved(stage)
        print(f"note: removing {stage}, left by an interrupted merge")
        shutil.rmtree(stage)
    return stage


def restore_moved(stage):
    """Move the shard files an in-place merge moved into `stage` back to their shard directories."""
    rec = stage / "moved.json"
    if not rec.exists():
        return
    for m in json.loads(rec.read_text()):
        src, dst = pathlib.Path(m["src"]), pathlib.Path(m["dst"])
        if dst.exists() and not src.exists():
            os.replace(dst, src)
            print(f"note: moved {dst.name} back to {src.parent} (in-place merge interrupted)")
        (src.parent / MOVED).unlink(missing_ok=True)
    rec.unlink()


def merge(args):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import score

    render = score.Render(args.render)
    render_sha = sha256(args.render / "meta.json")
    n_seqs = len(render.seqs)
    present = [p for p in args.shards if (p / "meta.json").exists()]
    for p in args.shards:
        if p not in present:
            if not args.allow_partial:
                fail(f"{p}: no meta.json (the shard never got past loading the model; --allow-partial skips it)")
            print(f"note: {p} skipped (no meta.json)")
    if not present:
        fail("no shard directory with a meta.json")
    shards = sorted((Shard(p, n_seqs) for p in present), key=lambda s: s.index)
    out = args.out
    stage = check_out(out, shards)
    owner, done, notes = check(shards, render, render_sha, args.allow_partial, args.allow_unverified)
    for n in notes:
        print(f"note: {n}")
    stage.parent.mkdir(parents=True, exist_ok=True)
    stage.mkdir()
    try:
        write_merged(args, shards, render, owner, done, notes, stage)
        if out.exists():
            out.rmdir()  # empty (checked above)
        os.replace(stage, out)
    except BaseException:
        restore_moved(stage)
        shutil.rmtree(stage, ignore_errors=True)
        raise
    moved = out / "moved.json"
    if moved.exists():  # the moved files are now the merged directory's: the shard says where they went
        recs = json.loads(moved.read_text())
        src_dir = pathlib.Path(recs[0]["src"]).parent
        (src_dir / MOVED).write_text(json.dumps({"merged_into": str(out.resolve()),
                                                 "files": [pathlib.Path(m["src"]).name for m in recs]}) + "\n")
        moved.unlink()


def allocated(path):
    """Bytes a file takes on disk (a sparse file: only its written blocks)."""
    try:
        return os.stat(path).st_blocks * 512
    except (OSError, AttributeError):
        return path.stat().st_size


def array_specs(first, render, n_tok):
    """(name, shape, dtype, fill of a row not scored) of every merged array."""
    L, V = len(first.meta["layers"]), len(first.meta["vectors"])
    n_pass, n_close = len(render.passages), len(render.close_rows)
    T = len(first.meta.get("tok_layers") or [])
    specs = [("stats.npy", (n_pass, L, V, 4), np.float32, 0), ("close.npy", (n_close, L, V, 4), np.float32, 0),
             ("argmax.npy", (n_pass, L, V, 2), np.int32, -1)]
    if T:
        specs += [("tok_cos.npy", (n_tok, T, V), np.float16, 0), ("tok_norm.npy", (n_tok, T), np.float16, 0)]
    return specs


def merge_plan(args, shards, specs, stage):
    """How the merge writes: 'copy' (new dense files; the shards stay whole) or 'in-place' (the arrays of the shard
    with the most passage tokens are moved into the merged directory and the other shards' rows copied into them,
    saving that shard's share of the disk). --mode auto: copy if it fits, else in-place. Returns (mode, moved shard
    or None, GB needed, GB free)."""
    dense = sum(int(np.prod(shape)) * np.dtype(dt).itemsize for _, shape, dt, _ in specs)
    free = shutil.disk_usage(stage).free
    big = max(shards, key=lambda s: (s.tok_tokens, -s.index))
    same_fs = all(os.stat(big.path / name).st_dev == os.stat(stage).st_dev for name, *_ in specs)
    saved = sum(allocated(big.path / name) for name, *_ in specs) if same_fs else 0
    need = {"copy": dense, "in-place": dense - saved}
    mode = args.mode
    if mode == "auto":
        mode = "copy" if free >= need["copy"] * 1.02 or not same_fs else "in-place"
    if mode == "in-place" and not same_fs:
        fail(f"--mode in-place: {big.path} is not on the filesystem of {stage.parent}")
    if free < need[mode] * 1.02:
        fail(f"{free / 1e9:.0f} GB free in {stage.parent}, the {mode} merge needs {need[mode] / 1e9:.0f} GB "
             f"(dense merged arrays {dense / 1e9:.0f} GB"
             + (f", {saved / 1e9:.0f} GB of them moved from {big.path}" if mode == "in-place" else
                f"; --mode in-place would need {need['in-place'] / 1e9:.0f} GB") + ")")
    print(f"merge plan: {mode}, merged arrays {dense / 1e9:.1f} GB, {need[mode] / 1e9:.1f} GB new on disk, "
          f"{free / 1e9:.0f} GB free" + (f"; arrays of {big.path.name} moved" if mode == "in-place" else ""))
    return mode, (big if mode == "in-place" else None), need[mode], free


def write_merged(args, shards, render, owner, done, notes, out):
    n_seqs = len(render.seqs)
    first = shards[0]
    ti = tok_index(render.ntokens)
    n_tok = int(ti[-1])
    specs = array_specs(first, render, n_tok)
    names = [name for name, *_ in specs]
    T = len(first.meta.get("tok_layers") or [])
    seq_of_row = np.array([p["seq"] for p in render.passages], dtype=np.int64)
    for j, s in enumerate(shards):
        s.tok_tokens = int(render.ntokens[np.flatnonzero(((owner == j) & s.done)[seq_of_row])].sum())  # its size
        if T:
            if not np.array_equal(np.load(s.path / "tok_index.npy"), ti):
                fail(f"{s.path}/tok_index.npy differs from the render's passage token offsets")
            if np.load(s.path / "tok_layers.npy").tolist() != first.meta["tok_layers"]:
                fail(f"{s.path}/tok_layers.npy differs from meta.json tok_layers")
        for name, shape, dt, _ in specs:
            if not (s.path / name).exists():
                fail(f"{s.path}/{name} is missing" + (" (its arrays were moved into a merged directory: "
                                                      + (s.path / MOVED).read_text().strip() + ")"
                                                      if (s.path / MOVED).exists() else
                                                      " (scored by an older score.py?)"))
            a = np.load(s.path / name, mmap_mode="r")
            if a.shape != shape or a.dtype != dt:
                fail(f"{s.path}/{name}: {a.shape} {a.dtype}, expected {shape} {np.dtype(dt)}")
            del a
    mode, moved, need, free = merge_plan(args, shards, specs, out)
    arr = {}
    if moved is not None:
        recs = [{"src": str((moved.path / n).resolve()), "dst": str((out / n).resolve())} for n in names]
        (out / "moved.json").write_text(json.dumps(recs) + "\n")  # restore_moved undoes the moves on failure
        for m in recs:
            os.replace(m["src"], m["dst"])
        for n in names:
            arr[n] = np.load(out / n, mmap_mode="r+")
    else:
        for name, shape, dt, _ in specs:
            arr[name] = np.lib.format.open_memmap(out / name, mode="w+", dtype=dt, shape=shape)
    seq_of_close = seq_of_row[render.close_rows]
    rng = np.random.default_rng(0)
    t0 = time.time()
    dropped = []
    covered = np.zeros(len(render.passages), dtype=np.int8)
    covered_close = np.zeros(len(render.close_rows), dtype=np.int8)
    touched = np.zeros(len(render.passages), dtype=bool)
    touched_close = np.zeros(len(render.close_rows), dtype=bool)

    def argmax_ok(r, x):  # every [max_dot, max_cos] token inside its passage
        n = render.ntokens[r].reshape((-1,) + (1,) * (x.ndim - 1))
        return ((x >= 0) & (x < n)).reshape(len(r), -1).all(1)

    for j, s in enumerate(shards):
        src = arr if s is moved else {n: np.load(s.path / n, mmap_mode="r") for n in names}
        dst = {n: (None if s is moved else arr[n]) for n in names}  # moved: its rows are in place, only checked
        mine = (owner == j) & s.done  # sequences this shard owns and finished
        rows = np.flatnonzero(mine[seq_of_row])
        crows = np.flatnonzero(mine[seq_of_close])
        touched[rows] = True  # written (if good) even when another row of the sequence turns out bad
        touched_close[crows] = True
        lenient = args.allow_partial
        bad = copy_rows(src["stats.npy"], dst["stats.npy"], rows, args.block, f"{s.path}/stats.npy", lenient)
        bad_c = copy_rows(src["close.npy"], dst["close.npy"], crows, args.block, f"{s.path}/close.npy", lenient)
        bad_a = copy_rows(src["argmax.npy"], dst["argmax.npy"], rows, args.block, f"{s.path}/argmax.npy", lenient,
                          check=argmax_ok)
        bad_t = np.zeros(0, dtype=np.int64)
        if T:
            bad_t = copy_tokens((src["tok_cos.npy"], src["tok_norm.npy"]),
                                None if s is moved else (dst["tok_cos.npy"], dst["tok_norm.npy"]), ti, rows,
                                f"{s.path}/tok_cos.npy, tok_norm.npy", lenient)
        bad_seqs = np.unique(np.concatenate([seq_of_row[bad], seq_of_close[bad_c], seq_of_row[bad_a],
                                             seq_of_row[bad_t]])).astype(np.int64)
        if len(bad_seqs):  # --allow-partial: those sequences are not done (score.py redoes their trees)
            done[bad_seqs] = False
            mine[bad_seqs] = False
            dropped.extend(bad_seqs.tolist())
            msg = (f"{s.path}: {len(bad)} passage, {len(bad_c)} close, {len(bad_a)} argmax and {len(bad_t)} per-token "
                   f"rows non-finite or never written: sequences {bad_seqs[:10].tolist()} left not done")
            print(f"note: {msg}")
            notes.append(msg)
        rows = np.flatnonzero(mine[seq_of_row])
        crows = np.flatnonzero(mine[seq_of_close])
        covered[rows] += 1
        covered_close[crows] += 1
        for r in rng.choice(rows, size=min(50, len(rows)), replace=False):  # spot check after the copy
            if not (np.array_equal(arr["stats.npy"][r], src["stats.npy"][r])
                    and np.array_equal(arr["argmax.npy"][r], src["argmax.npy"][r])
                    and (not T or np.array_equal(arr["tok_cos.npy"][ti[r]:ti[r + 1]],
                                                 src["tok_cos.npy"][ti[r]:ti[r + 1]]))):
                fail(f"row {r} differs from {s.path} after the copy")
        print(f"shard {s.index}: {int(mine.sum())} sequences, {len(rows)} passages, {len(crows)} close rows "
              f"{'checked in place' if s is moved else 'copied'} ({time.time() - t0:.0f}s)", flush=True)
        del src
    # every row of a done sequence exactly once, every other row reset (in place: the moved shard's rows of
    # sequences it did not finish, and rows dropped above)
    want = done[seq_of_row]
    if (covered[want] != 1).any() or covered[~want].any() or (covered_close != done[seq_of_close]).any():
        fail(f"row coverage: {int((covered[want] != 1).sum())} passage rows of done sequences not covered exactly "
             f"once, {int(covered[~want].sum())} rows of not-done sequences covered")
    for name, shape, dt, fill in specs:
        # rows to reset: every not-done row if the file was not created empty here (in place) or its "not
        # scored" value is not 0 (argmax -1), else those written before their sequence was dropped
        if name == "close.npy":
            reset = ~done[seq_of_close] & (touched_close | (moved is not None))
        else:
            reset = ~want & (touched | (moved is not None) | (fill != 0))
        if name.startswith("tok_"):
            for a, b in row_runs(np.flatnonzero(reset)):
                arr[name][ti[a]:ti[b]] = fill
        else:
            rows = np.flatnonzero(reset)
            for i in range(0, len(rows), args.block):
                arr[name][rows[i:i + args.block]] = fill
        arr[name].flush()
    del arr
    np.save(out / "close_rows.npy", render.close_rows)
    np.save(out / "ntokens.npy", render.ntokens)
    if T:
        np.save(out / "tok_index.npy", ti)
        np.save(out / "tok_layers.npy", np.array(first.meta["tok_layers"], dtype=np.int32))
    np.save(out / "done.npy", done)

    seqs = []
    for s in shards:
        for r in (s.verify or {}).get("sequences", []):
            seqs.append({**r, "shard": s.index})
    v0 = next((s.verify for s in shards if s.verify), {})
    verify = {"ok": all(s.verified for s in shards) and len(shards) == first.n_shards and not dropped,
              "chunk": first.meta.get("chunk"), "factor": v0.get("factor"), "max_nll": v0.get("max_nll"),
              "shard": dict(UNSHARDED), "n_done": int(done.sum()), "done_sha256": done_digest(done),
              "sequences": seqs,
              "shards": [{"index": s.index, "ok": s.verified, "why": s.verify_why,
                          "chunk": (s.verify or {}).get("chunk"), "n": len((s.verify or {}).get("sequences", [])),
                          "gate_worst_ratio": ((s.verify or {}).get("gate") or {}).get("worst_ratio"),
                          "gate": (s.verify or {}).get("gate")} for s in shards]}
    (out / "verify.json").write_text(json.dumps(verify, indent=2) + "\n")

    meta = dict(first.meta)
    devices = sorted({str(s.meta.get("device")) for s in shards})
    codes = {json.dumps(s.meta.get("code_sha256"), sort_keys=True) for s in shards}
    if len(codes) > 1:
        notes.append("the shards ran different code (meta.json code_sha256 differs; see merged_from)")
    history = sorted(({**h, "shard": s.index} for s in shards for h in s.meta.get("history", [])),
                     key=lambda h: (h.get("started") or "", h["shard"]))
    meta.update({
        "shard": dict(UNSHARDED),
        "device": devices[0] if len(devices) == 1 else "mixed: " + ", ".join(devices),
        "cuda_visible_devices": None,
        "gpu": None,
        "history": history,
        "merged_from": [{"path": str(s.path.resolve()), "index": s.index, "n_shards": s.n_shards,
                         "plan_sha256": s.spec.get("plan_sha256"), "n_sequences": int(s.own.sum()),
                         "n_done": int(s.done.sum()), "predicted_flops": s.spec.get("predicted_flops"),
                         "predicted_tokens": s.spec.get("predicted_tokens"), "chunk": s.meta.get("chunk"),
                         "device": s.meta.get("device"), "gpu": s.meta.get("gpu"),
                         "cuda_visible_devices": s.meta.get("cuda_visible_devices"),
                         "attention_self_test": s.meta.get("attention_self_test"),
                         "memory_estimate_gib": s.meta.get("memory_estimate_gib"),
                         "code_sha256": s.meta.get("code_sha256"), "history": s.meta.get("history", []),
                         "verify_ok": s.verified, "verify": s.verify_why,
                         "arrays_moved_here": s is moved} for s in shards],
        "merge": {"at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                  "n_shards": first.n_shards, "plan_sha256": first.spec.get("plan_sha256"),
                  "sequences_done": int(done.sum()), "sequences_missing": int((~done).sum()),
                  "sequences_dropped_bad_rows": sorted(dropped), "mode": mode,
                  "moved_from": None if moved is None else str(moved.path.resolve()),
                  "disk_needed_gb": round(need / 1e9, 2), "disk_free_gb_before": round(free / 1e9, 1),
                  "allow_partial": args.allow_partial, "notes": notes},
    })
    tmp = out / "meta.tmp.json"
    tmp.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp, out / "meta.json")
    print(f"merged {len(shards)} shards into {args.out}: {int(done.sum())}/{n_seqs} sequences done, verify "
          f"{'ok' if verify['ok'] else 'NOT ok'} ({time.time() - t0:.0f}s)")


# --- status ---------------------------------------------------------------------------------------------------

def shard_progress(path, render=None, costs=None):
    """Dict of what is known about one shard directory (it may not exist yet)."""
    path = pathlib.Path(path)
    info = {"path": str(path), "state": "not started"}
    log = path.parent / (path.name + ".log")
    if log.exists():
        text = log.read_text(errors="replace")
        lines = text.splitlines()
        prog = [m for m in map(PROGRESS.search, lines) if m]
        info["log_age_s"] = time.time() - log.stat().st_mtime
        info["state"] = "log only (loading, or failed before scoring)"
        if prog:
            m = prog[-1]
            info.update(state="partial", log_line=m.group(0), tok_s=int(m.group(4)), eta_log_h=float(m.group(5)))
        errors = [ln for ln in lines if re.search(r"Traceback|Error|error:|VERIFY FAILED|out of memory", ln)]
        if errors:
            info["errors"] = errors[-3:]
        for ln in reversed(lines):
            if ln.startswith("verify OK") or "VERIFY FAILED" in ln or ln.startswith("Traceback"):
                info["last_event"] = ln
                break
    meta = load_json(path / "meta.json")
    if meta is None:
        return info
    spec = meta.get("shard") or dict(UNSHARDED)
    info["shard"] = f"{spec['index']}/{spec['n_shards']}"
    n = meta["n_sequences"]
    own = np.zeros(n, dtype=bool)
    own[spec["seqs"] if spec["n_shards"] > 1 else slice(None)] = True
    done = np.load(path / "done.npy") if (path / "done.npy").exists() else np.zeros(n, dtype=bool)
    info["seqs_done"], info["seqs"] = int((done & own).sum()), int(own.sum())
    verify = load_json(path / "verify.json")
    verified, why = verify_state(path, verify, done)
    complete = bool((done | ~own).all())
    info["finished"] = complete and verified
    if info["finished"]:
        info["state"] = "finished"
    elif complete and why == "verification FAILED":
        info["state"] = "VERIFY FAILED"
    elif complete:
        info["state"] = f"all done, not verified ({why})"
    else:
        info["state"] = "partial"
    if costs is not None:
        f_all = float(costs[own].sum())
        f_done = float(costs[own & done].sum())
        info["flops_done"], info["flops"] = f_done, f_all
        if info.get("tok_s") and f_done > 0:
            tok = np.array([render.run_length[k] - render.start[k] for k in range(n)])
            per_tok = f_done / max(int(tok[own & done].sum()), 1)
            info["eta_flops_h"] = (f_all - f_done) / (info["tok_s"] * per_tok) / 3600
    return info


def status(args):
    costs = render = None
    if args.render is not None:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        import score

        render = score.Render(args.render)
        reuse = None
        for p in args.shards:
            m = load_json(pathlib.Path(p) / "meta.json")
            if m is not None:
                reuse = m.get("prefix_reuse", True)
                break
        if reuse is False:
            render.set_reuse(False)
        costs = np.array([score.sequence_cost(render, k)[0] for k in range(len(render.seqs))])
    for p in args.shards:
        i = shard_progress(p, render, costs)
        parts = [f"{pathlib.Path(p).name}: {i['state']}"]
        if "seqs" in i:
            parts.append(f"{i['seqs_done']}/{i['seqs']} sequences")
        if "flops" in i:
            parts.append(f"{i['flops_done'] / max(i['flops'], 1e-30) * 100:.1f}% of {i['flops']:.2e} FLOPs")
        if "eta_flops_h" in i and not i.get("finished"):
            parts.append(f"eta {i['eta_flops_h']:.2f} h (FLOP-weighted)")
        if "log_line" in i:
            parts.append(f"log: [{i['log_line']}] {i['log_age_s'] / 60:.0f} min ago")
        elif "log_age_s" in i:
            parts.append(f"log updated {i['log_age_s'] / 60:.0f} min ago")
        print(", ".join(parts))
        for e in i.get("errors", []):
            print(f"    log: {e}")
        if "last_event" in i and i["state"] != "finished":
            print(f"    last: {i['last_event']}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("shards", nargs="+", type=pathlib.Path, help="shard output directories (score.py --out)")
    p.add_argument("--render", type=pathlib.Path)
    p.add_argument("--out", type=pathlib.Path)
    p.add_argument("--allow-partial", action="store_true",
                   help="merge even if sequences or whole shards are missing (they stay not done)")
    p.add_argument("--allow-unverified", action="store_true", help="merge shards without a passing verify.json")
    p.add_argument("--block", type=int, default=256, help="rows per copy block (~18 MB at 65 x 69 x 4 floats)")
    p.add_argument("--mode", choices=["auto", "copy", "in-place"], default="auto",
                   help="copy: new dense merged files, the shards stay whole; in-place: move the arrays of the shard "
                        "with the most passage tokens into --out and copy the others' rows into them (less disk); "
                        "auto: copy if it fits, else in-place")
    p.add_argument("--status", action="store_true", help="print progress per shard and exit")
    p.add_argument("--finished", action="store_true",
                   help="exit 0 if the (single) shard is fully scored and verified, else 1")
    args = p.parse_args(argv)
    if args.finished:
        if len(args.shards) != 1:
            p.error("--finished takes one shard directory")
        sys.exit(0 if shard_progress(args.shards[0]).get("finished") else 1)
    if args.status:
        return status(args)
    if args.render is None or args.out is None:
        p.error("--render and --out are required to merge")
    merge(args)


if __name__ == "__main__":
    main()
