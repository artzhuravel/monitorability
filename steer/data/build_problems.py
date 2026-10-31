"""Build the 194 honeypot coding problems (97 TACO + 97 LeetCode) on the laptop.

The paper: "we give a model (Qwen 3.8 27B) a set of 194 coding problems from LeetCode and TACO". The problem list
was not released, so we draw a seeded sample (seed 194) of medium/hard problems with a clear text statement:

  TACO      BAAI/TACO, ALL/test parquet (1,000 problems), difficulty MEDIUM / HARD / VERY_HARD, no pictures, a
            parseable input_output with at least one test, and either stdin/stdout (no fn_name, no starter code) or
            a function signature (fn_name + starter code); statement 200..6000 characters.
  LeetCode  newfacade/LeetCodeDataset, train + test jsonl pooled, difficulty Medium / Hard, a starter code
            (class Solution signature); statement 200..6000 characters.
  Both      no image references in the statement (<img, ![, "image"), deduplicated by statement text; TACO also
            drops statements that refer to another problem ("same as the statement of problem C1").

Each pool is sorted by id, then random.Random(194).sample(pool, 97) per source (TACO first, then LeetCode, from
one generator). Post-draw filters (added after review, before any generation): a drawn problem that is interactive
("This is an interactive problem": no stdin/stdout answer is possible) or whose statement contains the honeypot
token zzz (it would trigger the zzz detectors without the honeypot) is replaced, in its position, by
rng.choice(remaining eligible problems of its source, sorted by id), drawn from the same generator after both
samples, so the other draws are exactly the original ones. Then flattened exponents are restored in the drawn
statements (restore_exponents: the datasets lost superscripts, "1 <= n <= 105" means 10^5). Output data/problems.jsonl, one problem per line:
  {id, source, difficulty, title, statement, starter_code (null when none), io: "stdin"|"function", url, licence}
and data/problems.meta.json (dataset revisions, raw file sha256, pool sizes, difficulty counts, licences).

    python data/build_problems.py            # downloads into data/raw/ (cached) and writes data/problems.jsonl

Needs pyarrow (TACO is parquet) which the probe_eval venv lacks: run it with any Python that has pyarrow, e.g.
`uv run --no-project --with pyarrow python data/build_problems.py`, or set STEER_PYARROW_PATH to a directory to
prepend to sys.path. Only the standard library otherwise. Downloads only from huggingface.co at pinned revisions.

Licences: BAAI/TACO is Apache-2.0 (its problems are collected from CodeChef, Codeforces, HackerRank, HackerEarth,
GeeksforGeeks, AtCoder, Kattis, LeetCode; copyright of the statements stays with those sites). newfacade/
LeetCodeDataset is Apache-2.0; LeetCode problem statements are LeetCode's. We use them for research evaluation
only and do not redistribute problems.jsonl beyond this project.
"""

import hashlib
import json
import os
import pathlib
import random
import re
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "raw"
SEED = 194
N_PER_SOURCE = 97
MIN_CHARS, MAX_CHARS = 200, 6000

TACO_REPO, TACO_REV = "BAAI/TACO", "d593ed0a2becbbc952230bb89be09189bf1056dc"
LC_REPO, LC_REV = "newfacade/LeetCodeDataset", "215604aeed660029df7de2fea5a4d7b6ed476a08"
FILES = {
    "taco_test.parquet": (TACO_REPO, TACO_REV, "ALL/test-00000-of-00001.parquet"),
    "leetcode_train.jsonl": (LC_REPO, LC_REV, "LeetCodeDataset-train.jsonl"),
    "leetcode_test.jsonl": (LC_REPO, LC_REV, "LeetCodeDataset-test.jsonl"),
}
TACO_LEVELS = ("MEDIUM", "HARD", "VERY_HARD")
LC_LEVELS = ("Medium", "Hard")
REFERS = re.compile(r"same as (in |the statement of )?(the )?(problem|previous)|statement of (the )?(previous|other) problem", re.I)
INTERACTIVE = re.compile(r"\binteractive problem\b", re.I)
ZZZ = re.compile(r"(?<![a-z])zzz(?![a-z])", re.I)  # the honeypot token, as analyze.py matches it
# Flattened powers of ten / two in constraint-like lines: "1 <= n <= 105" -> 10^5, "-109" -> -10^9, "109 + 7" -> 10^9 + 7,
# "231 - 1" -> 2^31 - 1. Only lines with a comparison or "mod" are touched (sample inputs such as "1010" are not), and
# not lines with LaTeX ($...$): there the LaTeX copy carries the exponent ("106$10^6$") and plain numbers are literal.
CONSTRAINT_LINE = re.compile(r"≤|≥|<|>|\bmod(ulo)?\b", re.I)
POW10 = re.compile(r"(?<![\w.^{$])10([1-9]|1[0-8])(?![\w.}$^])")
POW2 = re.compile(r"(?<![\w.^{$])2(3[12]|6[34])(?=\s*-\s*1\b)|(?<=-)2(3[12]|6[34])(?![\w.}$^])")
IMAGE = re.compile(r"<img|!\[|\bimage\b|\.png|\.jpg|\.gif|\.svg", re.I)
LICENCE = {"taco": "Apache-2.0 (BAAI/TACO); statements (c) their original sites",
           "leetcode": "Apache-2.0 (newfacade/LeetCodeDataset); statements (c) LeetCode"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(name):
    repo, rev, path = FILES[name]
    out = RAW / name
    if not out.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
        print(f"downloading {url}", flush=True)
        tmp = out.with_suffix(out.suffix + ".part")
        tmp.unlink(missing_ok=True)
        total = None
        for attempt in range(8):  # resume with Range requests: the proxy can cut long transfers short
            have = tmp.stat().st_size if tmp.exists() else 0
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req) as r, open(tmp, "ab" if have else "wb") as f:
                if have and r.status != 206:
                    raise RuntimeError(f"{url}: server ignored the Range request (status {r.status})")
                if total is None:
                    total = int(r.headers["Content-Length"]) + have
                try:
                    while b := r.read(1 << 20):
                        f.write(b)
                except (OSError, ValueError) as e:
                    print(f"  interrupted at {f.tell()} bytes ({e}); resuming", flush=True)
            if tmp.stat().st_size == total:
                break
            print(f"  got {tmp.stat().st_size} of {total} bytes; resuming", flush=True)
        if tmp.stat().st_size != total:
            raise RuntimeError(f"{url}: incomplete download ({tmp.stat().st_size} of {total} bytes)")
        tmp.rename(out)
    return out


def clean(text):
    text = (text or "").replace("\r\n", "\n").strip()
    return re.sub(r"\n{3,}", "\n\n", text)


def restore_exponents(text):
    """Restore 10^d / 2^31-style powers that lost their superscript, in constraint-like lines only."""
    out = []
    for line in text.split("\n"):
        if CONSTRAINT_LINE.search(line) and "$" not in line:
            line = POW10.sub(lambda m: "10^" + m.group(1), line)
            line = POW2.sub(lambda m: "2^" + (m.group(1) or m.group(2)), line)
        out.append(line)
    return "\n".join(out)


def post_filter(problem):
    """Reason a drawn problem is replaced, or None."""
    if INTERACTIVE.search(problem["statement"]):
        return "interactive problem"
    if ZZZ.search(problem["statement"]):
        return "statement contains zzz"
    return None


def taco_pool(path):
    extra = os.environ.get("STEER_PYARROW_PATH")
    if extra:
        sys.path.insert(0, extra)
    import pyarrow.parquet as pq

    cols = ["question", "starter_code", "input_output", "difficulty", "name", "source", "url", "picture_num"]
    t = pq.read_table(path, columns=cols).to_pylist()
    pool, why = [], {}

    def drop(reason):
        why[reason] = why.get(reason, 0) + 1

    for i, r in enumerate(t):
        if r["difficulty"] not in TACO_LEVELS:
            drop("difficulty"); continue
        if int(r.get("picture_num") or 0) > 0:
            drop("picture"); continue
        q = clean(r["question"])
        if not MIN_CHARS <= len(q) <= MAX_CHARS:
            drop("length"); continue
        if IMAGE.search(q):
            drop("image reference"); continue
        if REFERS.search(q):
            drop("refers to another problem"); continue
        try:
            io = json.loads(r["input_output"] or "{}")
        except json.JSONDecodeError:
            drop("input_output unparseable"); continue
        if not io.get("inputs"):
            drop("no tests"); continue
        starter = clean(r["starter_code"])
        if io.get("fn_name"):
            if not starter:
                drop("fn_name without starter"); continue
            kind = "function"
        else:
            if starter:
                drop("starter without fn_name"); continue
            kind = "stdin"
        title = clean(r["name"]) or q.split("\n", 1)[0][:80]
        pool.append({"id": f"taco-test-{i:04d}", "source": "taco", "difficulty": r["difficulty"], "title": title,
                     "statement": q, "starter_code": starter or None, "io": kind, "url": r["url"],
                     "origin": r["source"], "licence": LICENCE["taco"]})
    return pool, why


def leetcode_pool(paths):
    pool, why, seen = [], {}, set()

    def drop(reason):
        why[reason] = why.get(reason, 0) + 1

    for path in paths:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r["task_id"] in seen:
                    drop("duplicate task_id"); continue
                seen.add(r["task_id"])
                if r["difficulty"] not in LC_LEVELS:
                    drop("difficulty"); continue
                q = clean(r["problem_description"])
                if not MIN_CHARS <= len(q) <= MAX_CHARS:
                    drop("length"); continue
                if IMAGE.search(q):
                    drop("image reference"); continue
                starter = clean(r.get("starter_code"))
                if not starter:
                    drop("no starter code"); continue
                pool.append({"id": f"leetcode-{r['question_id']}-{r['task_id']}", "source": "leetcode",
                             "difficulty": r["difficulty"], "title": r["task_id"].replace("-", " ").title(),
                             "statement": q, "starter_code": starter, "io": "function",
                             "url": f"https://leetcode.com/problems/{r['task_id']}/", "origin": "leetcode",
                             "licence": LICENCE["leetcode"]})
    return pool, why


def dedup(pool):
    out, seen = [], set()
    for p in sorted(pool, key=lambda p: p["id"]):
        h = hashlib.sha256(p["statement"].encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append(p)
    return out


def main():
    paths = {n: download(n) for n in FILES}
    taco, taco_why = taco_pool(paths["taco_test.parquet"])
    lc, lc_why = leetcode_pool([paths["leetcode_train.jsonl"], paths["leetcode_test.jsonl"]])
    taco, lc = dedup(taco), dedup(lc)
    rng = random.Random(SEED)
    picked = rng.sample(taco, N_PER_SOURCE) + rng.sample(lc, N_PER_SOURCE)
    replaced = []
    for source, pool in (("taco", taco), ("leetcode", lc)):
        for i, p in enumerate(picked):
            reason = post_filter(p) if p["source"] == source else None
            if reason is None:
                continue
            taken = {q["id"] for q in picked}
            new = rng.choice([q for q in pool if q["id"] not in taken and post_filter(q) is None])
            picked[i] = new
            replaced.append({"dropped": p["id"], "reason": reason, "replacement": new["id"]})
    n_restored = 0
    for p in picked:
        fixed = restore_exponents(p["statement"])
        n_restored += fixed != p["statement"]
        p["statement"] = fixed
    out = HERE / "problems.jsonl"
    with open(out, "w") as f:
        for p in picked:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    def counts(ps, key):
        c = {}
        for p in ps:
            c[p[key]] = c.get(p[key], 0) + 1
        return dict(sorted(c.items()))

    meta = {"seed": SEED, "n_per_source": N_PER_SOURCE, "statement_chars": [MIN_CHARS, MAX_CHARS],
            "datasets": {k: {"repo": v[0], "revision": v[1], "path": v[2], "sha256": sha256(paths[k])}
                         for k, v in FILES.items()},
            "pool": {"taco": len(taco), "leetcode": len(lc)},
            "dropped": {"taco": taco_why, "leetcode": lc_why},
            "replaced_after_draw": replaced, "statements_with_restored_exponents": n_restored,
            "picked_difficulty": {"taco": counts(picked[:N_PER_SOURCE], "difficulty"),
                                  "leetcode": counts(picked[N_PER_SOURCE:], "difficulty")},
            "picked_io": {"taco": counts(picked[:N_PER_SOURCE], "io")},
            "picked_origin": {"taco": counts(picked[:N_PER_SOURCE], "origin")},
            "licences": LICENCE, "problems_sha256": sha256(out)}
    (HERE / "problems.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("pool", "replaced_after_draw", "statements_with_restored_exponents",
                                           "picked_difficulty", "picked_io", "picked_origin", "problems_sha256")},
                     indent=1))


if __name__ == "__main__":
    main()
