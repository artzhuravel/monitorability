#!/usr/bin/env bash
# Laptop side, step 1 (scaling/README.md): renders the evaluation rollouts, picks the scoring rules (configs.json),
# estimates the A100 scoring time and stages everything the pod needs, with a sha256 manifest, for launch.sh. Steps
# whose outputs are present and current are skipped; the environment variables and defaults are set below.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=${DATA:-$HOME/data/monitorability}
O=${O:-$DATA/probe-eval}
TAG=${TAG:-v1}
TRACES=${TRACES:-$DATA/rollouts-qwen3.8-27b/merged/traces.jsonl.zst}
SPLIT_DIR=${SPLIT_DIR:-$O/split-v2}
RENDER_V1=${RENDER_V1:-$O/render-v1}        # all rollouts, scored with the original probes (scores-v1)
SCORES_V1=${SCORES_V1:-$O/scores-v1}
SELECTION_REPORT=${SELECTION_REPORT:-$O/selection-v2/report.json}
PROBES_DIR=${PROBES_DIR:-$DATA/pod-a100-2026-10-24/probes}
RENDER_DIR=${RENDER_DIR:-$O/render-scaling-$TAG}
PREP=${PREP:-$O/scaling-prep-$TAG}          # configs.json, logs and the upload stage
STAGE=$PREP/stage
# Effective A100 TFLOP/s for the estimate. The RTX PRO 6000 run (pod-run-v1) did 3.10e18 plan FLOPs per GPU in
# 14,680 s (38.6M tokens at 2,630 tok/s): 211 TFLOP/s, ~42% of that card's ~500 dense BF16. The same fraction of the
# A100's 312 is 131; the A100 has about the same memory bandwidth for less compute (higher fraction), but runs the
# float32 torch gated-delta-rule path on 19.5-TFLOP/s CUDA cores: 150 central, 130-180 plausible.
A100_TFLOPS=${A100_TFLOPS:-150}
PE=${PE:-$ROOT/probe_eval/.venv/bin/python}
EXCL=(--exclude .venv --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache --exclude .claude
      --exclude '*.pyc' --exclude .DS_Store)  # as launch.sh's upload: the manifest lists only what reaches the pod
PRUNE=()  # the same names for find
for ((i = 1; i < ${#EXCL[@]}; i += 2)); do PRUNE+=(-o -name "${EXCL[i]}"); done

die() { echo "error: $*" >&2; exit 1; }
info() { echo "== $*"; }
if command -v sha256sum >/dev/null; then SHA=(sha256sum); else SHA=(shasum -a 256); fi
sha256() { "${SHA[@]}" "$@"; }

for f in "$TRACES" "$SPLIT_DIR/split.json" "$SPLIT_DIR/passages.jsonl" "$RENDER_V1/meta.json" "$SCORES_V1/meta.json" \
         "$SELECTION_REPORT" "$PROBES_DIR/probes.npy" "$PROBES_DIR/meta.json" "$ROOT/harvest/subsets.py" \
         "$ROOT/probe_eval/scaling.py" "$ROOT/scaling/pod/run.sh"; do
    [ -e "$f" ] || die "missing $f"
done
[ -x "$PE" ] || die "missing $PE (cd probe_eval && uv sync)"
mkdir -p "$PREP"

# --- 1. render the evaluation rollouts ----------------------------------------------------------------------------
IDS=$("$PE" -c "
import json, sys
s = json.load(open(sys.argv[1]))
print(','.join(t for b in s['benchmarks'].values() for t in b['evaluation']))" "$SPLIT_DIR/split.json")
render_current() {  # render_current DIR: prints why not, exit 1, if DIR is not this render
    "$PE" - "$1" "$TRACES" "$SPLIT_DIR" "$IDS" <<'EOF'
import hashlib, json, os, sys
d, traces, split, ids = sys.argv[1:]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
missing = [f for f in ("meta.json", "tokens.npy", "sequences.jsonl", "passages.jsonl") if not os.path.exists(f"{d}/{f}")]
if missing:
    sys.exit(print(f"missing {', '.join(missing)}") or 1)
m = json.load(open(f"{d}/meta.json"))
checks = {"traces": (m.get("traces"), traces), "traces_bytes": (m.get("traces_bytes"), os.path.getsize(traces)),
          "split passages": (m.get("split_passages_sha256"), sha(f"{split}/passages.jsonl")),
          "split.json": (m.get("split_json_sha256"), sha(f"{split}/split.json")),
          "trace ids": (sorted((m.get("only") or "").split(",")), sorted(ids.split(","))), "limit": (m.get("limit"), None)}
bad = [k for k, (have, want) in checks.items() if have != want]
if bad:
    sys.exit(print("differs in " + ", ".join(bad)) or 1)
print(f"{m['n_rollouts']} rollouts, {m['n_sequences']} sequences, {m['n_passages']} passages")
EOF
}
info "render $RENDER_DIR"
if why=$(render_current "$RENDER_DIR" 2>&1); then
    echo "  current: $why"
else
    [ -e "$RENDER_DIR" ] && echo "  stale ($why): rendering again (the old one -> $RENDER_DIR.stale)"
    rm -rf "$RENDER_DIR.tmp"
    "$PE" "$ROOT/probe_eval/render.py" "$TRACES" "$SPLIT_DIR" "$RENDER_DIR.tmp" --only "$IDS" > "$PREP/render.log" 2>&1 \
        || { tail -20 "$PREP/render.log"; die "render.py failed (log $PREP/render.log)"; }
    tail -1 "$PREP/render.log"
    if [ -e "$RENDER_DIR" ]; then rm -rf "$RENDER_DIR.stale"; mv "$RENDER_DIR" "$RENDER_DIR.stale"; fi
    mv "$RENDER_DIR.tmp" "$RENDER_DIR"
    why=$(render_current "$RENDER_DIR" 2>&1) || die "the new render does not check out: $why"
fi

# --- 2. scoring rules ---------------------------------------------------------------------------------------------
CONFIGS=$PREP/configs.json
code_stamp() { (cd "$ROOT/probe_eval" && sha256 scaling.py select_probe.py) | awk '{print $1}' | tr '\n' ' '; }
configs_current() {  # prints why not, exit 1, if configs.json is not from these inputs and this code
    [ -f "$CONFIGS" ] || { echo "missing"; return 1; }
    [ "$(cat "$CONFIGS.stamp" 2>/dev/null)" = "$(code_stamp)" ] || { echo "scaling.py or select_probe.py changed"; return 1; }
    "$PE" - "$CONFIGS" "$RENDER_V1" "$SCORES_V1" "$PROBES_DIR/meta.json" "$SPLIT_DIR" "$SELECTION_REPORT" <<'EOF'
import hashlib, json, sys
c, render, scores, probes_meta, split, report = sys.argv[1:]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
inp = json.load(open(c))["inputs"]
want = {"render": render, "scores": scores, "probes_meta": probes_meta, "split": split, "selection_report": report}
s = inp.get("sha256", {})
files = {"split_passages": f"{split}/passages.jsonl", "render_passages": f"{render}/passages.jsonl",
         "probes_meta": probes_meta, "selection_report": report,
         "probes_npy": probes_meta.rsplit("/", 1)[0] + "/probes.npy"}
bad = [k for k, v in want.items() if inp.get(k) != v] + [k for k, p in files.items() if s.get(k) != sha(p)]
if bad:
    sys.exit(print("differs in " + ", ".join(bad)) or 1)
r = json.load(open(c))
print(f"{len(r['rules'])} rules, {len(r.get('bases', []))} bases, layers {r.get('layers')}")
EOF
}
info "scoring rules $CONFIGS"
if why=$(configs_current 2>&1); then
    echo "  current: $why"
else
    echo "  ${why}: scaling.py configs (selection grid over $SCORES_V1; minutes)"
    rm -f "$CONFIGS.tmp"
    stamp=$(code_stamp)  # of the code that runs, not of what it may be edited into meanwhile
    "$PE" "$ROOT/probe_eval/scaling.py" configs --render "$RENDER_V1" --scores "$SCORES_V1" \
        --probes-meta "$PROBES_DIR/meta.json" --split "$SPLIT_DIR" --selection-report "$SELECTION_REPORT" \
        --out "$CONFIGS.tmp" > "$PREP/configs.log" 2>&1 \
        || { tail -20 "$PREP/configs.log"; die "scaling.py configs failed (log $PREP/configs.log)"; }
    # the same rules again (after an edit elsewhere in scaling.py): keep the old bytes, so the pod keeps its scores
    if [ -f "$CONFIGS" ] && "$PE" -c "
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
sys.exit(0 if {**a, 'seconds': 0} == {**b, 'seconds': 0} else 1)" "$CONFIGS" "$CONFIGS.tmp"; then
        echo "  the same as the existing configs.json apart from \"seconds\": kept"
        rm -f "$CONFIGS.tmp"
    else
        mv "$CONFIGS.tmp" "$CONFIGS"
    fi
    printf '%s' "$stamp" > "$CONFIGS.stamp"
    why=$(configs_current 2>&1) || die "the new configs.json does not check out: $why"
    echo "  $why"
fi

# --- 3. time estimate ---------------------------------------------------------------------------------------------
info "A100 scoring estimate at $A100_TFLOPS effective TFLOP/s (A100_TFLOPS)"
"$PE" "$ROOT/probe_eval/score.py" --render "$RENDER_DIR" --plan-shards 1 --plan-tflops "$A100_TFLOPS" > "$PREP/plan.txt" \
    || die "score.py --plan-shards failed"
sed 's/^/  /' "$PREP/plan.txt"
"$PE" - "$PREP/plan.txt" "$A100_TFLOPS" "$RENDER_DIR/meta.json" "$CONFIGS" <<'EOF'
import json, re, sys
plan, tf, render, configs = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
m = re.search(r"([\d.]+)M tokens, ([\d.e+]+) FLOPs", open(plan).read())
tok, flops = float(m.group(1)) * 1e6, float(m.group(2))
lo, hi = (flops / (t * 1e12) / 3600 for t in (180, 130))
h = flops / (tf * 1e12) / 3600
r = json.load(open(render))
n = r["n_passages"]
close = sum(v for k, v in r["passages_by_channel"].items() if k.endswith("/tool_calls"))
L = len(json.load(open(configs)).get("layers", [])) or 17
gb = lambda V: ((n + close) * L * V * 16 + n * L * V * 8) / 1e9
print(f"  scoring: ~{h:.1f} h ({tok / h / 3600:.0f} tok/s; {lo:.1f}-{hi:.1f} h at 180-130 TFLOP/s), plus setup + model"
      f" download ~0.5 h, extraction ~0.5 h, subsets/compact/analyze ~0.5 h")
print(f"  scores on the pod: ~{gb(1500):.0f} GB at 1,500 directions x {L} layers (pod disk check: 350 GB free)")
EOF

# --- 4. stage ---------------------------------------------------------------------------------------------------
info "stage $STAGE"
mkdir -p "$STAGE"
for d in harvest probe_eval scaling; do
    rsync -a --delete "${EXCL[@]}" "$ROOT/$d/" "$STAGE/$d/"
done
rsync -a --delete "${EXCL[@]}" "$RENDER_DIR/" "$STAGE/render-scaling/"
rsync -a --delete "${EXCL[@]}" "$SPLIT_DIR/" "$STAGE/split-v2/"
rsync -a --delete "${EXCL[@]}" "$PROBES_DIR/" "$STAGE/probes-orig/"
cp -p "$CONFIGS" "$STAGE/configs.json"
cp -p "$PREP/plan.txt" "$STAGE/plan.txt"
(cd "$STAGE" && find . \( "${PRUNE[@]:1}" \) -prune -o -type f ! -name 'inputs.sha256*' -print | sed 's|^\./||' | LC_ALL=C sort | tr '\n' '\0' | xargs -0 "${SHA[@]}") \
    > "$STAGE/inputs.sha256.tmp"
mv "$STAGE/inputs.sha256.tmp" "$STAGE/inputs.sha256"
echo "  $(wc -l < "$STAGE/inputs.sha256" | tr -d ' ') files, $(du -sh "$STAGE" | cut -f1); manifest $STAGE/inputs.sha256"
echo
echo "Ready. Next: scaling/launch.sh POD start   (POD: root@1.2.3.4, root@1.2.3.4:22022 or the provider's 'ssh ...')"
