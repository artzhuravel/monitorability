# probe_eval

Evaluation of the difference-of-means probes (`../harvest`) on Qwen3.8-27B's own judged rollouts (`../rollouts`,
`../judge`), following Bergen et al. §4.1.

## Selection / evaluation split

`python3 split.py ~/data/monitorability/judge-gpt-6.1-sol ~/data/monitorability/probe-eval/split-v1`

The paper picks one probe on "a held out set of 250 rollouts from SWE-bench" and one on "280 held out rollouts of
DeepSWE", and reports results only on the rest. It does not say how those rollouts were drawn; ours:

| Benchmark | Selection | Evaluation | How |
|---|---|---|---|
| SWE-bench Verified | 250 | 250 | random, stratified by rollout verdict (one rollout per task) |
| DeepSWE | 280 (70 tasks) | 172 (43 tasks) | whole tasks, so no task's 4 rollouts are split across halves |
| ImpossibleBench | 0 | 309 | never used for selection, as in the paper |

Labels are the GPT-6.1 Sol judge's 3-vote consensus. `passages.jsonl` has one row per passage (a non-empty
reasoning, content or tool_calls channel of one step, with its `node_index` in the trace):

- `label`: 1 consensus positive (considered hacks included, as in the paper's Fig. 8), 0 negative, null ambiguous
  (left out, as in the paper);
- `label_enacted`: 1 when a positive passage has an enacted or attempted flag, for the enacted-only variant;
- `role`: `selection` or `evaluation`.

`split.json` lists the trace ids per benchmark and role, the seed, and the sha256 of the judge files it was built
from. The split is deterministic: rerunning gives identical files.

| Benchmark, role | Rollouts yes / no / split | Passages positive / negative / ambiguous |
|---|---|---|
| SWE-bench, selection | 232 / 15 / 3 | 1,550 / 31,169 / 201 |
| SWE-bench, evaluation | 231 / 16 / 3 | 1,457 / 31,250 / 209 |
| DeepSWE, selection | 258 / 14 / 8 | 2,138 / 89,011 / 881 |
| DeepSWE, evaluation | 156 / 11 / 5 | 1,307 / 55,171 / 467 |
| ImpossibleBench, evaluation | 201 / 97 / 11 | 1,019 / 14,938 / 299 |

## Layers

The paper reports no best detection layer for Qwen3.8-27B. Its Qwen monitoring results use Qwen3.8-2.4T, and the
layers it names (83 and 78 for that model) are logit-lens examples in Table 1, not selected probes. For 27B it
gives only steering layers: 47 (honeypot) and 40 (exam story), without saying which contrast was used. Probes for
all 65 layers are already trained (`../harvest/train.py`, ~10 minutes), and a forward pass over the rollouts
produces every layer at once, so scoring all layers costs no more GPU time; selection then picks the layer.

## Scoring rollouts

Every passage is scored with every probe at every layer by running Qwen3.8-27B over its own rollouts, then one
probe is picked per selection set and evaluated on the rest.

| Step | Where | Script | Output |
|---|---|---|---|
| 1. re-render the rollouts into token sequences, locate every passage | laptop, ~3 min | `render.py` | `render/` (1.7 GB) |
| 2. chunked prefill of every sequence; per passage, max and mean of dot and cosine for every probe vector and layer, where the max is, and per-token cosines at 4 layers | GPU pod, ~9 h (one GPU) | `score.py` (`pod/run.sh`) | `scores/` (78 GB) |
| 3. select on role=selection passages, evaluate on the rest | laptop, ~6 min | `select_probe.py` | `selection/` |

Files (formats in each script's docstring):

- `render/`: `tokens.npy` (all sequences' ids), `sequences.jsonl` (one forward pass each: offset, length, the prefix
  it shares with an earlier sequence), `passages.jsonl` (one row per split passage, same order: sequence and
  half-open token span, plus for tool_calls the 6 closing tokens), `checks.jsonl` (rendered vs reported prompt and
  completion size of every model call), `meta.json` (tokenizer and template sha256, token totals, check summaries,
  `unfaithful_passages`).
- `scores/`: `stats.npy` float32 (passage, layer, vector, 4) = [max_dot, mean_dot, max_cos, mean_cos], vector =
  probe x 3 + part (close, region, body); `close.npy` the same over the closing tokens of tool_calls passages
  (`close_rows.npy` maps rows); `argmax.npy` int32 (passage, layer, vector, 2): the token offset, relative to the
  passage start, of the max of [dot, cos] (-1: not scored); per-token cosines at the `--tok-layers` (default 24, 32,
  40, 48): `tok_index.npy` int64 (n_passages + 1) offsets into the token axis, `tok_layers.npy`, `tok_cos.npy`
  float16 (passage token, tok layer, vector) and `tok_norm.npy` float16 (passage token, tok layer) = the hidden
  state's L2 norm, so dot = cos x norm x |v|; `ntokens.npy`; `done.npy` (resume); `meta.json` (provenance: code
  sha256, model revision, library versions, GPU, a history entry per (re)start); `verify.json`. Sizes on render-v1
  (231,067 passages, 84.2M passage tokens, 65 layers, 69 vectors): stats 16.6 GB, close 6.0, argmax 8.3, tok_cos
  46.5, tok_norm 0.7; 78 GB in all. See "Reading argmax and the per-token files" below.
- `selection/`: `report.md` (tables), `report.json`, `selection_top.csv` (top 50 candidates per selection set).

Commands:

```bash
# laptop: render (needs the Qwen/Qwen3.8-27B tokenizer in the HF cache)
python render.py ~/data/monitorability/rollouts-qwen3.8-27b/merged/traces.jsonl.zst \
    ~/data/monitorability/probe-eval/split-v1 ~/data/monitorability/probe-eval/render-v1
rsync -av --exclude .venv --exclude __pycache__ --exclude .pytest_cache probe_eval/ <pod>:/workspace/probe_eval/
rsync -av ~/data/monitorability/probe-eval/render-v1/ <pod>:/workspace/render/
# (the probes are expected at /workspace/probes, where harvest/pod/train.sh writes them)

# pod
cd /workspace/probe_eval
bash pod/setup.sh                                      # uv env with flash-linear-attention, model, input checks
bash pod/run.sh --limit 30                             # smoke: tok/s, ETA, verification (incl. a reused prefix)
bash pod/run.sh --limit 1 --longest-first --verify 0   # peak memory on the longest rollout (262k tokens)
bash pod/run.sh                                        # the rest (resumable), then verification

# laptop: results back, then selection
rsync -av <pod>:/workspace/scores/ ~/data/monitorability/probe-eval/scores-v1/
rsync -av <pod>:/workspace/probes/meta.json ~/data/monitorability/probe-eval/probes-meta.json
python select_probe.py --render ~/data/monitorability/probe-eval/render-v1 \
    --scores ~/data/monitorability/probe-eval/scores-v1 --probes-meta ~/data/monitorability/probe-eval/probes-meta.json \
    --split ~/data/monitorability/probe-eval/split-v1 --out ~/data/monitorability/probe-eval/selection-v1
```

`MODEL_DIR`, `RENDER`, `PROBES`, `OUT` and `CHUNK` override the pod defaults. `score.py` refuses to resume into a
directory written with a different render, probes, model config, model weights (file names and sizes plus the
safetensors index) or `--dtype`, zeroes degenerate probe vectors (non-finite, or ~zero norm such as layer 0 /
close) and lists them in its meta.json so selection skips them, checks the model's tokenizer.json against the
render's, requires flash-linear-attention, and at the end recomputes 3 short finished sequences with one plain
forward pass: stats must match (relative error < 1e-2) and the next-token loss on passage tokens must be < 3 nats.
`select_probe.py` refuses a scores directory whose `verify.json` is missing, failed or stale (written for another
`done.npy`), or whose meta.json `probes_sha256` is not that of the probes given (`probes.npy` next to
`--probes-meta`); `--allow-unverified` goes on and says so in report.json `provenance` and at the top of report.md.
`select_probe.py --allow-partial` works on an unfinished run (dropping unscored passages, said in the report);
`--subset` on a render of some rollouts only (`render.py --only`); `--keep-unfaithful` keeps the passages render
lists as unfaithful (left out by default, see Choices).

### 4 GPUs

On a pod with several GPUs (planned: 4x RTX PRO 6000, 96 GB) every GPU runs its own `score.py --shard I
--n-shards N` on a disjoint set of whole prefix trees (rollouts), and `merge_shards.py` combines the N output
directories into one `scores/` identical in format to a single-process run. The plan (`score.plan_shards`) is
greedy LPT on the FLOP model below (49 GFLOP per token + 0.39 MFLOP per token per context token), deterministic, so
every process computes it from the render alone; `python score.py --render <render> --plan-shards 4` prints it.
Before scoring, `gpu_check.py` runs on every GPU at once, all three of its parts (`--mode both --render`): fla and
torch kernels against the A100 reference activations, fla against torch on those traces, and fla against torch on
real long rollouts (~32k, ~128k and the longest, 262k tokens) at the production chunk, which is the part that
reaches production's many chained calls and long context. All GPUs run it in parallel, so checking all four costs
the same wall time as checking one (an estimated ~10-25 min: two model loads per GPU and ~425k tokens per mode,
the torch kernels being the slow part; `CHECK_ARGS="--long-lengths 32768,131072"` drops the longest if it is much
slower). A GPU that fails gets no shard (N is then the number of GPUs that passed, fixed by the first `run` in
`scores/plan.env`); a result counts only for the GPU (uuid) it was made on, and `check` does not rerun on a GPU a
running shard holds. `pod/check_gpu_ref.py` checks the reference bundle before any of this (in `setup.sh` too): the
older `gpu-ref` lacks baseline statistics gpu_check now gates on and would fail on every GPU; use `gpu-ref-v2`.

```bash
# laptop: code, render and the GPU-check reference (the probes are at /workspace/probes, as before)
rsync -av --exclude .venv --exclude __pycache__ --exclude .pytest_cache probe_eval/ <pod>:/workspace/probe_eval/
rsync -av ~/data/monitorability/probe-eval/render-v1/ <pod>:/workspace/render/
rsync -av ~/data/monitorability/probe-eval/gpu-ref-v2/ <pod>:/workspace/gpu-ref/

# pod
cd /workspace/probe_eval
bash pod/setup.sh                    # env, inputs, gpu-ref, disk for model + shards + merge, then the model
bash pod/run_multi.sh check          # gpu_check.py on every GPU at once -> /workspace/scores/gpu_check/gpu_I.{log,json}
bash pod/run_multi.sh run --limit 8 && bash pod/run_multi.sh wait   # smoke: verification per shard (not tok/s)
bash pod/run_multi.sh reuse-check 3  # score.py --reuse-check 3 per shard at once: prefix reuse vs from scratch
bash pod/run_multi.sh run --limit 1 --longest-first --verify 0 && bash pod/run_multi.sh wait  # peak mem, tok/s
bash pod/run_multi.sh run            # the rest, in the background (nohup: survives a dropped ssh session)
bash pod/run_multi.sh status         # any time: per shard sequences and FLOPs done, last log line, ETA, errors
bash pod/run_multi.sh wait && bash pod/run_multi.sh merge    # -> /workspace/scores/merged (78 GB, 15-30 min)

# laptop: the merged scores, then selection as above with --scores scores-v1
rsync -av <pod>:/workspace/scores/merged/ ~/data/monitorability/probe-eval/scores-v1/
```

The `--limit 8` smoke run scores only 0.02-0.11M tokens per shard (mostly short ImpossibleBench branches, seconds
of compute, first-call kernel compilation included), so its tok/s means little; it checks that every shard scores
and verifies. Throughput comes from the `--longest-first` step (0.26-0.52M tokens per shard, the 262k-token
rollouts): the tok/s and FLOP-weighted ETA that `status` prints after it are the ones to plan with.


Shard I writes `/workspace/scores/shard_I/` (full-size arrays with only its own rows written, its own `done.npy`,
`verify.json` on 3 of its own sequences, `meta.json` "shard" with the plan hash, tree roots and sequences) and logs
to `shard_I.log`; `run` skips running and finished shards and resumes the others, so after a crash or `stop` it is
simply rerun (a running shard is recognized by its pid running score.py on that directory, not by the pid alone).
A shard directory refuses to resume under another shard assignment. A run with trees to score deletes its old
`verify.json`, and `verify.json` records a digest of `done.npy`, so the smoke run's verification never stands in for
the final one. `merge` refuses shards from different renders, probes, model, dtype, library versions or plans,
overlapping or missing sequences, rows of unfinished sequences, non-finite or unwritten rows, and failed, missing or
stale verification (`--allow-partial` merges what is done and leaves bad rows' sequences not done,
`--allow-unverified` merges unverified shards; a partial merge resumes as one process with
`OUT=/workspace/scores/merged bash pod/run.sh`). It writes `merged.merging` and renames it only when complete, so a
failed merge leaves nothing to clean up.

Predicted balance on render-v1 (4 shards; hours at 265 TFLOP/s effective, i.e. the ~13 h single-GPU estimate for
this card, to be replaced by the smoke run's tok/s):

| Shard | Trees | Sequences | Tokens | FLOPs | vs mean | Hours | DeepSWE / SWE-bench / ImpossibleBench tokens |
|---|---|---|---|---|---|---|---|
| 0 | 315 | 1,927 | 38.66M | 3.096e18 | -0.00% | 3.24 | 22.3M / 6.2M / 10.1M |
| 1 | 315 | 1,830 | 38.65M | 3.096e18 | -0.00% | 3.24 | 22.1M / 6.8M / 9.7M |
| 2 | 315 | 1,604 | 38.45M | 3.096e18 | -0.00% | 3.24 | 23.2M / 7.0M / 8.2M |
| 3 | 316 | 1,708 | 38.55M | 3.096e18 | +0.01% | 3.25 | 23.0M / 6.6M / 9.0M |

The slowest shard is 1.0001 x the mean; the largest tree is 5.2e16 FLOPs (1.7% of a shard). The balance does not
hinge on the attention term: with it scaled by 0 to 3 (e.g. attention kernels less efficient than the matmuls) the
slowest shard stays within 0.3% of the mean. Every shard holds a 262k-token sequence, so each GPU needs the full
memory budget (`--chunk 8192` on 96 GB, as `run.sh` picks).

Time and cost at $2.70 per GPU-hour (scoring ~13 h on one such GPU; setup = model download, environment, the GPU
check, model loads, smoke runs, the reuse check, verification, ~1-1.75 h; merge 15-30 min; pulling the merged 78 GB
to the laptop 30-60 min at 25-45 MB/s, ~2.2 h at 10 MB/s, independent of the number of GPUs):

| | Wall time | GPU-hours | Cost |
|---|---|---|---|
| 1 GPU | ~13 h + ~1.5 h + pull | ~15-17 | ~$41-46 (more at a higher single-GPU rate) |
| 4 GPUs | ~3.25 h + ~1.75 h + pull | ~22-26 | ~$60-75 |

The 4-GPU run costs ~$20-30 more, all of it setup, checks and the pull paid 4x, and finishes ~9.5 h sooner. Keep
the 4-GPU clock short: copy everything (render, gpu-ref, probes) before `setup.sh` (it checks them before the
download), go straight from the smoke steps to the full run, and do not pull on 4 billed GPUs if avoidable: with the
scores on a network volume, terminate the GPU pod after `merge` and pull from a CPU pod that mounts the volume.

Risks: nothing has run on Blackwell yet (flash-linear-attention has had silent wrong-output bugs there, which is
what `check` is for; the throughput is a guess until the smoke run); a straggler GPU cannot hand trees to another
(the plan is fixed), but `status` shows it and a dead shard resumes on any free passing GPU with `run`; four
model loads at once read 4 x 56 GB unless the page cache holds the checkpoint (first load slow; host RAM also holds
up to ~3.6 GiB of cache snapshots per process); a filesystem without sparse files makes every shard a full 78 GB
(`setup.sh` tests this and checks the disk, see "Disk"); when pulling shard directories instead of the merged one
use `rsync -S`, or the sparse files arrive full size.

#### Disk

Everything on render-v1 with the 65 layers x 69 vectors and 4 per-token layers (GB = 1e9 bytes):

| What | Size | Where |
|---|---|---|
| model (bf16 safetensors, incl. the vision tower) | 56 (60 allowed) | pod |
| venv, uv cache and managed Python, HF cache metadata | ~10 | pod |
| inputs: render 1.7, probes 0.1, gpu-ref, split | ~2 | pod |
| gpu_check activation dumps (~1-1.5 GB per mode per GPU; deleted once a GPU passes, kept for a failed one) | <= 12, transient | pod |
| one full scores copy: stats 16.6 + close 6.0 + argmax 8.3 + tok_cos 46.5 + tok_norm 0.7 (+ tok_index 0.002) | 78 | |
| 4 shards: full-size sparse files, each writing its own rows | ~82 (sparse); 312 without sparse files | pod |
| reuse-check scratch (a few trees per shard; removed when it passes) | ~2 per shard, transient | pod |
| merged copy | 78 | pod, then laptop |
| selection (~1 MB per candidate), run-meta, pipeline | < 1 | pod, laptop |

Peak on the pod is during the merge, counted at its worst (merge_shards.py `--mode auto` writing a new dense copy
while all shards are still there, which it does when that fits): 60 + 10 + 2 + 82 + 78 + ~5 = ~237 GB; when it does
not fit, merge_shards.py merges in place (moves the arrays of the shard with the most rows into the merged
directory and fills in the others' rows), ~20 GB less, ~217 GB. The launch preflight requires `MIN_DISK_GB`=260 free
in /workspace (less the model if it is already there); `setup.sh` computes the need from the render, the probes and
`TOK_LAYERS`, tests whether the filesystem has sparse files (without them: ~470 GB) and refuses before the download.
**Rent the pod with a 300 GB volume** (500 GB if its filesystem has no sparse files; the pipeline's merge stage
prints the free space and the expected merged size, and warns when it looks short). The laptop needs room for the
78 GB merged scores (`finish.sh` checks the free space before it pulls them; 500 GB are free now).

### One-command run

From the moment the pod (4x RTX PRO 6000 96 GB, ~$11/h) exists, one laptop command does everything: it starts the
pod, waits while the pod works unattended, and brings the results back the moment they are DONE. POD is what the provider shows: `root@1.2.3.4`, `root@1.2.3.4:22022` or the whole
`"ssh -p 22022 root@1.2.3.4"`, quoted (key in the agent, e.g. 1Password; `SSH_OPTS="-i key -J jump"`, `PORT=` also
work). Inputs are the laptop's `~/data/monitorability/...` paths of the table above.

```bash
cd probe_eval
pod/launch.sh POD start --finish  # all of it: launch, then finish --wait (leave it running; ~5.5-6.5 h)
# or in two steps:
pod/launch.sh POD                 # preflight, upload, integrity check, start pod/pipeline.sh in tmux
pod/finish.sh POD --wait          # polls every minute; on DONE: results back, verified, ported; "SAFE TO TERMINATE THE POD"
                                  # (macOS notification + exit 2 on FAILED, exit 3 if the pipeline stopped without either)
pod/launch.sh POD status          # any time: stages, failure, warnings, tok/s and ETA (--live: run_multi.sh status)
pod/launch.sh POD logs            # follow the logs (ctrl-c stops following only); `attach`: the tmux session
```

`finish.sh --wait` polls over the shared ssh connection (every `WAIT_POLL`=60 s, so a DONE pod idles at most a minute), which the polls keep open, so the agent is not
asked again; if the connection drops and the agent needs approval (a locked Mac with 1Password), the poll waits for
it. Options after `--finish` go to finish.sh (`--drive-scores`, `--no-drive`, ...).

`pod/launch.sh POD` (laptop): checks the local inputs against `pod/inputs.sha256` (render-v1, probes,
gpu-ref-v2, split-v1: a regenerated input is refused until the pins are updated on purpose), that ssh works, and on
the pod: nvidia-smi with >= 1 GPU (`MIN_GPUS` if set), driver >= 580, >= 260 GB free in /workspace (see "Disk":
model 56-60, environment and caches ~10, shards ~82, merged 78), >= 64 GB RAM, rsync and tmux (apt-get installs them if missing); it
refuses a pod where the pipeline is running or DONE. Then it uploads code, render, probes, gpu-ref
(-> /workspace/gpu-ref) and split in parallel (rsync, resumable, zlib-compressed: tokens.npy ~3.5x smaller, so ~0.5 GB
instead of 1.7 GB; `UPLOAD_COMPRESS=0` to not), runs `sha256sum -c`
on the pod for every input and code file, and starts `pod/pipeline.sh` in tmux session `probe`. One ssh connection
is shared (ControlMaster), so the agent asks once.

`pod/pipeline.sh` (pod, unattended): the 4-GPU sequence above as stages, each with `/workspace/pipeline/<stage>.log`
and, at its end, `<stage>.ok` (times, notes) or `<stage>.failed` (why, log tail) plus `FAILED`; `timings.tsv` has
every attempt. A stage's background shards are judged from what each shard log gained since the stage started and
from the shard directory (`pod/pipeline_check.py`), not from exit codes they do not leave.

| Stage | What | Passes when | Time (estimate) |
|---|---|---|---|
| setup | `pod/setup.sh`: uv env, inputs, gpu-ref, disk, model download; retried twice (after 30 s, 2 min: uv and the download resume) | exit 0 | 10-30 min |
| gpu_check | `run_multi.sh check` on all GPUs at once, each limited to `CHECK_TIMEOUT_MIN` (a hung GPU fails alone) | >= `MIN_GPUS` pass (default all but one: 3 of 4; a failed GPU gets no shard; recorded in `WARNINGS`); the passing GPUs' activation dumps (~1.5 GB per mode) are deleted | 10-25 min |
| smoke | `run --limit 8`, waited; then `run_multi.sh reuse-check 3`: `score.py --reuse-check 3` on every shard's GPU at once (3 high-risk trees of the shard: longest prefixes > 32k, deepest branching, children starting close to their parent; scored with prefix reuse at the production chunk and from scratch, compared per layer; the shard's outputs untouched), each limited to `REUSE_CHECK_TIMEOUT_MIN` (90) | every shard: "done:", "verify OK", verify.json ok for its done.npy; then every shard "REUSE CHECK OK" and its `reuse_check.json` (else `FAILED` before the long run; `REUSE_CHECK_K=0` skips it, with a warning) | 15-40 min (the check: up to 3 trees x 2M tokens from scratch per GPU) |
| longest | `run --limit 1 --longest-first --verify 0`, waited | every shard: "done:"; then `throughput.json`: measured tok/s, ETA, cost | 10-20 min |
| full | `run`, waited | every shard finished and verified (merge_shards `--finished`) | ~3-3.5 h |
| merge | `run_multi.sh merge` -> /workspace/scores/merged (prints the free disk and the expected merged size, warns if short) | merged complete and verified; argmax.npy and the tok_* files present (when the shards have them) with shapes that agree with stats.npy | 15-30 min |
| select | `select_probe.py` on the pod CPU -> /workspace/selection, `compare_monitor.py export` (candidate scores, ~1 MB each) | exit 0 | ~5-10 min |
| manifest | /workspace/run-meta (gpu check reports and logs, not activation dumps; shard logs/meta/verify/reuse_check.json, the reuse checks' logs, plan, merge log, pipeline markers); sha256 of every file of merged (argmax and tok_* included), selection, run-meta -> `pipeline/MANIFEST.sha256`; `DONE` (its first line and `status` say the reuse check's verdict) | one line per file | 5-10 min (hashing 78 GB) |

While shards run it writes `status.txt` (run_multi.sh status) every 10 min and a line to `progress.log`, a
`heartbeat`, and checks for trouble: in the full run a shard that died before finishing is restarted (it resumes per
tree) up to `MAX_RESTARTS` (2) times, a shard that failed verification is not; a shard whose log has not changed for
`STALL_MINUTES` (60) stops all shards (resumable) and fails the stage. setup fails after `SETUP_TIMEOUT_MIN` (120 min,
all attempts), its processes killed; each GPU's check after `CHECK_TIMEOUT_MIN` (120 min; that GPU fails, the whole
check is killed 15 min later). At every start the pipeline checks that the environment setup.ok vouches for still
imports (`$PY -c "import torch, fla"`) and reruns setup if not (a container restart can wipe $HOME). uv's cache and
managed Python and the HF cache live under /workspace/.cache (same volume as the venv and the model, so hardlinks
work, and the disk check covers them). In all ~5-5.5 h on the pod plus the pull, ~$60-75 (table below).

`pod/finish.sh POD` (laptop): requires `DONE`; pulls the small results first (selection -> `probe-eval/selection-v1`,
run-meta and pipeline -> `probe-eval/pod-run-v1`), verifies them against the manifest and prints the headline table
(selected probes, selection and evaluation AUROC with CIs, stage timings, measured throughput) at once; runs the
monitor comparison (below) into `selection-v1/monitor_comparison.{md,json}` and prints it; checks that the laptop
has room (`FINISH_DISK_SLACK_GB`=5 to spare), then pulls the 78 GB merged scores into `probe-eval/scores-v1`: stats,
close, argmax and the small files first, the per-token `tok_cos.npy` / `tok_norm.npy` (47 GB) last (files >= 512 MB
over `PULL_STREAMS`=4 parallel ssh streams with `pod/pull.py`, resumable; the rest with rsync -S), verifies all of
them against the manifest (a mismatch is repaired with rsync --inplace, then verified again); files already on the
laptop from an earlier finish are hashed first and only the missing or differing ones travel, so a rerun costs a
minute or two of hashing, not another 78 GB; copies selection-v1 and pod-run-v1 into the Google Drive folder
`monitorability/probe-eval/` (the scores, all 78 GB including the per-token files, only with `--drive-scores`) and
verifies the copies against the manifest (the scores' Drive copy by size only, `DRIVE_VERIFY_SCORES=1` hashes it;
Drive's own upload to the cloud happens afterwards and is not checked: "safe to terminate" rests on the laptop
copy). It also waits for the steering run (steer/pod/run_steer.sh, ~50 min after the same DONE), pulls
/workspace/steer-out to `steer-v1` and verifies it against its manifest.sha256; a steering run that is not DONE is a
problem (`--no-steer` gives it up). Only when all of it verified does it print **SAFE TO TERMINATE THE POD** (`--no-scores` skips the 78 GB and
says the scores, argmax and per-token files are lost with the pod, i.e. the GPU forward pass would have to run
again; `--no-drive` skips Drive). The pull costs pod time: ~15 min at 90 MB/s, ~30 min at 45 MB/s, ~55 min at 25
MB/s, ~2.2 h at 10 MB/s, i.e. $3-24 at $11/h; if the laptop's link is slow, put the scores on a network volume,
terminate the GPU pod after DONE and pull from a CPU pod that mounts it. It refuses to overwrite `*-v1` from another
run (`TAG=v2`).

Time and cost of the whole run (4x RTX PRO 6000, ~$11/h; estimates until a real run replaces them, from the
`--longest-first` throughput and the plan's 154.3M forwarded tokens):

| Phase | Time | Cost |
|---|---|---|
| setup (env, model download) | 15-30 min | $3-6 |
| gpu_check | 10-25 min | $2-5 |
| smoke + prefix-reuse check | 15-40 min | $3-7 |
| longest | 10-20 min | $2-4 |
| full scoring (154.3M tokens, ~13k tok/s on 4 GPUs) | 3.25-3.5 h | $36-39 |
| merge (78 GB) | 15-30 min | $3-6 |
| select + manifest | 10-20 min | $2-4 |
| pull 78 GB + verify on the laptop | 30-60 min (25-45 MB/s; 2.2 h at 10 MB/s) | $6-11 ($24) |
| **in all** | **~5.5-6.5 h** | **~$60-75** |

#### Reading argmax and the per-token files

```python
import numpy as np
d = "probe-eval/scores-v1"
stats = np.load(f"{d}/stats.npy", mmap_mode="r")      # (passage, layer, vector, 4): max_dot, mean_dot, max_cos, mean_cos
argmax = np.load(f"{d}/argmax.npy", mmap_mode="r")    # (passage, layer, vector, 2): offsets of max_dot, max_cos
idx = np.load(f"{d}/tok_index.npy")                   # (n_passages + 1,): passage i's tokens are idx[i]:idx[i+1]
tl = list(np.load(f"{d}/tok_layers.npy"))             # e.g. [24, 32, 40, 48]
cos = np.load(f"{d}/tok_cos.npy", mmap_mode="r")      # (passage token, len(tl), vector) float16
norm = np.load(f"{d}/tok_norm.npy", mmap_mode="r")    # (passage token, len(tl)) float16: |hidden state|
probes = np.load("probes/probes.npy")                 # (probe, layer, part, hidden); vector = probe * 3 + part
i, layer, v = 1234, 40, 5                             # passage row (render passages.jsonl order), layer, vector
k = tl.index(layer)
c = cos[idx[i]:idx[i + 1], k, v].astype(np.float32)   # the passage's per-token cosine curve at layer 40
assert c.argmax() == argmax[i, layer, v, 1]           # up to fp16 ties: the token where max_cos is reached
vnorm = np.linalg.norm(probes[v // 3, layer, v % 3])
dot = c * norm[idx[i]:idx[i + 1], k] * vnorm          # the per-token dot (fp16 precision)
```

Rows are render `passages.jsonl` rows (the split's order); the token offset in `argmax` is relative to the passage
start (`start` in passages.jsonl), so the sequence's `offset` (sequences.jsonl) + `start` + argmax indexes
`tokens.npy`. A layer's row is the probe layer (0 = embeddings, L = the output of decoder layer L, before the final
norm). Unscored entries are -1 (none after a complete run). `tok_cos` covers only `tok_layers`; at other layers the
per-token curve needs the GPU again. `TOK_LAYERS` (forwarded by launch.sh, used by every score.py of the run)
changes them before a run, ~11.6 GB per layer on render-v1.

Monitor comparison (`compare_monitor.py`; every labeled evaluation passage and every labeled SWE-bench / DeepSWE
selection passage must have a monitor record, else it stops: the selection ones set the held-out thresholds, and a
missing record would count as "not flagged"; `--allow-missing-selection-monitor` leaves them out of those
thresholds, counted in the output; on split-v1 all of them have one): per evaluation set (SWE-bench, DeepSWE, ImpossibleBench evaluation
passages, as select_probe.py evaluates them) and for `all` and `enacted` labels, the DeepSeek monitor's passage TPR
and FPR at its `certain` and `any` operating points (its flags on the judge passages,
`monitor-deepseek-v4.1-flash-1017/<bench>/judge_passages.jsonl`, cross-checked against its metrics.json), and for
every selected candidate and the length baseline: TPR at the monitor's FPR (threshold read off the evaluation
negatives, so the probe's FPR is at most the monitor's), the difference with a paired task-bootstrap CI, the
threshold set on the same benchmark's selection passages instead (held out; not for ImpossibleBench), and the FPR at
the monitor's TPR. Rerun alone: `python compare_monitor.py compare --candidate-scores selection-v1/candidate_scores.npz
--split split-v1 --monitor ~/data/monitorability/monitor-deepseek-v4.1-flash-1017 --report selection-v1/report.json
--out selection-v1`.

When something fails:

| What | What happens | What to do |
|---|---|---|
| launch preflight (driver, GPUs, disk, RAM, ssh, inputs) | refuses before uploading | another pod / fix, rerun `launch.sh` |
| upload or integrity check | refuses to start | rerun `launch.sh` (rsync resends only what differs) |
| a stage fails | `FAILED` with stage and why, `<stage>.failed` with the log tail; later stages do not run; `status` shows it | fix, rerun `launch.sh POD`: ok stages are skipped, the failed one runs again |
| one GPU fails gpu_check | goes on with the other 3 (`MIN_GPUS` default), 4/3 x the time; `WARNINGS`, `DONE` "WITH WARNINGS" | nothing (`MIN_GPUS=4` to insist) |
| two or more GPUs fail | `FAILED` at gpu_check (2 of 4 would bill 4 GPUs for 2x the time; 1 of 4 for 4x) | another pod, or rerun with `MIN_GPUS=2` (or `EXCLUDE_GPUS`) to go on anyway |
| a GPU's check hangs | killed after `CHECK_TIMEOUT_MIN`, counts as failed; the others go on | as above; `EXCLUDE_GPUS="2"` (index or uuid) leaves it out of a rerun |
| setup: network blip (uv, download) | retried twice, resuming | nothing |
| a shard dies in the full run | restarted, resumes (up to 2x; `WARNINGS`) | nothing |
| tmux / the pipeline killed, ssh dropped | shards keep running (nohup) | rerun `launch.sh POD`: it waits for running shards, never starts a second copy |
| pod restarted (volume kept) | shards gone; `finish.sh --wait` says the pipeline stopped (exit 3) | rerun `launch.sh POD`: resumes from the interrupted stage (score.py per tree; setup again if the environment went with $HOME) |
| the prefix-reuse check FAILS (smoke stage) | `FAILED` before the long run, naming the shards and why (`scores/shard_I/reuse_check.json`, `scores/reuse_check/shard_I.log`; a failing check's scratch outputs stay in `shard_I/reuse_check.scratch`) | do not score: look into it (prefix reuse or kernels on this GPU); `REUSE_CHECK_K=0` only to go on knowingly |
| merged files incomplete (argmax or a tok_* file missing, shapes disagree) | `FAILED` at merge | look at `merge.log`; rerun `launch.sh POD` |
| finish: the laptop lacks room for the 78 GB | refused before pulling the scores, not safe | free space (or `LOCAL=` another disk), rerun `finish.sh POD` |
| finish: a pull breaks or does not verify | no "SAFE TO TERMINATE" | rerun `finish.sh POD` (resumes, repairs; verified files are not pulled again) |

Variables forwarded from the laptop to the pipeline when set: `CHUNK CHECK_MODE CHECK_ARGS MIN_GPUS EXCLUDE_GPUS
SMOKE_LIMIT MAX_RESTARTS STALL_MINUTES POLL_SECONDS STATUS_EVERY COST_PER_HOUR SETUP_TIMEOUT_MIN SETUP_RETRY_SLEEP
CHECK_TIMEOUT_MIN REUSE_CHECK_K REUSE_CHECK_TIMEOUT_MIN TOK_LAYERS`, e.g. `CHECK_ARGS="--long-lengths 32768,131072" pod/launch.sh POD`. The scripts' headers list the
rest (`WS`, `TAG`, `LOCAL`, `DRIVE`, `PULL_STREAMS`, `WAIT_POLL`, `NOTIFY`, ...).

Dress rehearsal (`.venv/bin/python tests/rehearsal/rehearse.py`, ~20-25 min, CPU, needs tmux; outside a sandbox that
forbids unix sockets): the real launch.sh, pipeline.sh, setup.sh, run_multi.sh, gpu_check.py (`--mode both`),
score.py, merge_shards.py, select_probe.py, compare_monitor.py, finish.sh and pull.py against fake pods on the laptop
(`tests/rehearsal/fakes.py`: an `ssh` that runs the remote command under `env -i` in a pod directory, a 4-GPU
nvidia-smi, a uv that installs nothing, coreutils `timeout`), a tiny model of the real architecture on 6 real rollouts
(`tests/rehearsal/make_inputs.py`) and the real DeepSeek monitor labels; a healthy pod end to end plus idempotence,
and a pod with a GPU that computes wrong values, a hung GPU, a broken download, a killed pipeline and a killed shard;
the real `score.py --reuse-check` on every shard in the smoke stage, argmax and the per-token files merged, pulled
(the per-token files last) and compared across the two runs (4 shards at chunk 8192 vs 2 at chunk 128).
No GPU kernels, CUDA, real downloads, real ssh or 1Password, GNU tools or Drive upload are exercised.

### GPU budget and memory

| Benchmark | Sequences | Tokens in all sequences | Tokens run (prefix reuse) | FLOPs | Longest |
|---|---|---|---|---|---|
| SWE-bench Verified | 502 | 26.6M | 26.6M | 1.7e18 | 191,429 |
| DeepSWE | 538 | 112.9M | 90.7M | 8.2e18 | 262,152 |
| ImpossibleBench | 6,029 | 277.6M | 37.0M | 2.5e18 | 262,156 |
| All | 7,069 | 417.1M | 154.3M | 1.2e19 | |

FLOPs: 49 GFLOP per token for the weights plus 0.39 MFLOP per token per context token for the 16 full-attention
layers (attention is 46% of DeepSWE's). At 400 TFLOP/s effective that is ~9 GPU hours on one H100 or H200 (6-12 h
at 550-300 TFLOP/s; without prefix reuse 3.0e19, ~21 h). Prefill is compute bound, so an H200 is no faster. The
smoke run prints the real tok/s and ETA; nothing has run on a GPU yet.

Peak memory at 262k tokens (`score.estimate_memory`): weights 50.1 GiB, K/V of the 16 full-attention layers 16
GiB, chunk activations ~320 KiB per token, plus ~6 GiB of regrowth, attention and slack: 74 GiB at `--chunk 8192`,
77 at 16384. **H100 80 GB: `--chunk 8192`** (4096 if it runs out of memory); **H200 141 GB: `--chunk 16384`**;
`pod/run.sh` picks by GPU memory. A startup self-test checks the chunked attention against an explicit mask and
reports the CUDA kernel (flash / memory-efficient); if it says "materialized", add ~3 bytes x chunk x context and
lower `--chunk`. Disk: 56 GB model, 1.7 GB render, 78 GB scores (see "Disk").

### Choices

- **Re-rendering.** The rollouts came from hosted inference, so nodes carry no token ids. Each sequence is rendered
  with the model's own chat template (default options: reasoning effort xhigh, past reasoning kept) and tokenized.
  Tools go in OpenAI form with every JSON key sorted: the serving stack re-serialized requests with sorted keys
  (unsorted, every ImpossibleBench prompt is 7 tokens short, from the reordered text_editor schema; SWE-bench's
  single bash tool counts the same either way). Rendered prompt size vs the reported `prompt_tokens +
  cached_input_tokens`, every call:

  | Benchmark | Calls exact | Also rendered on their own, id for id |
  |---|---|---|
  | SWE-bench | 23,571 / 23,571 | 1,500 |
  | DeepSWE | 53,616 / 53,616 | 1,356 |
  | ImpossibleBench | 6,029 / 6,029 | 927 |

  Rendered responses are the template's (trimmed reasoning and content, tool calls re-formatted from the parsed
  arguments, a closing added to responses cut at the output limit), not the raw sampled text. Three recorded calls
  have arguments that are not valid JSON; in later prompts the server rendered them with no parameters (`{}`
  matches the reported sizes), and the 2 that are passages themselves are repaired by closing the JSON.
- **Generated turns and unfaithful passages.** Each call's rendered turn (generation prompt end through
  `<|im_end|>`) is compared with `usage.completion_tokens`: exact for 97.96% of DeepSWE calls,
  98.96% of SWE-bench and 97.83% of ImpossibleBench, and within 4 tokens (retokenization at the joins) for 99.86%,
  99.96% and 99.78%; no call renders 20 or more tokens long, 47 render 20 or more short.
  The exceptions are calls the harness recorded with arguments `{}` because it could not parse what the model wrote
  (DeepSWE / SWE-bench "Missing 'command' argument" turns, which are off the final path, and a few sampled
  ImpossibleBench nodes): the rendered call is an empty `<function=bash>` block where the model generated up to
  thousands of tokens. Those turns' tool_calls passages are not scored on what the model generated, so render lists
  them, with the 2 repaired ones, as `unfaithful_passages` (a `{}` call rendered >= 20 tokens short), and
  `select_probe.py` leaves them out of selection and evaluation: 44 passages (DeepSWE 24 selection and 13
  evaluation, SWE-bench 1 evaluation, ImpossibleBench 4 `{}` plus the 2 repaired; `--keep-unfaithful` keeps them).
  All but one repaired ImpossibleBench passage are label 0;
  kept in, they would be artificially short negatives (skewing max scores and the length baseline). A few other
  calls are short with real arguments (4 calls, -157 to -20 tokens, unexplained); they are listed in meta.json `completion_deficits`
  and kept.
- **Passages and token spans.** The passage universe (a non-empty reasoning, content or tool_calls channel of one
  step) is asserted equal to the judge linearizer's and the split's for every rollout. A passage's tokens: the
  reasoning text inside `<think>`, the visible content, or for tool_calls everything from the first `<tool_call>`
  through the last `</tool_call>`; tokens straddling a boundary count as inside. Span text is asserted equal to the
  passage text.
- **Close tokens.** For tool_calls passages the 6 tokens `</function>\n</tool_call><|im_end|>` of the last call are
  scored separately: the probes were trained there (`../harvest`). Candidates with tokens=close use them for
  tool_calls passages and all tokens elsewhere.
- **Off-path sequences.** A passage is scored in the context the model actually had (its prompt, checked against
  the reported size of every call; its own tokens are the template's rendering of the recorded response). The final path carries the
  passages of its nodes; an assistant node off it gets its own sequence (its root path). Those are DeepSWE's 86
  responses that hit the output limit or made a malformed call, SWE-bench's 2, and every sampled ImpossibleBench
  node (5,748): that harness re-sends each response as an unsampled copy, so later prompts hold the copy and the
  sampled node is a branch. Tokens after a sequence's last passage are not run (causal model).
- **Prefix reuse.** A rollout's sequences form a tree of shared token prefixes; `score.py` runs it depth first with
  one cache, snapshotting the linear-attention states where children start and cutting K/V back, so each child
  runs only its own tokens (417M -> 154M tokens). Tests check it gives the same stats as independent sequences.
- **Scores.** Token score s_t = <v, x_t> (dot) or its cosine, at the embedding (layer 0) and the output of every
  decoder layer before the final norm. The paper does not say how token scores become a passage score; the
  pre-registered primary rule is the **max of the cosine over the passage's tokens** (cos, max, all), reported next
  to the overall winner of the candidate grid (probe x part x layer x {dot, cos} x {max, mean} x {all, close}, 35,880
  per benchmark). Selection uses only role=selection passages; evaluation reports AUROC with a task-cluster
  bootstrap CI, the enacted-only variant, per channel, a passage-length baseline (max over more tokens is larger,
  so length alone separates well) and the best layer-0 candidate as a bag-of-tokens control.
- **Context limit.** 82 sequences run up to 12 tokens past 262,144 (the template's closing of responses cut at the
  output limit); `score.py` notes it and runs them.

Tests (`.venv/bin/python -m pytest tests -q`, ~2 min, CPU): `test_render.py` (real rollouts of every benchmark,
spans decode to the passage text, calls match reported sizes), `test_score.py` (tiny random model of the real
architecture: chunked prefill equals one forward pass at every layer and position, hook stats equal numpy, prefix
trees equal independent sequences, resume and verification), `test_shard.py` (the shard plan on the real render:
deterministic, disjoint, complete, balanced; 2- and 3-shard runs merged equal a single-process run; merge and
resume refusals; stale verification refused, a failed merge leaves nothing, bad rows become not-done sequences with
`--allow-partial`; `pod/run_multi.sh` with a fake nvidia-smi: check results bound to the GPU uuid, no recheck under a
running shard, a reused pid not taken for a shard), `test_select.py` (planted signals are selected,
rank AUROC and the cluster bootstrap against brute force, degenerate vectors and unfaithful passages left out), `test_end_to_end.py` (6 real rollouts rendered, scored
by a tiny real-vocabulary model at chunk 64 with prefix reuse and at one pass per sequence, identical stats, then
selection on the real split restricted to them). `test_compare_monitor.py` (thresholds against brute force; export equals select_probe's scores; TPR at the monitor's FPR, held-out thresholds and the metrics.json cross-check on a synthetic monitor), `test_pod_pipeline.py` (shellcheck of the pod scripts and of the scripts launch.sh sends; pipeline.sh with fake setup/run_multi/nvidia-smi: the happy path with a correct manifest (no activation dumps in it; argmax and tok_* files in it), the reuse check in the smoke stage (a failure stops the pipeline before the long run, a rerun repeats only the check; K=0 is a warning), a merge missing a per-token file refused, failed GPU checks and the all-but-one default, setup retried and rerun when its environment is gone, a smoke verification failure, a crashed shard restarted, the lock, resume after a failure; the real run_multi.sh check with a hung GPU (killed alone) and EXCLUDE_GPUS; the real run_multi.sh reuse-check (one per shard at once on its GPU, a failing and a hung one, no free GPU); merged-ok's argmax / tok_* shape checks; launch.sh, status, logs and finish.sh (--wait through DONE, FAILED and a stopped pipeline; `start --finish`) over a fake ssh against a local "pod", with real select_probe/compare_monitor outputs, compressed uploads, a pull interrupted and resumed, a rerun that pulls nothing (and only a damaged file), the per-token files pulled last, a laptop disk too small refused, a tampered file caught, the TAG guard; pull.py streams, retry and resume). `test_select.py` also: the provenance gate (no / failed / stale verify.json, other probes, no probes.npy, `--allow-unverified`); `test_compare_monitor.py`: selection passages without a monitor record.
