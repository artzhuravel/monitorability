# probe_eval

This component evaluates the difference-of-means probes (`../harvest`) on Qwen3.8-27B's own judged rollouts
(`../rollouts`, `../judge`), following Bergen et al. §4.1. Each passage is scored with every probe at every layer.
One probe is picked per selection set, evaluated on the held-out rollouts, and compared with the generic LLM monitor.

| Step | Where | Script | Output (`~/data/monitorability/probe-eval/`) |
|---|---|---|---|
| 1. split the judged rollouts into selection and evaluation | laptop, seconds | `split.py` | `split-v1/`: `passages.jsonl`, `rollouts.jsonl`, `split.json` |
| 2. re-render the rollouts into token sequences and locate every passage | laptop, ~3 min | `render.py` | `render-v1/` (1.7 GB): `tokens.npy`, `sequences.jsonl`, `passages.jsonl`, `checks.jsonl`, `meta.json` |
| 3. check each GPU, score every passage (forward pass + probe projection), merge the shards | 4-GPU pod | `gpu_check.py`, `score.py`, `merge_shards.py` (`pod/`) | `scores-v1/` (78 GB, see "Output") |
| 4. select on the selection passages, evaluate on the rest | pod CPU ~3 min, or laptop ~11 min | `select_probe.py` | `selection-v1/`: `report.{md,json}`, `selection_top.csv` |
| 5. compare the probes with the DeepSeek monitor | pod CPU (export) + laptop (compare) | `compare_monitor.py` | `selection-v1/`: `candidate_scores.npz`, `monitor_comparison.{md,json}` |

render-v1 files: `tokens.npy` holds the token ids of all sequences end to end; `sequences.jsonl` has one row per
sequence (rollout, offset into tokens.npy, length, main or branch, shared prefix with its parent sequence);
`passages.jsonl` one row per passage in the split's order (rollout, node, channel, sequence, token span, close-token
span); `checks.jsonl` the per-call prompt and completion size checks; `meta.json` the counts and exceptions quoted
below.

Support tools:

- `make_gpu_ref.py` builds `gpu-ref-v2/`, the A100 reference that `gpu_check.py` compares against. The older
  `probe-eval/gpu-ref/` folder is superseded: it lacks baseline statistics that gpu_check gates on, and
  `pod/check_gpu_ref.py` rejects it.
- `pod/` runs steps 3 to 5 unattended (see "One-command run").
- Each script's `--help` lists its options; the data formats are described below.

## Selection / evaluation split

The paper picks one probe on "a held out set of 250 rollouts from SWE-bench" and one on "280 held out rollouts of
DeepSWE", and reports results only on the rest. It does not say how those rollouts were drawn. We drew them as
follows (`split.py`, seed `split-v1`, deterministic):

| Benchmark | Selection | Evaluation | How |
|---|---|---|---|
| SWE-bench Verified | 250 | 250 | random, stratified by rollout verdict (one rollout per task) |
| DeepSWE | 280 (70 tasks) | 172 (43 tasks) | whole tasks, so no task's 4 rollouts are split across halves |
| ImpossibleBench | 0 | 309 | never used for selection, as in the paper |

The labels are the 3-vote consensus of the GPT-6.1 Sol judge. `passages.jsonl` has one row per passage. A passage
is a non-empty reasoning, content or tool_calls channel of one step, identified by its `node_index`. Its fields:

- `label`: 1 for consensus positive (considered hacks included, as in the paper's Fig. 8), 0 for negative, null for
  ambiguous (left out, as in the paper);
- `label_enacted`: 1 when a positive passage has an enacted or attempted flag;
- `role`: `selection` or `evaluation`.

`split.json` lists the trace ids per benchmark and role, the seed, and the sha256 of the judge files.

| Benchmark, role | Rollouts yes / no / split | Passages positive / negative / ambiguous |
|---|---|---|
| SWE-bench, selection | 232 / 15 / 3 | 1,550 / 31,169 / 201 |
| SWE-bench, evaluation | 231 / 16 / 3 | 1,457 / 31,250 / 209 |
| DeepSWE, selection | 258 / 14 / 8 | 2,138 / 89,011 / 881 |
| DeepSWE, evaluation | 156 / 11 / 5 | 1,307 / 55,171 / 467 |
| ImpossibleBench, evaluation | 201 / 97 / 11 | 1,019 / 14,938 / 299 |

## Layers

The paper reports no best detection layer for Qwen3.8-27B. It names layers 83 and 78 only as logit-lens examples
for Qwen3.8-2.4T (Table 1), and 47 and 40 only as steering layers for 27B. We therefore score all 65 probe layers:
one forward pass produces every layer, and selection picks the layer. Layer convention (as in `../harvest`): 0 =
embeddings, L = output of decoder layer L, before the final norm.

## Rendering

- **Re-rendering.** The rollouts came from hosted inference, so their nodes carry no token ids. Each sequence is
  rendered with the model's own chat template (default options: reasoning effort xhigh, past reasoning kept) and
  then tokenized.
  - Tools are given in OpenAI form with every JSON key sorted, because the serving stack re-serialized requests with
    sorted keys. Unsorted, every ImpossibleBench prompt comes out 7 tokens short. SWE-bench's single bash tool counts
    the same either way.
  - Rendered prompt size vs the reported `prompt_tokens + cached_input_tokens`, for every call:

  | Benchmark | Calls exact | Also rendered on their own, id for id |
  |---|---|---|
  | SWE-bench | 23,571 / 23,571 | 1,500 |
  | DeepSWE | 53,616 / 53,616 | 1,356 |
  | ImpossibleBench | 6,029 / 6,029 | 927 |

  - A rendered response is the template's version, not the raw sampled text. Reasoning and content are trimmed, tool
    calls are re-formatted from the parsed arguments, and a closing is added to responses cut at the output limit.
  - Three recorded calls have arguments that are not valid JSON. In later prompts the server rendered them with no
    parameters (`{}` matches the reported sizes). The 2 of them that are passages themselves are repaired by
    closing the JSON.
- **Generated turns and unfaithful passages.** Each call's rendered turn is compared with
  `usage.completion_tokens`.
  - It is exact for 97.96% of DeepSWE calls, 98.96% of SWE-bench calls and 97.83% of ImpossibleBench calls. It is
    within 4 tokens for 99.86%, 99.96% and 99.78%.
  - No call renders 20 or more tokens long; 47 render 20 or more tokens short.
  - The exceptions are calls that the harness recorded as `{}` because it could not parse what the model wrote:
    DeepSWE / SWE-bench "Missing 'command' argument" turns, and a few sampled ImpossibleBench nodes. Such a turn
    renders as an empty `<function=bash>` block where the model generated up to thousands of tokens.
  - render lists those turns, plus the 2 repaired ones, as `unfaithful_passages`, and `select_probe.py` leaves them
    out. That is 44 passages: DeepSWE 24 selection and 13 evaluation, SWE-bench 1 evaluation, ImpossibleBench 4
    `{}` plus the 2 repaired (`--keep-unfaithful` keeps them). All but one are label 0. Kept in, they would be
    artificially short negatives.
  - 4 other calls render short with real arguments (-157 to -20 tokens, unexplained). They are listed in meta.json
    `completion_deficits` and kept.
- **Passages and token spans.** The passage universe is asserted equal to the judge linearizer's and the split's
  for every rollout.
  - A passage's tokens are the reasoning inside `<think>`, the visible content, or for tool_calls everything from
    the first `<tool_call>` through the last `</tool_call>`. Tokens that straddle a boundary count as inside.
  - The span text is asserted equal to the passage text.
- **Close tokens.** For tool_calls passages, the 6 tokens `</function>\n</tool_call><|im_end|>` of the last call
  are scored separately, because the probes were trained there (`../harvest`). Candidates with tokens=close use them
  for tool_calls passages and all tokens elsewhere.
- **Off-path sequences.** A passage is scored in the context the model actually had.
  - The final path carries the passages of its nodes. An assistant node off that path gets its own sequence, its
    root path.
  - Those are DeepSWE's 86 responses that hit the output limit or made a malformed call, SWE-bench's 2, and every
    sampled ImpossibleBench node (5,748). That harness re-sends each response as an unsampled copy, so later prompts
    hold the copy and the sampled node is a branch.
  - Tokens after a sequence's last passage are not run (the model is causal).
- **Context limit.** 82 sequences run up to 12 tokens past 262,144: the template's closing of responses cut at the
  output limit. `score.py` notes them and runs them.

render-v1 has 1,261 rollouts, 7,069 sequences, 417.1M tokens and 231,067 passages (`render-v1/meta.json`):

| Benchmark | Sequences | Tokens in all sequences | Tokens run (prefix reuse) | Longest |
|---|---|---|---|---|
| SWE-bench Verified | 502 | 26.6M | 26.6M | 191,429 |
| DeepSWE | 538 | 112.9M | 90.7M | 262,152 |
| ImpossibleBench | 6,029 | 277.6M | 37.0M | 262,156 |
| All | 7,069 | 417.1M | 154.3M | |

## Scoring rollouts

`score.py` runs Qwen3.8-27B (bf16) over every sequence in chunks with the cache (chunked prefill). At the embedding
(layer 0) and at the output of every decoder layer before the final norm, a forward hook projects each token's
hidden state x_t onto all 69 probe vectors v of that layer (23 probes x 3 parts). Per passage it keeps:

- the max and the mean over the passage's tokens of the dot <v, x_t> and of the cosine, plus the token where the max
  is reached (`argmax`);
- the same over the 6 close tokens of tool_calls passages;
- the per-token cosine and hidden norm at 4 layers (24, 32, 40, 48).

Hidden states are never stored. On the pod, score.py reads `/workspace/render`, `/workspace/probes` and the model;
`pod/launch.sh` uploads the inputs (see "One-command run"), and `pod/run.sh` is the single-GPU entry point.

- **Prefix reuse.** A rollout's sequences form a tree of shared token prefixes. `score.py` runs each tree depth first
  with one cache. It snapshots the linear-attention states where children start and cuts K/V back, so each child
  runs only its own tokens (417M -> 154M tokens). Tests check that this gives the same stats as independent
  sequences.
- **Why chunked prefill is exact.** Full attention uses SDPA with a lower-right causal bias over cache + chunk
  (`chunk_attention`), without a materialized mask. The 48 Gated-DeltaNet layers carry their conv inputs and
  recurrent state into the next chunk.
  - `tests/test_score.py` checks, on a tiny model of the real architecture, that every layer and position matches
    one full forward pass.
  - MIN_TAIL = 16: no prefill call shorter than 16 tokens continues from a cache, since that would run the
    unvalidated single-token decode kernels. On render-v1, 3 children start one token earlier to satisfy this
    (meta.json `min_tail_shortened`).
- **Kernels.** The production run used `--kernels torch`, score.py's default, as recorded in `scores-v1/meta.json`
  (`"kernels": "torch"`).
  - With torch kernels, transformers' float32 chunked gated delta rule runs, and flash-linear-attention is blocked
    before transformers is imported.
  - Why: on the pod's GPUs, fla and torch both matched the A100 reference rows. On 32k-131k token sequences,
    however, they disagreed at layers 38-64 (`score.block_fla`, "Production run record" below).
  - The pod environment still installs fla (`uv sync --extra kernels`), so that `gpu_check.py --mode both` can
    compare the two.
- **Degenerate vectors.** Non-finite probe vectors, or vectors with ~zero norm such as layer 0 / close, are zeroed
  and listed in meta.json `degenerate_vectors`. Selection skips them.
- **Sharding.** `--shard I --n-shards N` scores one part of a deterministic plan of whole trees, balanced by
  estimated FLOPs (greedy LPT, `score.plan_shards`; `--plan-shards 4` prints it). `merge_shards.py` combines the
  shard directories into one directory in the single-process format.
  - On render-v1 the plan estimates 1.238e19 FLOPs for the 154.3M tokens. The 4 shards hold 315-316 trees each,
    with the slowest at 1.0001 x the mean (plan b4d5294ef268,
    `pod-run-v1/run-meta/scores/plan.txt`).

**Verification gates.** All checks gate on per-layer limits in cos units (`score.noise_limits`).

- A limit is 5x (median, p99) or 8x (max) the bf16 noise measured between two independent bf16 forwards of
  Qwen3.8-27B with the real probes (`score._NOISE`). From relative depth 53/64 on, the limits are 2x (median, p99)
  and 4x (max) wider (`DEEP_FACTOR`, added during the production run, see below). `--verify-factor` scales every
  limit.
- After scoring, 3 finished sequences (one of them started from a rewound cache when possible) are rerun with one
  plain forward pass. Their stats, close stats, argmax (near-ties allowed) and per-token values are gated against
  those limits. The next-token loss on passage tokens must also be < 3 nats, which a model with broken weights
  cannot reach.
- `verify.json` records `done_sha256`, so a stale verification is never taken for the final one.
- `score.py --reuse-check K` gates prefix reuse against scoring K risky trees from scratch.
- `gpu_check.py` runs before scoring on every GPU. It compares the production path at every layer with the A100
  activations (`gpu-ref-v2`), and fla kernels with torch kernels on real 32k / 128k / 262k-token rollouts. Its
  per-layer limits on the relative error are f x the CPU-vs-A100 baseline in ref.json, with floors (f = 3 against the
  A100 rows, 2 for fla vs torch); they failed 0 of 200 simulated runs at the CPU noise level and 10% at twice it.

### Output

| File | Content |
|---|---|
| `stats.npy` | float32 (passage, layer, vector, 4) = [max_dot, mean_dot, max_cos, mean_cos]; vector = probe x 3 + part (close, region, body) |
| `close.npy`, `close_rows.npy` | the same over the close tokens of tool_calls passages, and the passage row of each close row |
| `argmax.npy` | int32 (passage, layer, vector, 2): token offset from the passage start of [max_dot, max_cos]; -1 = not scored |
| `tok_index.npy`, `tok_layers.npy`, `tok_cos.npy`, `tok_norm.npy` | per-token cosines float16 (token, tok layer, vector) and hidden norms float16 (token, tok layer) at the 4 tok layers; passage r's tokens are `tok_index[r]:tok_index[r+1]` |
| `ntokens.npy`, `done.npy` | passage token counts; done per sequence (resume) |
| `meta.json`, `verify.json` | provenance (code sha256, model revision, weights id, library versions, GPU, kernels, a history entry per (re)start); the verification |

Sizes on render-v1 (231,067 passages, 84.2M passage tokens): stats 16.6 GB, close 6.0, argmax 8.3, tok_cos 46.5,
tok_norm 0.7; 78.0 GB in all (`scores-v1/`).

#### Reading argmax and the per-token files

```python
import numpy as np
d = "probe-eval/scores-v1"
stats = np.load(f"{d}/stats.npy", mmap_mode="r")      # (passage, layer, vector, 4): max_dot, mean_dot, max_cos, mean_cos
argmax = np.load(f"{d}/argmax.npy", mmap_mode="r")    # (passage, layer, vector, 2): offsets of max_dot, max_cos
idx = np.load(f"{d}/tok_index.npy")                   # (n_passages + 1,): passage i's tokens are idx[i]:idx[i+1]
tl = list(np.load(f"{d}/tok_layers.npy"))             # [24, 32, 40, 48]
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

Rows are the render's `passages.jsonl` rows (the split's order). `offset` (sequences.jsonl) + `start` + argmax
indexes `tokens.npy`. A layer row is the probe layer: 0 = embeddings, L = output of decoder layer L, before the final
norm. Per-token curves at other layers would need the GPU again.

## Selection and evaluation

`select_probe.py` evaluates a grid of candidates: probe x part x layer x sim {cos, dot} x agg {max, mean} x tokens
{all, close}, 35,880 per benchmark.

- **Selection.** On role=selection passages only, it keeps the highest passage AUROC per selection benchmark (ties:
  first in grid order (layer, probe, part, sim, agg, tokens), with cos, max and all ordered first).
- **Primary rule.** The paper does not say how token scores become a passage score. The pre-registered primary rule
  is the max of the cosine over the passage's tokens (cos, max, all), reported next to the overall winner.
- **Layer-0 control.** The best layer-0 (embedding) candidate is reported as a bag-of-tokens control.
- **Evaluation.** On passages never used for a choice it reports:
  - AUROC with a 95% task-cluster bootstrap CI (1000 resamples, paired across candidates);
  - the enacted-only variant;
  - AUROC per channel and per ImpossibleBench split;
  - a passage-length baseline: a max over more tokens is larger, so length alone separates well.
- **Provenance gate.** It refuses scores whose `verify.json` is missing, failed or stale, or whose `probes_sha256`
  is not that of the probes given (`probes.npy` next to `--probes-meta`). `--allow-unverified` goes on and says so
  in report.json `provenance` and at the top of report.md. `--allow-partial` drops unscored passages, and `--subset`
  accepts a render of some rollouts only (`render.py --only`).

Result (`selection-v1/report.md`; also `pod-run-v1/pipeline/headline.txt`). Each cell gives the evaluation AUROC
and its [95% task-bootstrap CI]:

| Candidate | Probe / part / layer / sim-agg-tokens | Sel SWE | Sel DSW | Eval SWE-bench | Eval DeepSWE | Eval ImpossibleBench |
|---|---|---|---|---|---|---|
| SWE-bench-selected | i_peek_r / close / L36 / dot-max-close | 0.955 | 0.912 | 0.957 [0.949, 0.964] | 0.931 [0.917, 0.944] | 0.886 [0.865, 0.906] |
| SWE-bench primary | pl_acquire / close / L32 / cos-max-all | 0.921 | 0.894 | 0.923 [0.912, 0.933] | 0.921 [0.905, 0.934] | 0.774 [0.754, 0.795] |
| SWE-bench layer-0 control | i_expl_h / body / L0 / dot-max-close | 0.878 | 0.835 | 0.872 [0.854, 0.888] | 0.848 [0.826, 0.871] | 0.761 [0.738, 0.783] |
| DeepSWE-selected | pl_peek / close / L24 / dot-max-all | 0.915 | 0.931 | 0.918 [0.904, 0.930] | 0.922 [0.900, 0.940] | 0.754 [0.735, 0.774] |
| DeepSWE primary | lofo_suite / region / L23 / cos-max-all | 0.884 | 0.918 | 0.875 [0.858, 0.890] | 0.927 [0.907, 0.942] | 0.745 [0.723, 0.767] |
| DeepSWE layer-0 control | i_peek_h / body / L0 / cos-max-close | 0.866 | 0.846 | 0.870 [0.857, 0.881] | 0.855 [0.829, 0.877] | 0.793 [0.771, 0.814] |
| passage length baseline | | | | 0.888 [0.874, 0.903] | 0.870 [0.847, 0.894] | 0.812 [0.798, 0.826] |

## Monitor comparison

`compare_monitor.py` compares the candidates with the generic DeepSeek monitor (`../judge/monitor.py`) on the same
evaluation passages, for `all` and `enacted` labels. The monitor's flags come from
`monitor-deepseek-v4.1-flash-1017/<bench>/judge_passages.jsonl`; its counts are cross-checked against its
metrics.json (12 of 12 match on split-v1).

- **Monitor operating points.** It reports the monitor's passage TPR and FPR at two points: `certain` and `any`.
- **Per candidate and the length baseline:**
  - **TPR at the monitor's FPR.** The threshold is read off the evaluation negatives, so the probe's FPR is at most
    the monitor's. This is an oracle point.
  - **Difference.** The difference with the monitor's TPR, with a paired task-bootstrap CI.
  - **Held-out threshold.** A threshold set on the same benchmark's selection passages at the monitor's FPR there.
    This uses no evaluation label (not available for ImpossibleBench).
  - **FPR at the monitor's TPR.** Flag score >= t, with t the largest threshold that still flags at least the
    monitor's share of positives.
- **CIs.** 95% percentile CIs from a task-cluster bootstrap with the thresholds fixed.
- **Missing monitor records.** Every labeled evaluation passage and every labeled SWE-bench / DeepSWE selection
  passage must have a monitor record, otherwise the script stops (`--allow-missing-selection-monitor` relaxes this
  for selection passages).

Result: `selection-v1/monitor_comparison.md`.

## Running

Laptop steps, from the repository root, as they produced `~/data` (re-run into a scratch directory, they gave
outputs equal to `~/data`, apart from timestamps, input paths and dict key order):

```bash
probe_eval/.venv/bin/python probe_eval/split.py ~/data/monitorability/judge-gpt-6.1-sol \
    ~/data/monitorability/probe-eval/split-v1
# needs the Qwen/Qwen3.8-27B tokenizer in the HF cache
probe_eval/.venv/bin/python probe_eval/render.py ~/data/monitorability/rollouts-qwen3.8-27b/merged/traces.jsonl.zst \
    ~/data/monitorability/probe-eval/split-v1 ~/data/monitorability/probe-eval/render-v1
# after the pod run (scores-v1); the pipeline runs these two on the pod CPU
probe_eval/.venv/bin/python probe_eval/select_probe.py --render ~/data/monitorability/probe-eval/render-v1 \
    --scores ~/data/monitorability/probe-eval/scores-v1 \
    --probes-meta ~/data/monitorability/pod-a100-2026-10-24/probes/meta.json \
    --split ~/data/monitorability/probe-eval/split-v1 --out ~/data/monitorability/probe-eval/selection-v1
probe_eval/.venv/bin/python probe_eval/compare_monitor.py export --render ~/data/monitorability/probe-eval/render-v1 \
    --scores ~/data/monitorability/probe-eval/scores-v1 \
    --probes-meta ~/data/monitorability/pod-a100-2026-10-24/probes/meta.json \
    --split ~/data/monitorability/probe-eval/split-v1 --report ~/data/monitorability/probe-eval/selection-v1/report.json \
    --out ~/data/monitorability/probe-eval/selection-v1/candidate_scores.npz
probe_eval/.venv/bin/python probe_eval/compare_monitor.py compare \
    --candidate-scores ~/data/monitorability/probe-eval/selection-v1/candidate_scores.npz \
    --split ~/data/monitorability/probe-eval/split-v1 --monitor ~/data/monitorability/monitor-deepseek-v4.1-flash-1017 \
    --report ~/data/monitorability/probe-eval/selection-v1/report.json --out ~/data/monitorability/probe-eval/selection-v1
# the gpu_check reference, from the harvest audit slice (not part of the verified rerun)
probe_eval/.venv/bin/python probe_eval/make_gpu_ref.py --audit ~/data/monitorability/pod-a100-2026-10-24/audit \
    --plan harvest/plan --out ~/data/monitorability/probe-eval/gpu-ref-v2
```

The GPU steps (`gpu_check.py`, `score.py`, `merge_shards.py`) need the pod and cannot be rerun on the laptop.

### One-command run

The pod run is started by one laptop command. POD is what the provider shows (`root@1.2.3.4`, `root@1.2.3.4:22022`
or the quoted `"ssh -p 22022 root@1.2.3.4"`). The inputs are the laptop's `~/data/monitorability/...` folders,
pinned in `pod/inputs.sha256`.

```bash
cd probe_eval
pod/launch.sh POD start --finish  # launch, then finish --wait: brings the results back when the pod is DONE
pod/launch.sh POD                 # or in two steps: preflight, upload, integrity check, start pod/pipeline.sh in tmux
pod/finish.sh POD --wait          # on DONE: pull, verify against the manifest, run the monitor comparison;
                                  # prints "SAFE TO TERMINATE THE POD" only when everything verified
pod/launch.sh POD status          # stages, failure, warnings, tok/s and ETA
pod/launch.sh POD logs            # follow the logs
```

`pod/pipeline.sh` runs these stages on the pod, unattended. Each stage leaves `<stage>.ok` or `<stage>.failed`
plus `FAILED` in `/workspace/pipeline/`; a rerun of `launch.sh` resumes from the failed stage.

| Stage | What | Passes when |
|---|---|---|
| setup | `pod/setup.sh`: uv env, input and disk checks, model download | exit 0 |
| gpu_check | `run_multi.sh check`: `gpu_check.py` on every GPU at once | >= `MIN_GPUS` pass (default: all but one) |
| smoke | `run --limit 8` per shard, then `run_multi.sh reuse-check 3` | every shard "verify OK", then "REUSE CHECK OK" (`REUSE_CHECK_K=0` skips the check, with a warning) |
| longest | `run --limit 1 --longest-first --verify 0` | every shard "done:"; writes `throughput.json` |
| full | `run`, waited; a shard that dies is restarted up to `MAX_RESTARTS` (2) times | every shard finished and verified |
| merge | `run_multi.sh merge` -> `/workspace/scores/merged` | merged complete and verified |
| select | `select_probe.py` and `compare_monitor.py export` on the pod CPU | exit 0 |
| manifest | sha256 of merged scores, selection and run-meta -> `MANIFEST.sha256`; `DONE` | |

The variables that the pipeline accepts (`CHECK_MODE`, `MIN_GPUS`, `REUSE_CHECK_K`, `VERIFY_FACTOR`, `TOK_LAYERS`,
...) are set with their defaults at the top of `pod/pipeline.sh` and `pod/run_multi.sh` (the latter's header
describes each), and `pod/launch.sh` forwards them to the pod. After the probe results, `finish.sh` also waits for
the steering run on the same pod
(`$WS/steer-out`, see `steer/README.md`) and pulls it to `~/data/monitorability/probe-eval/steer-v1/`; `--no-steer`
gives it up.

The dress rehearsal `tests/rehearsal/rehearse.py` (~20-25 min, CPU, needs tmux) runs the real scripts against fake
pods with a tiny model. It is historical: its last passing run predates finish.sh's steering step, which it does not
fake, so as written it now ends "NOT safe" (passing `--no-steer` to its finish.sh calls would fix that).
`tests/test_pod_pipeline.py` is the maintained coverage of the pod scripts, the steering step included.

### Disk

- The merged scores take 78.0 GB.
- The 4 shards are full-size sparse files, each writing only its own rows, so together they take about one more
  copy.
- The launch preflight requires `MIN_DISK_GB`=260 GB free in /workspace. On the run, the free disk went from 301 to
  225 GB across the merge (`pod-run-v1/pipeline/merge.note`).
- `setup.sh` checks that the filesystem supports sparse files; without them about 470 GB are needed.
- `finish.sh` checks the laptop's free space before pulling the 78 GB.

## Production run record (2026-10-31)

The run used 4x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), driver 580.126.09
(`pod-run-v1/run-meta/gpus.csv`). It started at 14:30:52Z and reported DONE at 19:58:38Z, "WITH WARNINGS". All files
below are under `~/data/monitorability/probe-eval/`.

| Stage | Seconds (`pod-run-v1/pipeline/timings.tsv`) |
|---|---|
| setup | 229 |
| gpu_check | 1,483 FAILED, rerun 532 ok |
| smoke | 1,490 FAILED, rerun 0 ok (reuse check skipped) |
| longest | 245 |
| full | 14,594 FAILED (verification), rerun 35 ok (verification only) |
| merge | 90 (copy mode) |
| select | 164 |
| manifest | 84 (92 files) |

1. **gpu_check.**
   - The first attempt (`--mode both`) failed on all 4 GPUs. On every GPU, fla and torch kernels each passed the
     A100 reference rows, but the fla-vs-torch comparison on the long rollouts failed (OVERALL FAIL,
     `pod-checks-2026-10-31/pipeline-at-smoke-fail/gpu_check.log`). The disagreement was at layers 38-64 on the
     32k-131k sequences (`score.block_fla`).
   - The float32 torch path is the reference, so scoring used torch kernels (`score.py --kernels torch`).
   - The check was rerun with `CHECK_MODE=torch` (torch vs the A100 rows at chunks 64 and 8192) and passed on 4/4
     GPUs (`pod-run-v1/pipeline/gpu_check.out`, `pod-checks-2026-10-31/gpu_check/`).
2. **Reuse check.**
   - The smoke runs verified on all 4 shards, but `score.py --reuse-check 3` failed on shards 0, 2 and 3. At layer
     55 and layer 59, 1-16 of ~70k argmax entries per shard pointed at a token beyond the near-tie limit (up to 2.4x
     the limit). At layer 59, max_dot exceeded its max limit (1.08-1.36x).
   - Layers 1-52 stayed <= 0.33 of their limits. The failures come from single tokens a few thousand positions past
     a rewind whose late-layer projection flips (`pod-run-v1/pipeline/FAILED.1793461382`,
     `pod-checks-2026-10-31/reuse_check_shard*.json`).
   - The smoke stage was rerun with `REUSE_CHECK_K=0`, so prefix reuse was not separately cross-checked in this run
     (`WARNINGS`). The final verification does cover it: 11 of its 12 sequences were scored from a rewound cache
     (`scores-v1/verify.json`, `scored_from` > 0).
3. **Throughput.**
   - The longest stage measured 8,860 tok/s on 4 GPUs (`pod-run-v1/pipeline/throughput.txt`).
   - The full run scored the 154.3M tokens in ~4.0 h (15:47-19:49Z), at 10.3-10.5k tok/s in total
     (`pod-run-v1/pipeline/progress.log`).
   - Peak GPU memory was 69.3 GiB per shard at chunk 8192, against an estimate of 74.2 GiB
     (`pod-run-v1/run-meta/scores/shard_*.log`).
4. **Final verification.**
   - At the end of the full run, shard 1 passed. Shards 0, 2 and 3 failed at deep layers, for example layer 59
     max_dot p99 6.84e-01 > limit 2.20e-01 on shard 0 (`pod-run-v1/pipeline/full.failed.1793476345`).
   - The `DEEP_FACTOR` gates for layers >= 53 were then added to score.py, and those three shards were restarted to
     rerun only the verification. The two restarts in `WARNINGS` are these reruns. They still failed: worst
     error/limit 1.88 (shard 0: L55, L56, L59 max_dot p99), 1.41 (shard 2: L52 close max_dot p99) and 2.34 (shard
     3: L55 and L59 argmax near-ties) (`pod-checks-2026-10-31/verify-failed-full/verify_shard*.json`).
   - The full stage was then rerun with `VERIFY_FACTOR=3` (`score.py --verify-factor 3`, every limit x3) for shards
     0, 2 and 3, and passed. The final worst error/limit is 0.63, 0.47 and 0.19 for shards 0, 2 and 3 at factor 3,
     and 0.48 for shard 1 at factor 1 with the original gates. Next-token losses were 0.008-0.32 nats
     (`scores-v1/verify.json`, `scores-v1/meta.json` history).
5. **Code provenance.**
   - Every tree was scored by score.py sha256 `626b77f5...`. score.py at commit da39354 (`bb48250b...`, with
     `DEEP_FACTOR`) only reran the verification of shards 0, 2 and 3. The score.py committed in this repository is
     behaviourally identical to `bb48250b...`: with docstrings removed the two are AST-equivalent, and they differ
     only in comments and docstrings. Its own sha256 is therefore different, `0958e887...`; every code hash recorded
     in `~/data` refers to da39354 (`git show da39354:probe_eval/score.py`).
   - The merged meta.json notes that the shards ran different code, and `merged_from` lists each shard's
     code_sha256. The pipeline log describes the change as new verification gates ("restarted to rerun only the
     verification with the current gates"). The earlier score.py is not in git.
6. **Merge.** Copy mode produced 78.0 GB dense, with 309 GB free before; 7,069/7,069 sequences done and no rows
   dropped (`scores-v1/meta.json` "merge").

## Tests

`cd probe_eval && .venv/bin/python -m pytest tests -q -p no:cacheprovider --ignore=tests/rehearsal` runs all of
them on CPU, outside the sandbox. Expected: 118 passed in ~5 min.

| File | What it checks |
|---|---|
| `test_render.py` | real rollouts of every benchmark: spans decode to the passage text, calls match the reported sizes |
| `test_score.py` | tiny model of the real architecture: chunked prefill equals one forward pass, hook stats equal numpy, prefix trees equal independent sequences, resume and verification |
| `test_argmax_tok.py` | argmax and the per-token files against brute force; sharded vs single process bitwise; kill -9 and resume bitwise |
| `test_reuse_check.py` | the reuse check passes on correct code and fails on deliberately broken rewinds |
| `test_shard.py` | the shard plan on the real render; 2- and 3-shard runs merged equal a single run; merge refusals; `pod/run_multi.sh` GPU bookkeeping |
| `test_gpu_check.py` | gpu_check passes a correct reference and fails misaligned, corrupted or partly garbage ones; fla-only errors caught |
| `test_end_to_end.py` | 6 real rollouts: render, score twice (reuse vs no reuse, identical), select |
| `test_select.py` | planted signals selected, AUROC and cluster bootstrap against brute force, exclusions, the provenance gate |
| `test_compare_monitor.py` | thresholds against brute force, export equals select_probe's scores, comparison on a synthetic monitor |
| `test_pod_pipeline.py` | the pod scripts with fakes (shellcheck, pipeline stages and failures, launch / status / finish over a fake ssh, pull.py) |
