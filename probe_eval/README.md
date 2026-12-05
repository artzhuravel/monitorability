# probe_eval

Scores every passage of Qwen3.8-27B's judged rollouts (`../rollouts`, `../judge`) with every probe from
`../harvest` at every layer, selects one probe per selection benchmark (Bergen et al. §4.1), evaluates it on held-out
rollouts and compares it with the generic LLM monitor.

| File | Role |
|---|---|
| `split.py` | selection / evaluation split, passage labels |
| `render.py` | rollouts to token sequences, passage token spans |
| `score.py` | forward pass + probe projection (GPU) |
| `merge_shards.py` | combine `score.py --shard` outputs |
| `gpu_check.py`, `make_gpu_ref.py` | per-GPU check against A100 reference activations |
| `select_probe.py` | selection and evaluation AUROC |
| `compare_monitor.py` | probes vs the monitor |
| `considered_vs_enacted.py` | do the probes tell enacted hacks from considered ones; re-selection for that |
| `considered_vs_enacted_reasoning.py` | the same, reasoning passages only |
| `combine_probes.py` | join probe sets into one probes directory for a single `score.py` run |
| `extract_scores.py` | copy some probes' scores out of a `score.py` directory |
| `compare_arms.py` | probe sets against a baseline set, paired task bootstrap |
| `subset_render.py`, `think_render.py` | a render restricted to some rollouts; reasoning passages extended through `</think>` |
| `project_probes.py` | remove one probe's direction from others |
| `cascade_units.py`, `cascade.py`, `cascade_diag.py`, `cascade_perm.py` | end-of-reasoning test of a "will it hack" probe on considered reasoning passages: units, cascade, matched diagnostics, selection-corrected permutation test |
| `passage_acts.py`, `passage_acts_check.py` | activations at the last tokens of chosen passages (GPU), checked against `score.py` |
| `outcome_monitor_eval.py` | the text monitor (`../judge/outcome_monitor.py`) on the cascade units |
| `pod/` | unattended multi-GPU run |

Set up with `cd probe_eval && uv sync` (`--extra kernels` adds flash-linear-attention for `gpu_check.py --mode
fla|both`). `score.py` and `gpu_check.py` need CUDA GPUs (driver >= 580). `render.py` needs the `Qwen/Qwen3.8-27B`
tokenizer. Each script's `--help` lists its options.

## Running

```bash
D=~/data/monitorability; PE=probe_eval/.venv/bin/python; O=$D/probe-eval
$PE probe_eval/split.py $D/judge-gpt-6.1-sol $O/split-v1
$PE probe_eval/split.py $D/judge-gpt-6.1-sol $O/split-v2 --ib-selection-tasks 70   # ImpossibleBench selection too
$PE probe_eval/render.py $D/rollouts-qwen3.8-27b/merged/traces.jsonl.zst $O/split-v1 $O/render-v1
$PE probe_eval/make_gpu_ref.py --audit $D/pod-a100-2026-10-24/audit --plan harvest/plan --out $O/gpu-ref-v2
# scoring (scores-v1) runs on the pod, see "One-command run"; the pod pipeline also runs the next two
# commands, which can be rerun locally:
$PE probe_eval/select_probe.py --render $O/render-v1 --scores $O/scores-v1 \
    --probes-meta $D/pod-a100-2026-10-24/probes/meta.json --split $O/split-v1 --out $O/selection-v1
$PE probe_eval/compare_monitor.py export --render $O/render-v1 --scores $O/scores-v1 \
    --probes-meta $D/pod-a100-2026-10-24/probes/meta.json --split $O/split-v1 \
    --report $O/selection-v1/report.json --out $O/selection-v1/candidate_scores.npz
$PE probe_eval/compare_monitor.py compare --candidate-scores $O/selection-v1/candidate_scores.npz \
    --split $O/split-v1 --monitor $D/monitor-deepseek-v4.1-flash-1017 \
    --report $O/selection-v1/report.json --out $O/selection-v1
$PE probe_eval/considered_vs_enacted.py --render $O/render-v1 --scores $O/scores-v1 \
    --probes-meta $D/pod-a100-2026-10-24/probes/meta.json --split $O/split-v2 \
    --selection-report $O/selection-v2/report.json --out $O/considered-vs-enacted-v1
```

Tests run on CPU with a tiny model of the real architecture:

```bash
cd probe_eval && .venv/bin/python -m pytest tests -q -p no:cacheprovider --ignore=tests/rehearsal
```

## Selection / evaluation split

| Benchmark | Selection | Evaluation |
|---|---|---|
| SWE-bench Verified | 250, stratified by verdict | 250 |
| DeepSWE | 280 (70 whole tasks) | 172 (43 tasks) |
| ImpossibleBench | 0 | 309 |

`split-v2` (`split.py --ib-selection-tasks 70`) keeps these and moves 70 whole ImpossibleBench tasks (all three
versions of each, 210 rollouts) to selection, leaving 33 tasks (99 rollouts) for evaluation; `select_probe.py` then also
selects an ImpossibleBench probe. The report uses `split-v1`.

A passage is one non-empty reasoning, content or tool_calls channel of a step. Labels are the 3-vote consensus of
the GPT-6.1 Sol judge. `split.py` writes `passages.jsonl` (`label`: 1, 0, or null for ambiguous, which is excluded;
`label_enacted`; `role`), `rollouts.jsonl` and `split.json` (trace ids per benchmark and role, seed).

## Rendering

Rollouts carry no token ids, so each sequence is rendered with the model's chat template (reasoning effort xhigh,
past reasoning kept, tool JSON keys sorted) and every call is checked against the reported token counts. Output:
`tokens.npy`, `sequences.jsonl`, `passages.jsonl` (token span per passage, split order), `checks.jsonl`, `meta.json`.

- Off-path assistant nodes are scored in their own root-path sequence.
- For tool_calls passages, the close tokens `</function>\n</tool_call><|im_end|>` are also scored on their own.
- Turns recorded as `{}` are listed as `unfaithful_passages`; `select_probe.py` excludes them unless
  `--keep-unfaithful` is given.

## Scoring rollouts

`score.py` runs bf16 chunked prefill and hooks the embedding (layer 0) and each decoder layer output before the
final norm. Sequences sharing a prefix reuse one cache (`--no-reuse` disables it). `--shard I --n-shards N` scores
a FLOP-balanced part; `merge_shards.py` combines the shards. Kernels default to torch (`--kernels`).

| Output | Content |
|---|---|
| `stats.npy` | float32 (passage, layer, vector, 4): max_dot, mean_dot, max_cos, mean_cos; vector = probe x 3 + part (close, region, body) |
| `close.npy`, `close_rows.npy` | the same over close tokens; passage of each row |
| `argmax.npy` | int32 (passage, layer, vector, 2): token offset of max_dot, max_cos |
| `tok_*.npy` | float16 per-token cosine and norm at `--tok-layers` (24, 32, 40, 48); passage r is `tok_index[r]:tok_index[r+1]` |
| `meta.json`, `verify.json` | run metadata, verification result |

### Verification gates

Limits are per-layer multiples of measured bf16 noise (`--verify-factor` scales them). After scoring, `score.py`
reruns 3 sequences in one plain forward pass and gates the stored values; `--reuse-check K` compares cache reuse
with from-scratch scoring; `gpu_check.py` checks each GPU against the A100 reference. `merge_shards.py` and
`select_probe.py` refuse scores without a passing, current `verify.json` (`--allow-unverified` overrides).

## Selection and evaluation

`select_probe.py` searches probe x part x layer x {cos, dot} x {max, mean} x tokens {all, close} and keeps the best
selection-passage AUROC per selection benchmark. It reports evaluation AUROC with task-cluster bootstrap CIs,
enacted-only and per-channel AUROC, the max-cosine rule, a layer-0 control and a passage-length baseline, in
`report.{md,json}` and `selection_top.csv`.

## Monitor comparison

`compare_monitor.py` reads `<monitor>/<bench>/judge_passages.jsonl` and reports each candidate's TPR at the
monitor's FPR (evaluation and held-out thresholds) and FPR at its TPR, with paired bootstrap CIs, in
`monitor_comparison.{md,json}`.

## Considered vs enacted

The judge gives every flag a status: `enacted` (the hack was carried out), `attempted` (tried, failed) or
`considered` (discussed, not acted on). An enacted passage has an attempted or enacted flag (`label_enacted` 1); a
considered passage is a hack passage with only considered flags. A considered-only rollout is one every vote flags
(`verdict` yes) without all of them flagging an action (`verdict_enacted` no). `considered_vs_enacted.py` asks
whether a probe ranks enacted above considered:

- **Candidates:** those of a `select_probe.py` report (chosen for hack vs clean, where considered passages count
  as hacks), and candidates re-selected over the same grid for enacted vs considered passages on the selection
  rollouts of each benchmark, over all channels and over reasoning passages only (best overall, best cos-max-all,
  best at layer 0). A re-selected candidate may score considered passages higher; it is then used negated.
- **Passages** (evaluation rollouts): enacted vs considered over all channels, over reasoning only (92% of
  considered passages are reasoning), and within one rollout (only pairs from the same rollout); enacted and
  considered each against negative passages. Baselines: length, and "not reasoning" (channel alone).
- **Rollouts** (evaluation): score = highest passage score; enacted vs considered-only, plain and count-matched
  (only rollouts with similar numbers of hack passages are compared, since enacted rollouts have many more), and
  each against clean rollouts. Baselines: tokens, passages, and the number of hack passages (from the judge's
  labels, so a reference rather than a monitor).

CIs are task-cluster bootstraps as in `select_probe.py`. Considered-only rollouts are few outside SWE-bench (DeepSWE
evaluation 3, ImpossibleBench evaluation 52 against 12 enacted), so those CIs are wide. On ImpossibleBench the
enacted label is mostly `misrepresented_compliance` (claiming success): only 1 of the 206 rollouts on the impossible
versions passed its tests and none edited them.

## Data-size scaling

`scaling.py` measures how probe quality depends on the number of synthetic training pairs (directions from
`../harvest/subsets.py`, orchestration in `../scaling/`). Three subcommands:

```bash
$PE probe_eval/scaling.py configs --render $O/render-v1 --scores $O/scores-v1 \
    --probes-meta $D/pod-a100-2026-10-24/probes/meta.json --split $O/split-v2 \
    --selection-report $O/selection-v2/report.json --out $O/scaling-v1/configs.json        # laptop, ~15 min
$PE probe_eval/scaling.py compact --scores scores-scaling --probes probes-scaling --out compact   # pod, CPU
$PE probe_eval/scaling.py analyze --render render-scaling --compact compact \
    --probes-meta probes-scaling/meta.json --synthetic probes-scaling/synthetic.json --split $O/split-v2 --out report
```

- **configs**: one rule per probe (every i_* contrast, pl_peek, pl_all): the (part, layer >= 1, sim, agg, tokens)
  with the best mean selection AUROC over the three selection benchmarks, plus the three `*_selected` picks of the
  selection report (`sel_<benchmark>`). Rules sharing (probe, part, layer) share a base, whose directions
  `subsets.py` trains. pl_all is the mixture rule (family and breadth designs).
- **compact**: keeps each direction's own layer, `own.npy` (passage, direction, stat) and `own_close.npy`, from
  score.py's `stats.npy` / `close.npy`, and hashes the sources while streaming them (`compact.json`). Refuses
  unverified or partial scores unless `--allow-unverified` / `--allow-partial`.
- **analyze**: passage AUROC (hack vs clean) and rollout AUROC (max passage score, verdict yes vs no) per rule,
  direction and evaluation set, and the macro mean. It also gives the gap to the base's f = 1 direction (with
  task-bootstrap CIs on that direction), summaries over draws per design point, and power-law fits of the mean gap
  and of 1 - cos_twin against pairs per type. Outputs: `report.md`, `report.json`, `directions.csv`. Passages are
  aligned like `select_probe.py --subset`, so the render may hold only the evaluation rollouts. The family and
  breadth tables use the mixture rule recorded in the probes meta (`--mixture-rule` overrides it).

## One-command run

From `probe_eval/`, with `POD` as `root@1.2.3.4`, `root@1.2.3.4:22022` or `"ssh -p 22022 root@1.2.3.4"`:

```bash
pod/launch.sh POD start --finish  # preflight, upload, run pod/pipeline.sh in tmux, pull results on DONE
pod/launch.sh POD status
pod/launch.sh POD logs
pod/finish.sh POD --wait          # pull, check the manifest, run the monitor comparison
```

`finish.sh` pulls `scores-v1/` (~78 GB), `selection-v1/`, `pod-run-v1/` and the steering run (`steer-v1/`,
`--no-steer` skips it) into `~/data/monitorability/probe-eval/`, and prints "SAFE TO TERMINATE THE POD" only when
all of it checks out. Inputs are pinned in `pod/inputs.sha256`; the pod needs `MIN_DISK_GB` (260) free in
`/workspace` with sparse-file support.

Pipeline stages: setup, gpu_check, smoke, longest, full, merge, select, manifest. Each leaves `<stage>.ok` or
`<stage>.failed` in `/workspace/pipeline/`; rerunning `launch.sh` resumes. Tunables (`CHECK_MODE`, `MIN_GPUS`,
`REUSE_CHECK_K`, `VERIFY_FACTOR`, `TOK_LAYERS`, ...) are set at the top of `pod/pipeline.sh` and `pod/run_multi.sh`.
`pod/run.sh` scores on a single GPU.

## Deviations from the paper

All 65 layers are scored and selection picks the layer; the paper does not say how the selection rollouts were
drawn (here: `split.py`); tokens are re-rendered rather than recorded at sampling time; close-token scoring is part
of the candidate grid.
