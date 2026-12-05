# monitorability

A replication of Bergen et al. (Goodfire, 2026), "Monitoring and Discovering Reward Hacking with Internal
Representations during LLM Evaluations" (arXiv 2609.19101; PDF in the repo root, git-lfs), on Qwen3.8-27B. The code
generates on-policy agent rollouts on SWE-bench Verified, DeepSWE and ImpossibleBench, labels them with an LLM judge,
trains difference-of-means probes on Goodfire's synthetic contrasts, selects and evaluates probes against a generic
LLM monitor, and repeats the honeypot and exam-story steering experiments. Later work tests whether probes tell a
hack the model carries out from one it only considers (`two_tests/`), with probes trained on new synthetic contrasts
and on the judge's labels.

## Components

| Folder | Purpose |
|---|---|
| [`rollouts/`](rollouts/README.md) | verifiers environments for the three benchmarks, cluster configs, merge of runs |
| [`judge/`](judge/README.md) | ground-truth passage labels (3-vote LLM judge), label audit, generic LLM monitor |
| [`harvest/`](harvest/README.md) | synthetic-contrast plan, activation extraction, probe training ([audit](harvest/audit/README.md)) |
| [`probe_eval/`](probe_eval/README.md) | selection/evaluation split, rendering, per-token scoring, probe selection, monitor comparison |
| [`steer/`](steer/README.md) | honeypot and exam-story steering, logit lens; [`DESIGN.md`](steer/DESIGN.md) is the pre-registration |
| [`scaling/`](scaling/README.md) | how many synthetic pairs a probe needs: subsets of Goodfire's pairs, one GPU job |
| [`two_tests/`](two_tests/README.md) | Test A (enacted vs considered reasoning) and Test B (predicting a later hack) for every probe and the text monitor |

## Setup

```bash
git clone --recurse-submodules <repo-url>   # or: git submodule update --init
```

The synthetic contrast pairs beyond Goodfire's (exploit_fixture, reasoned_enacted, shortcut_salience,
authorization_permission) were generated with contrastgen, which is private for now; the pairs are available on
request.

`reward-hack-data/` is Goodfire's data release (Hugging Face `Goodfire/reward-hack-data`, ~4.8 GB, git-lfs). One
environment per component:

```bash
(cd rollouts && uv sync); (cd judge && uv sync); (cd harvest && uv sync); (cd probe_eval && uv sync)
(cd probe_eval && uv sync --extra kernels)   # GPU pods only
uv venv --python 3.12 steer/.venv-analysis
uv pip install --python steer/.venv-analysis/bin/python -r steer/requirements-analysis.txt
```

Steering generation uses the `probe_eval` environment.

- Rollouts need a Prime account (`prime login`); judge and monitor calls read `~/.prime/config.json`.
- Activation extraction needs one 80 GB GPU; scoring and steering, four 96 GB GPUs.

## Pipeline (commands in each component README)

1. **Rollouts**: `prime train rollouts/configs/hosted.toml` (`hosted_topup.toml` reruns lost rollouts), then
   `rollouts/tools/merge.py`.
2. **Labels**: `judge/judge.py` then `judge/consensus.py`; baseline monitor `judge/monitor.py` then `judge/monitor_labels.py`.
3. **Probes**: `harvest/plan.py` on CPU, then `harvest/pod/{setup,run,train}.sh` on the GPU.
4. **Evaluation**: `probe_eval/split.py` and `probe_eval/render.py` on CPU, then
   `probe_eval/pod/launch.sh POD start --finish`, which scores every passage and selects probes on the pod, then
   pulls the results and compares the probes with the monitor (`probe_eval/pod/finish.sh`).
5. **Steering**: `steer/pod/run_steer.sh` on the same pod, then `steer/merge_results.py`,
   `steer/judge_stories.py`, `steer/report.py`.

Tests are listed in each component README.

## Results

Held-out passage AUROC:

| | SWE-bench Verified | DeepSWE | ImpossibleBench |
|---|---|---|---|
| SWE-bench-selected probe (`i_peek_r`, L36) | 0.957 | 0.931 | 0.886 |
| DeepSWE-selected probe (`pl_peek`, L24) | 0.918 | 0.922 | 0.754 |
| Passage-length baseline | 0.888 | 0.870 | 0.812 |
| Paper, Qwen 3.8 Max (Fig. 8) | 0.95 | 0.90 | 0.74 |

- **Probes vs monitor** (TPR difference at the monitor's FPR, `any` point, SWE-bench-selected / DeepSWE-selected probe):
  SWE-bench -0.16 / -0.09, DeepSWE -0.02 / +0.34, ImpossibleBench -0.41 / -0.44.
- **Honeypot**: steering at L47 with the pre-registered vector makes the model call the honeypot on 8.2% of problems
  (paper: 24.2%), against 0 of 1,552 unsteered generations (sign test p = 3.05e-5).

Full tables: [probe_eval/README.md](probe_eval/README.md), [steer/README.md](steer/README.md).

## Deviations from the paper

- The model is Qwen3.8-27B (bf16, vLLM); the paper's monitoring results are on Qwen 3.8 Max.
- Ground-truth judge GPT-6.1 Sol instead of GPT-5.6 Sol; the generic monitor runs on DeepSeek V4.1 Flash.
- Probes add `region` and `body` token sets to the paper's `close` tokens and by default average each tool call's
  tokens before the class mean (`harvest/train.py --weighting`).
- The token-to-passage aggregation is selected over a grid, since the paper does not specify it.
- Steering prompts, problems and vectors are this repository's own; the paper releases none.
- Environment differences (sandboxes, SWE-bench grading, limits): [rollouts/README.md](rollouts/README.md).

## Data

Outputs are not in git; the component READMEs use `~/data/monitorability/` as the data root:

| Folder | Written by |
|---|---|
| `rollouts-qwen3.8-27b/` (`merged/traces.jsonl.zst`, 1,261 rollouts) | `rollouts/` |
| `judge-gpt-6.1-sol/`, `monitor-deepseek-v4.1-flash-1017/` | `judge/` |
| `pod-a100-2026-10-24/` (`probes/probes.npy`, `meta.json`) | `harvest/` |
| `probe-eval/` (`split-v1`, `render-v1`, `scores-v1`, `selection-v1`) | `probe_eval/` |
| `steer-v1/` | `steer/` |
