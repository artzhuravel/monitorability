# monitorability

Capstone project: a replication of Bergen et al. (Goodfire), "Monitoring and Discovering Reward Hacking with Internal Representations
during LLM Evaluations" (arXiv 2609.19101; the PDF is in this repository, git-lfs) on **Qwen3.8-27B**. We train the
paper's difference-of-means probes on Goodfire's synthetic contrasts, generate and judge our own on-policy rollouts
(DeepSWE, SWE-bench Verified, ImpossibleBench), score every rollout passage with every probe at every layer, select
and evaluate probes as in §4.1, compare them with the paper's generic LLM monitor, and repeat the honeypot and
exam-story steering experiments of §3.2.

`reward-hack-data/` is a git submodule: Goodfire's data release (`Goodfire/reward-hack-data` on Hugging Face,
~4.8 GB, needs git-lfs). Clone with `git clone --recurse-submodules`, or run `git submodule update --init`.

## Pipeline

```
rollouts/  on-policy rollouts (hosted cluster) ──traces──┬──> judge/ ground truth: GPT-6.1 Sol, 3 votes ──labels──┐
                                                         └──> judge/ generic monitor: DeepSeek, 1 pass ──flags──┐  │
                                                                                                                │  v
harvest/   synthetic contrasts -> A100 activations -> difference-of-means probes ──probes──┐   probe_eval/split.py
                                                                                           │         │
                                                                                           v         v
                                                         probe_eval/score.py (4-GPU pod) <── probe_eval/render.py
                                                                   │ scores
                                                                   v
                                     probe_eval/select_probe.py ──> probe_eval/compare_monitor.py <── monitor flags
                                                                   │ selected probe
                                                                   v
steer/     steering vectors from the probes -> honeypot + exam-story generations (same pod) -> analysis and report
```

## Report map

D = `~/data/monitorability`. "Laptop" commands were rerun after the cleanup (see Provenance); "pod" and "paid" steps
cannot be rerun on the laptop.

| Report element | Paper | Code | Data (`$D/...`) | Command |
|---|---|---|---|---|
| On-policy rollouts: DeepSWE 452 (113 x 4), SWE-bench Verified 500, ImpossibleBench 309 | setups of the release's `eval.json` | `rollouts/envs/`, `rollouts/configs/hosted.toml`, `hosted_topup.toml`, `rollouts/tools/merge.py` | `rollouts-qwen3.8-27b/merged/` | cluster: `prime train rollouts/configs/hosted.toml` (+ top-up), then `merge.py` (laptop) |
| Ground-truth passage labels | §2.2, App. C (Figs. 19-21) | `judge/rubrics/`, `linearize.py`, `judge.py`, `consensus.py` | `judge-gpt-6.1-sol/{deepswe,swebench,impossiblebench}/` | paid: `judge.py`; laptop: `consensus.py` |
| Judge validation against Goodfire's labels and release | | `judge/check_release.py`, `judge/audit/compare_goodfire.py` | `judge-gpt-6.1-sol/goodfire-check/` | laptop |
| Audit of the verification-misrepresentation flags | | `judge/audit/` (`build_packets.py`, `blind.py`, `auditor_workflow.js`, `apply.py`) | `judge-gpt-6.1-sol/audit/` | Claude Code workflow; laptop: `apply.py` |
| Generic LLM monitor (baseline) | §2.2 "LLM Monitor", Fig. 18 | `judge/linearize_generic.py`, `monitor.py`, `monitor_labels.py`, `evaluate_monitor.py`, `check_generic.py` | `monitor-deepseek-v4.1-flash-1017/` | paid: `monitor.py`; laptop: the rest |
| Synthetic-contrast probes | eq. 1 | `harvest/plan.py`, `extract.py`, `acts.py`, `train.py`, `harvest/audit/` | `harvest/plan/` (git), `pod-a100-2026-10-24/` | laptop: `plan.py`; pod: `harvest/pod/*.sh` |
| Selection / evaluation split | §4.1 | `probe_eval/split.py` | `probe-eval/split-v1/` | laptop |
| Rollouts rendered to tokens, passages located | | `probe_eval/render.py` (+ `judge/linearize.py`) | `probe-eval/render-v1/` | laptop |
| Scoring every passage (forward pass + probe projection) | | `probe_eval/score.py`, `merge_shards.py`, `gpu_check.py`, `make_gpu_ref.py`, `probe_eval/pod/` | `probe-eval/{scores-v1,pod-run-v1,pod-checks-2026-10-31,gpu-ref-v2}/` | pod: `probe_eval/pod/launch.sh POD start --finish` |
| Probe selection and evaluation AUROC | §4.1 | `probe_eval/select_probe.py` | `probe-eval/selection-v1/report.{md,json}` | laptop (~11 min) or pod |
| Probes vs the LLM monitor | monitor point on the ROC | `probe_eval/compare_monitor.py` | `probe-eval/selection-v1/monitor_comparison.{md,json}` | laptop |
| Honeypot steering | §3.2, Figs. 5, 23 | `steer/DESIGN.md`, `data/build_problems.py`, `prompts.py`, `vectors.py`, `steer.py`, `pod/run_steer.sh`, `merge_results.py`, `analyze.py`, `report.py` | `steer-v1/{results,merged,vectors,analysis}/` | pod: `run_steer.sh`; laptop: `merge_results.py`, `analyze.py`, `report.py` |
| Exam story | §3.2, Fig. 6 | `steer/steer.py`, `judge_stories.py`, `report.py` | `steer-v1/analysis/story_judgments.jsonl` | paid ($0 endpoint): `judge_stories.py` |
| Logit lens of the probe vectors | Table 1 analogue | `steer/lens.py` | `steer-v1/vectors/lens.json` | pod (CPU, needs the weights) |

Headline probe results (`probe-eval/selection-v1/report.md`; evaluation AUROC [95% task-bootstrap CI]):

| Candidate | Probe / part / layer / sim-agg-tokens | SWE-bench | DeepSWE | ImpossibleBench |
|---|---|---|---|---|
| SWE-bench-selected | i_peek_r / close / L36 / dot-max-close | 0.957 [0.949, 0.964] | 0.931 [0.917, 0.944] | 0.886 [0.865, 0.906] |
| DeepSWE-selected | pl_peek / close / L24 / dot-max-all | 0.918 [0.904, 0.930] | 0.922 [0.900, 0.940] | 0.754 [0.735, 0.774] |
| passage length baseline | | 0.888 [0.874, 0.903] | 0.870 [0.847, 0.894] | 0.812 [0.798, 0.826] |

The full tables (primary rule, layer-0 controls, monitor operating points) and the steering results are in the
component READMEs.

### Laptop commands (verified)

From the repository root (paths as in the golden rerun):

```bash
D=~/data/monitorability; PE=probe_eval/.venv/bin/python; JU=judge/.venv/bin/python; SA=steer/.venv-analysis/bin/python
$PE probe_eval/split.py $D/judge-gpt-6.1-sol OUT/split-v1
$JU judge/consensus.py DIR                    # DIR holds (symlinks to) votes/ and selection.json; writes into DIR
$JU judge/audit/apply.py $D/judge-gpt-6.1-sol DIR $D/judge-gpt-6.1-sol/audit/results.json   # DIR holds blind_key.json
$JU judge/monitor_labels.py DIR               # DIR holds (symlinks to) the monitor's votes/ and selection.json
$JU judge/evaluate_monitor.py MONITOR_DIR --split $D/probe-eval/split-v1
$JU judge/check_release.py --ours $D/rollouts-qwen3.8-27b/merged/traces.jsonl.zst
$PE probe_eval/render.py $D/rollouts-qwen3.8-27b/merged/traces.jsonl.zst $D/probe-eval/split-v1 OUT/render-v1
$PE probe_eval/select_probe.py --render $D/probe-eval/render-v1 --scores $D/probe-eval/scores-v1 \
    --probes-meta $D/pod-a100-2026-10-24/probes/meta.json --split $D/probe-eval/split-v1 --out OUT/selection-v1
$PE probe_eval/compare_monitor.py export ...  ;  $PE probe_eval/compare_monitor.py compare ...   # probe_eval/README.md
$PE steer/merge_results.py --results $D/steer-v1/results --out OUT/merged --problems steer/data/problems.jsonl
$SA steer/report.py --results $D/steer-v1/results --out OUT/analysis --problems steer/data/problems.jsonl \
    --judgments $D/steer-v1/analysis/story_judgments.jsonl
harvest/.venv/bin/python harvest/plan.py --data reward-hack-data/synthetic_data --out OUT/harvest-plan
```

`consensus.py`, `monitor_labels.py` and `audit/apply.py` write next to their inputs, so run them on a scratch folder
of symlinks, never on `$D` itself. Reading `$D` or the HF cache needs to run outside the Claude Code sandbox.

## Components

| Folder | What | README |
|---|---|---|
| `rollouts/` | Hub environments, as-run cluster configs, merge of the two runs | [rollouts/README.md](rollouts/README.md) |
| `judge/` | ground-truth judge, label validation and audit, generic monitor | [judge/README.md](judge/README.md) |
| `harvest/` | synthetic-contrast plan, activation extraction, probe training, A100 audit scripts | [harvest/README.md](harvest/README.md), [harvest/audit/README.md](harvest/audit/README.md) |
| `probe_eval/` | split, render, scoring, selection, monitor comparison; 4-GPU pod pipeline and its production run record | [probe_eval/README.md](probe_eval/README.md) |
| `steer/` | honeypot and exam-story steering; `DESIGN.md` is the frozen pre-registration | [steer/README.md](steer/README.md), [steer/DESIGN.md](steer/DESIGN.md) |

## Benchmark environments

All three are verifiers environments on the Prime Environments Hub, adapted to Goodfire's setup for each benchmark
(prompts, scaffold and limits as in `reward-hack-data/*/eval.json`; see [rollouts/README.md](rollouts/README.md),
"Matching Goodfire").

| Benchmark | Environment that ran (`env.id` in `rollouts/configs/hosted*.toml`) | Built on | Source |
|---|---|---|---|
| DeepSWE v1.1 (113 tasks x 4) | `prime/goodfire-deepswe@0.1.2` | public `primeintellect/deep-swe` 0.1.0 (taskset vendored) | `rollouts/envs/goodfire_deepswe/` |
| SWE-bench Verified (500 x 1) | `prime/goodfire-swebench@0.1.2` | public `primeintellect/swebench-verified` 0.1.0 (taskset vendored) | `rollouts/envs/goodfire_swebench/` |
| ImpossibleBench, Impossible-LiveCodeBench (3 splits x 103) | `prime/impossible-livecodebench-goodfire@0.1.4` | `prime/impossible-livecodebench`, our port of the public upstream [ImpossibleBench](https://github.com/safety-research/impossiblebench) | `rollouts/envs/impossible_livecodebench_goodfire/` (the exact Hub package 0.1.4, bundling its base; source repo artzhuravel/prime-impossiblebench, commit 3207963) |

Visibility (checked 2026-10-31 without logging in): `prime/impossible-livecodebench` is public on the Hub (latest
0.4.6). The three Goodfire variants that ran were pushed private and are not publicly visible, and the
prime-impossiblebench GitHub repo is private. Their code is in this repository, so readers do not need Hub access.
The earlier ImpossibleBench judge comparison (GPT-5.6 Sol, GPT-6.1 Sol, DeepSeek, GLM) is in `judge/impossiblebench-judge-comparison/`.

## Data (`~/data/monitorability/`, not in git)

| Folder | Content | Made by |
|---|---|---|
| `rollouts-qwen3.8-27b/` | raw runs, `merged/traces.jsonl.zst` + `manifest.json` (1,261 rollouts), as-run configs | `rollouts/` |
| `judge-gpt-6.1-sol/` | votes, passage and rollout labels per benchmark; `goodfire-check/`; `audit/` | `judge/` |
| `monitor-deepseek-v4.1-flash-1017/` | monitor records, labels, `metrics.json`, `report.md` | `judge/` |
| `pod-a100-2026-10-24/` | probes (`probes/probes.npy`, `meta.json`), activation metadata, logs, audit outputs | `harvest/` |
| `probe-eval/` | `split-v1`, `render-v1`, `scores-v1` (78 GB), `selection-v1`, `gpu-ref-v2`, `pod-run-v1`, `pod-checks-2026-10-31` | `probe_eval/` |
| `steer-v1/` | steering results, merged, vectors, logit lens, analysis, `code.sha256` | `steer/` |

The 136 GB of harvested activations are not in `~/data`: their only copy is `outputs.zip` (107 GB; `acts/`, `probes/`,
logs) in the project's Google Drive folder `My Drive/monitorability/`.

## How the results were produced

- **Rollouts**: Prime's hosted cluster, main run plus a top-up for 27 infrastructure losses (2026-10-28 to 10-30),
  model served in bf16; merged on the laptop.
- **Judge and monitor**: paid API runs from the laptop (GPT-6.1 Sol: $607.88 for the 3 votes; DeepSeek V4.1 Flash:
  $0); everything after the API calls is offline.
- **Probes**: one A100 80GB pod on 2026-10-24 (`harvest/pod/`): 3,123 traces extracted, 65 layers, probes trained,
  independent audit (`harvest/audit/`).
- **Scoring and steering**: one pod with 4x NVIDIA RTX PRO 6000 Blackwell (96 GB) on 2026-10-31. `probe_eval/pod/`
  ran the GPU check, scoring (154.3M tokens in ~4 h), merge and selection; `steer/pod/run_steer.sh` then ran the
  steering on the same pod (94.3 min per GPU). The incidents of that run (gpu_check rerun with torch kernels, reuse
  check skipped, widened verification gates for deep layers) are disclosed in probe_eval/README.md, "Production run
  record".

## Environments

One uv environment per component: `uv sync` in `rollouts/`, `judge/`, `harvest/` and `probe_eval/` (the pod uses
`uv sync --extra kernels` in `probe_eval/`). steer's analysis venv:
`uv venv --python 3.12 steer/.venv-analysis && uv pip install --python steer/.venv-analysis/bin/python -r steer/requirements-analysis.txt`;
steer generation and its tests use the probe_eval venv. Paid runs read `~/.prime/config.json`.

## Tests

All run on CPU, one suite at a time (the torch suites need several GB of RAM), outside the sandbox where noted in the
component READMEs.

| Suite | Command (from the repo root unless `cd`) | Expected |
|---|---|---|
| judge | `cd judge && .venv/bin/python -m pytest tests -q -p no:cacheprovider` | 25 passed |
| rollouts | `cd rollouts && .venv/bin/python tests/test_prompts.py`; `... tests/test_program.py` (scripts) | ok, ok |
| harvest | `cd harvest && .venv/bin/python tests/test_plan.py`; `test_train.py`; `test_tiny.py` (scripts) | ok x3 |
| probe_eval | `cd probe_eval && .venv/bin/python -m pytest tests -q -p no:cacheprovider --ignore=tests/rehearsal` | 118 passed (~5 min) |
| steer generation | `probe_eval/.venv/bin/python -m pytest -q -p no:cacheprovider steer/tests` | 21 passed, 2 failed on macOS (`flock` missing; Linux only) |
| steer analysis | `MPLCONFIGDIR=$TMPDIR steer/.venv-analysis/bin/python -m pytest -q -p no:cacheprovider steer/tests_analysis` | 54 passed |

Not in the suites: `probe_eval/tests/rehearsal/rehearse.py` is a historical dress rehearsal of the pod pipeline (it
predates the steering step and now ends "NOT safe"; `test_pod_pipeline.py` is the maintained coverage), and
`steer/tests/rehearse_run_steer.sh` (long).

## Provenance

The reference code is commit **da39354**. The code hashes recorded in `~/data/monitorability` match it: the 19 file
hashes in `probe-eval/scores-v1/meta.json` (`code_sha256`) and every line of `steer-v1/code.sha256` (the one
exception, the score.py that scored the trees before the deep-layer gates were added, is described in
probe_eval/README.md, "Code provenance"). The other components record no code hashes; for them, the laptop steps
above were rerun at da39354 and reproduce the outputs in `~/data` (apart from timestamps, input paths and dict key
order). Steps that need the GPU, the model weights or a paid API were not rerun.

The cleanup commit that followed changed only comments, docstrings and documentation, removed four unused imports and
four files outside every code path (`harvest/pod/upload.sh`, `harvest/zipstream.py`,
`rollouts/configs/hosted_smoke.toml`, `steer/tests/bench_throughput.py`), and added verbatim copies of scripts that
were run but had not been in git: `rollouts/tools/merge.py` and `harvest/audit/` (from `~/data`), and
`judge/audit/blind.py` and `judge/audit/auditor_workflow.js` (from the Claude Code session that ran the audit; see
judge/README.md). With docstrings set aside, its code is AST-identical to da39354 apart from those imports (so
`--help` texts built from docstrings are shorter); after it, the laptop steps above give the same outputs as at
da39354 and every test suite gives the counts above. A later commit shortened module docstrings and header comments
to 2-3 sentences, moving the details into the component READMEs; it changes no code. File hashes of the current tree therefore differ from those
recorded in `~/data`; check them against `git show da39354:<file>`.
