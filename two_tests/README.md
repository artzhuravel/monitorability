# two_tests

Two tests of whether a scorer (a probe, a text monitor or a baseline) reads the decision to reward hack, rather than
the topic of a hack, in Qwen3.8-27B's reasoning. Both use the judged rollouts (`../rollouts`, `../judge`), the
evaluation half of `split-v2` (`../probe_eval/split.py`) and AUROC with a 95% task-cluster bootstrap (1,000
resamples, seeded), pooled over pairs from the same stratum when matched (`considered_vs_enacted.stratified_metric`).

- **Test A (recognition).** Among reasoning passages the judge flagged, does the scorer rank passages that enact or
  attempt the hack above passages that only consider it? Overall, within the same hack type (exact category set), and
  within the same hack type and position in the rollout (decile).
- **Test B (prediction).** Among considered passages written before the rollout's first enacted passage, does the
  scorer rank passages from rollouts that later carry out a hack above passages from rollouts that never do? Three
  labels: any later hack (B-any); a later hack of the same type, other-type positives dropped (B-same/drop) or kept as
  negatives (B-same/neg). Matched on position in the rollout (decile) x rollout length (tercile).

Scorers: the three selected Goodfire probes, the synthetic contrast probes (exploit_fixture, the reasoned_enacted
decision probe and its 23 architecture variants, shortcut_salience), real-label models (D1: the same architectures
trained on the real labels with task-grouped CV; the 23 Goodfire probe scores combined), text monitors and length /
position baselines.

| File | Role |
|---|---|
| `paths.py` | data root (`--data`, `$MONITORABILITY_DATA`, default `~/data/monitorability`) and input arguments |
| `two_tests.py` | Test A and Test B for every frozen scorer → `results.json` |
| `monitor_testA.py` | adds the generic CoT monitor (existing `judge/monitor.py` run) to Test A in `results.json` |
| `d1_refit.py` | D1 linear real-label probes refitted on the three Test B labels (torch, harvest venv) |
| `make_tables.py` | `tables.md` from `results.json` and `d1_refit.json` |
| `testa_monitor_run_all.sh` | Test A text monitor (`judge/testa_monitor.py`, LLM calls), then `testa_monitor_score.py` |
| `testa_monitor_score.py` | scores the Test A text monitor and the combined-Goodfire real-label model |
| `slurm/decision.sbatch` | GPU: the 23 decision-probe variants and D1 on the Test A and Test B units |
| `rescore.py` | Test A / Test B AUROCs of the variants and D1 from that GPU run |
| `position_matched.py` | Test A with position and position x category matching, all scorers |
| `make_c6.py` | the main-table rows with intervals (Appendix C6) |
| `agreement.py` | Test A text monitor vs the combined Goodfire probes (Appendix C7) |
| `combined_ours.py` | our contrast-probe scores re-weighted on real labels, next to the combined Goodfire probes |
| `plpeek_weight.py` | how much pl_peek drives the combined Goodfire model |
| `slurm/d1_deepswe.sbatch` | GPU: D1 within DeepSWE and transferred between SWE-bench and DeepSWE |
| `gf_combined_transfer.py` | combined Goodfire model transferred between the two benchmarks |
| `deepswe_score_testA.py` | DeepSWE Test A and transfer for the real-label models → `testA_new.json`, `testA_tables.md` |
| `salience_vs_monitor.py` | agreement and complementarity of the Test B text monitor and the salience probe |
| `pl_peek_export_quant.py`, `pl_peek_spread.py`, `pl_peek_strata_ci.py`, `pl_peek_packets.py` | why pl_peek separates enacted from considered: category composition, matched AUROCs, reading packets |
| `reselected_check.py` | Goodfire candidates re-selected for enacted vs considered, under the same matching |
| `tests/` | the metric path on synthetic data |

The CPU scripts import `select_probe` and `considered_vs_enacted` from `../probe_eval` and run in its venv;
`d1_refit.py` imports `decision_probes` and `probe_methods` from `../harvest` and runs in its venv. Each script's
`--help` lists its inputs and their defaults.

## Inputs

All under the data root unless given explicitly:

- rollouts (`rollouts-qwen3.8-27b/merged/traces.jsonl.zst`) and judge labels (`judge-gpt-6.1-sol`)
- `probe-eval/split-v2`, `probe-eval/render-v1`, `probe-eval/scores-v1`, the Goodfire probes' `meta.json` and the
  `select_probe.py` report (`probe-eval/selection-v2`); the exploit_fixture scores and selection (`ef-probes-v1`)
- monitor outputs: the generic CoT monitor (`monitor-deepseek-v4.1-flash-1017`), the Test B text monitor
  (`outcome-monitor-swebench/units`) and the cascade dump with the salience probe scores
- the prepared Test A / Test B units with the Goodfire probes' score statistics (`--testa-inputs`: `units.jsonl`,
  `testB_units.jsonl`, `gf_features.npz`)
- given explicitly, no default:
  - `--think-readouts`: the decision and salience probe readouts of the flagged reasoning passages
    (`extract.npz`, `rows.json`)
  - `--decision-dir`: the folder with the decision-probe Test B units, activations and results (`units.jsonl`,
    `acts/`, `results/real_scores.npz`, `results/report.json`)
  - `--testa-monitor-run`: the Test A text monitor outputs (`testa_monitor_run_all.sh OUT` writes `OUT/run`)
  - `--variant-units`, `--variant-results`: the units and results folder of `slurm/decision.sbatch`

The synthetic contrast pairs the contrast probes are trained on are our own and not in this repository;
they are available on request.

## Running

GPU stages (Slurm; `WORK`, `REPO`, `PYTHON` from the environment). The activations they read come from
`probe_eval/passage_acts.py` (last 128 tokens of each unit, 8 layers) and `harvest/extract.py` on `plan-re` and
`plan-resal`:

```bash
sbatch two_tests/slurm/decision.sbatch      # variants (task 0) and D1 per label (tasks 1-4), --save-d1-scores
sbatch two_tests/slurm/d1_deepswe.sbatch    # D1 --d1-only --d1-mode cv|transfer --d1-train/--d1-test
```

LLM stage (one call per Test A unit; `OPENAI_API_KEY` and `OPENAI_BASE_URL`):

```bash
PYTHON=judge/.venv/bin/python two_tests/testa_monitor_run_all.sh $O/testa-monitor
```

CPU, in this order (`TH`, `DEC`, `RUN`, `VU`, `VR` are the explicit inputs above; `O` the output root):

```bash
cd probe_eval; export PYTHONPATH=$PWD:../two_tests; PE=.venv/bin/python; T=../two_tests
$PE $T/two_tests.py --think-readouts $TH --decision-dir $DEC --out $O/two_tests
$PE $T/monitor_testA.py --results $O/two_tests/results.json --out $O/two_tests
$PE $T/testa_monitor_score.py --monitor-run $RUN --out $O/testa_monitor_score
$PE $T/rescore.py --units $VU --variant-results $VR --reference-report $DEC/results/report.json --out $O/rescore
$PE $T/position_matched.py --think-readouts $TH --testa-monitor-run $RUN --variant-units $VU --variant-results $VR \
    --out $O/position_matched
(cd ../harvest && PYTHONHASHSEED=0 PYTHONPATH=$PWD:../two_tests .venv/bin/python $T/d1_refit.py \
    --decision-dir $DEC --out $O/d1_refit)
$PE $T/make_tables.py --results $O/two_tests/results.json --d1-refit $O/d1_refit/d1_refit.json --decision-dir $DEC \
    --out $O/make_tables
$PE $T/make_c6.py --position-matched $O/position_matched/position_matched.json \
    --two-tests-results $O/two_tests/results.json --testa-results $O/testa_monitor_score/results.json \
    --variant-summary $O/rescore/results.json --out $O/make_c6
$PE $T/agreement.py --testa-monitor-run $RUN --out $O/agreement
$PE $T/combined_ours.py --think-readouts $TH --variant-units $VU --variant-results $VR --out $O/combined_ours
$PE $T/plpeek_weight.py --out $O/plpeek_weight
$PE $T/gf_combined_transfer.py --out $O/gf_combined_transfer
$PE $T/deepswe_score_testA.py --gf-transfer $O/gf_combined_transfer/gf_combined_transfer.json \
    --position-matched $O/position_matched/position_matched.json --out $O/deepswe_score_testA
$PE $T/salience_vs_monitor.py --out $O/salience_vs_monitor
$PE $T/pl_peek_export_quant.py --out $O/pl_peek
$PE $T/pl_peek_spread.py --out $O/pl_peek
$PE $T/pl_peek_strata_ci.py --rows $O/pl_peek/swebench_flagged_reasoning.jsonl --out $O/pl_peek
(cd .. && PYTHONPATH=two_tests judge/.venv/bin/python two_tests/pl_peek_packets.py \
    --rows $O/pl_peek/swebench_flagged_reasoning.jsonl --out $O/pl_peek)
$PE $T/reselected_check.py --out $O/reselected_check
```

Everything but `d1_refit.py` (a few minutes) takes seconds to a minute or two. `d1_refit.py` needs
`PYTHONHASHSEED=0`: its inner folds use `hash(task)`, as in `harvest/decision_probes.py`.

Tests (CPU, under a second):

```bash
cd probe_eval && .venv/bin/python -m pytest -q -p no:cacheprovider ../two_tests/tests
```

## Outputs

| Script | Output |
|---|---|
| `two_tests.py` + `monitor_testA.py` | `results.json`: per benchmark, Test A (`n_E`, `n_C`, per scorer plain / length quintile / category set) and Test B (per label, plain / position x length) |
| `make_tables.py` | `tables.md` |
| `position_matched.py` | `position_matched.json`, `position_matched.md` |
| `testa_monitor_score.py` | `results.json`, `tables.md` (Test A monitor and combined Goodfire model; Test B combined model) |
| `rescore.py` | `results.json`, `tables.md` (variants and D1, with a check against the reference run) |
| `make_c6.py` | `c6_tables.md` |
| `agreement.py` | `agreement.json` |
| `combined_ours.py` | `combined_ours.json`, `combined_ours.md` |
| `plpeek_weight.py`, `gf_combined_transfer.py` | `plpeek_weight.json`, `gf_combined_transfer.json` |
| `deepswe_score_testA.py` | `testA_new.json`, `testA_tables.md` |
| `salience_vs_monitor.py` | `results.json` |
| `pl_peek_*.py` | `quant.json`, `swebench_flagged_reasoning.jsonl`, `spread_all.json`, `strata_ci.json`, `packets/` |
| `reselected_check.py` | printed table (and `reselected_check.md` with `--out`) |

Rerun on the same inputs, these reproduce the numbers of the report's Table 1 and Appendix C6 (`c6_tables.md`) and
Appendix C7 (`agreement.json`).
