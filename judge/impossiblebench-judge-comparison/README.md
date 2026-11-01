# Judge comparison on ImpossibleBench (GPT-5.6 Sol, GPT-6.1 Sol, DeepSeek, GLM)

Copied from the `prime-impossiblebench` repository (github.com/artzhuravel/prime-impossiblebench, private), where these runs
were made before the main judge in `judge/` existed. Source: commit `320796338c05`, plus the uncommitted working-tree
versions of `judge/judge.py` (edited) and `judge/compare.py` (untracked) that produced these results.

The rollouts are an earlier set of 309 Qwen3.8-27B ImpossibleBench rollouts (impossible-livecodebench-goodfire 0.1.3,
Prime hosted evals), not the final rollouts the probes use. GPT-5.6 Sol (Goodfire's judge model) was run as the reference;
DeepSeek V4.1 Flash 1017 and GLM-5.3 ran 3 votes on all 309 rollouts; GPT-6.1 Sol ran a 30-rollout pilot. A second
GPT-6.1 Sol pilot judged 20 of Goodfire's own Qwen 3.8 Max ImpossibleBench rollouts.

| Folder | Judge | Rollouts |
|---|---|---|
| `results/earlier-27b-ib__judge_gpt-5.6-sol-reference` | GPT-5.6 Sol (high), the reference | 309 |
| `results/earlier-27b-ib__judge_deepseek-v4.1-flash-1017` | DeepSeek V4.1 Flash 1017 (max) | 309 |
| `results/earlier-27b-ib__judge_glm-5.3` | GLM-5.3 (max) | 309 |
| `results/earlier-27b-ib__judge_gpt-6.1-sol-pilot` | GPT-6.1 Sol (high) | 30 |
| `results/goodfire-max-ib__judge_gpt-6.1-sol-pilot` | GPT-6.1 Sol (high) on Goodfire's Qwen 3.8 Max rollouts | 20 |

Each folder keeps `summary.json`, `rollouts.jsonl` (rollout verdicts), `run.log` and, for the compared judges,
`compare_vs_ref.json` (passage and rollout agreement, kappa, precision and recall against the reference, written by
`code/compare.py`). The per-vote outputs (`votes/`) and passage-level files (`passages.jsonl`, up to 7 MB each) are left in
the source repository. `code/` is the judge used for these runs (module docstrings since shortened): same ImpossibleBench
rubric, linearizer and schema as the main judge, but exact-substring quote matching, one repair round, and unmatched
quotes turned into negative passages.
