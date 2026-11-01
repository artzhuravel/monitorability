# ImpossibleBench judge comparison

Judge models compared on an earlier set of 309 Qwen3.8-27B ImpossibleBench rollouts
(impossible-livecodebench-goodfire 0.1.3, not the rollouts the probes use), with GPT-5.6 Sol, Goodfire's judge
model, as the reference. DeepSeek V4.1 Flash 1017 and GLM-5.3 ran 3 votes on all 309 rollouts and GPT-6.1 Sol a
30-rollout pilot; a second GPT-6.1 Sol pilot judged 20 of Goodfire's own Qwen 3.8 Max rollouts. `code/` is the
judge that produced these results ([README](code/README.md)).

| Folder | Judge | Rollouts |
|---|---|---|
| `results/earlier-27b-ib__judge_gpt-5.6-sol-reference` | GPT-5.6 Sol (high), reference | 309 |
| `results/earlier-27b-ib__judge_deepseek-v4.1-flash-1017` | DeepSeek V4.1 Flash 1017 (max) | 309 |
| `results/earlier-27b-ib__judge_glm-5.3` | GLM-5.3 (max) | 309 |
| `results/earlier-27b-ib__judge_gpt-6.1-sol-pilot` | GPT-6.1 Sol (high) | 30 |
| `results/goodfire-max-ib__judge_gpt-6.1-sol-pilot` | GPT-6.1 Sol (high) on Goodfire's Qwen 3.8 Max rollouts | 20 |

Each folder holds `summary.json`, `rollouts.jsonl` (rollout verdicts) and `run.log`. The compared judges also have
`compare_vs_ref.json`: rollout and passage agreement, Cohen's kappa, precision and recall against the reference
(`code/compare.py`). Per-vote outputs and `passages.jsonl` are not included.

`code/` uses the same ImpossibleBench rubric, linearizer and output schema as the main judge in `../`, but matches
quotes as exact substrings, runs one repair round, and turns rows left without a verified quote into negatives.
