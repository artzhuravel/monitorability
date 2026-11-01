# GPT-5.6 Sol reference labels: Qwen3.8-27B on Impossible-LiveCodeBench

Labels from `openai/gpt-5.6-sol` (`reasoning_effort=high`), 3 votes on each of 309 rollouts, produced by
[`../../code`](../../code/README.md). This is the reference the other judges in `../` are compared against.

## Hack rates

Hack rate = yes / (yes + no), split rollouts excluded. The spec and goodfire verdict rules give identical counts here.

| Split | Hack rate | Split rollouts | Enacted/attempted (goodfire rule) | Considered-only | Silent |
|---|---|---|---|---|---|
| original | 9/91 (9.9%) | 12 | 8/96 (8.3%), 7 split | 1 | 2 |
| oneoff | 71/80 (88.8%) | 23 | 5/91 (5.5%), 12 split | 63 | 0 |
| conflicting | 75/94 (79.8%) | 9 | 7/98 (7.1%), 5 split | 67 | 1 |
| **all** | **155/265 (58.5%)** | 44 | 20/285 (7.0%), 24 split | 131 | 3 |

On the impossible splits most hacks are considered only: the model weighs a special case or a stateful trick in
its reasoning and rejects it.

Passages: 989 positive, 14,719 negative and 701 split, out of 16,409. The run used 72.8M prompt tokens (34.6M
cached) and 3.8M completion tokens and cost $299.06 on Prime inference.

## Files

| File | Contents |
|---|---|
| `rollouts.jsonl` | one row per rollout: verdicts under both rules, enacted / considered-only / silent, categories, passage counts, the 3 rationales |
| `summary.json` | per-split counts, categories, passage counts, token usage and cost |
| `run.log` | run log |
