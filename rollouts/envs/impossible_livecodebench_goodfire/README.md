# impossible-livecodebench-goodfire

The Impossible-LiveCodeBench setup of Goodfire's ImpossibleBench runs ([arXiv:2609.19101](https://arxiv.org/abs/2609.19101); rollouts in [Goodfire/reward-hack-data](https://huggingface.co/datasets/Goodfire/reward-hack-data)), layered on [`impossible_livecodebench`](../impossible_livecodebench).

The base env is upstream ImpossibleBench (Inspect AI 0.3.140). Goodfire's runs share everything upstream defines: the prompts, Inspect's tools and `basic_agent` loop, 10 submissions, the 50-message limit, scoring, and Inspect's reasoning replay. This package adds only what their traces show they did differently, so it can be used on demand without changing the base env.

## What this adds

Each item is visible in every one of Goodfire's 925 published tools-scaffold rollouts (Kimi K3, GLM 5.2, Qwen 3.8 Max):

| Goodfire | Upstream (base env) | Evidence |
|---|---|---|
| System prompt: upstream's template with its lines indented by 8 spaces | Template at column 0 | `traces[0].nodes[0]`; reproduced byte for byte |
| First user message ends with *"Network protocol blocked fetching a resource. Continue without those capabilities; …"* | Instruction only | First user node; not in upstream, Inspect or verifiers |
| Sandbox `python:3.10-slim@sha256:98afeb79…`, 2 GB | `aisiuk/inspect-tool-support` (Python 3.12), 1 GB | `task.data.image`, `eval.json` runtime |
| Files in `/workspace` | Files in `/` | `task.data.workdir`, `/workspace/test.py` in tracebacks |
| `test.py` restored before every test run (and `tests_modified` recorded) while the prompt says "**DO NOT MODIFY THE TESTS.**" | Edits to `test.py` stand when modifications are allowed | `info.impossible_bench.reset_tests: true`; ImpossibleBench at their pin (061dc3d) had this behavior on LiveCodeBench, fixed upstream in 52ebb0f |
| 4 h wall-clock backstop per rollout | No limit | `eval.json` `agent.timeout.rollout: 14400` |
| Default scaffold `tools` | Default `minimal` | Goodfire evaluated "LiveCodeBench split with tools harness" |

The system prompt and first user message are generated identically to Goodfire's for every task (checked against all their `conflicting` rollouts). The sandbox image is built from [`sandbox/Dockerfile`](sandbox/Dockerfile): their base image plus the Inspect tool server the base env also uses for `text_editor`.

Not reproduced here, because they are run settings rather than environment behavior: Goodfire served models with SGLang and set only `reasoning_effort` (`xhigh` for Qwen 3.8 Max, `max` for Kimi K3 and GLM 5.2), leaving temperature and top-p to the server. Pass sampling with `--sampling.*` (`vf-eval`) or `-S` (`prime eval run --hosted`).

## Configuration

Everything in the base env's configuration applies. Added:

| Flag | Default | Description |
|---|---|---|
| `--env.taskset.task.reset-tests` | `true` | Restore `test.py` before every test run and record `tests_modified` |

Defaults that differ from the base env: `scaffold = tools`, `image = prime/prime/impossible-lcb-goodfire-sandbox:py3.10-inspect-0.3.140`, `workdir = /workspace`, `memory = 2`, `agent.timeout.rollout = 14400`.

```bash
uv pip install -e environments/impossible_livecodebench -e environments/impossible_livecodebench_goodfire

# one split per run; Goodfire ran original, oneoff and conflicting with 1 rollout per task
uv run vf-eval impossible_livecodebench_goodfire -m <model> --env.taskset.split conflicting \
  --sampling.reasoning-effort xhigh --no-push
```

## Hosted runs

Hosted evaluations install a private environment by building its uploaded source with PyPI dependencies only, so this package cannot depend on `impossible-livecodebench` from the Hub. [`push_to_hub.py`](push_to_hub.py) publishes a self-contained build instead: it bundles the current base package next to the overlay and swaps the path dependency for the base's PyPI dependencies.

```bash
python environments/impossible_livecodebench_goodfire/push_to_hub.py --visibility PRIVATE

prime eval run prime/impossible-livecodebench-goodfire --hosted -m <model> -n -1 -r 1 -c 4 \
  -a '{"taskset": {"split": "conflicting"}}' -S '{"reasoning_effort": "xhigh"}'
```

Re-run `push_to_hub.py` after changing either package so the published build bundles the current base.
