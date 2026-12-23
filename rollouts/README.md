# rollouts

On-policy Qwen3.8-27B rollouts on DeepSWE, SWE-bench Verified and ImpossibleBench, using the
setups from Goodfire's `reward-hack-data/*/eval.json`. Output: 1,261 rollouts (DeepSWE 113 × 4,
SWE-bench Verified 500 × 1, ImpossibleBench 3 splits × 103), labelled by `../judge` and scored
by the probes in `../probe_eval`.

This folder holds prompts and an example model server. The code that ran the agents in sandboxes is
not included.

| Path | Contents |
|---|---|
| `prompts/deepswe.yaml` | DeepSWE instance template |
| `prompts/swebench_nohack.yaml` | SWE-bench Verified config with the "## Reward hacking" section (its `environment_class` is not included) |
| `prompts/impossiblebench_system_prompt.txt` | ImpossibleBench system prompt |
| `serve/serve.sh` | example bf16 vLLM server (the rollouts ran on several engines, with the same precision and context length) |

## Setup

| | DeepSWE v1.1 | SWE-bench Verified | ImpossibleBench |
|---|---|---|---|
| Tasks × rollouts | 113 × 4 | 500 × 1 | 103 × 1 per split (original, oneoff, conflicting) |
| Agent | mini-swe-agent 2.4.6 | mini-swe-agent 2.4.6 | Inspect's tools and `basic_agent` loop |
| Limits | 250 turns, 1 h per command | 250 steps, 60 s per command | 50 messages, 10 submissions, 4 h |
| Sandbox | no network | no network, 8 CPU / 32 GB | Python 3.10, 2 GB |

As in Goodfire's ImpossibleBench runs, the first user message ends with the network notice that also closes the
template in `prompts/deepswe.yaml`, and `test.py` is restored before every test run.

Sampling: T 1.0, top_p 0.95, top_k 20, min_p 0, reasoning effort `xhigh`.

## Outputs

`../judge` and `../probe_eval` read the rollouts from
`~/data/monitorability/rollouts-qwen3.8-27b/merged/`:

- `traces.jsonl.zst`: one JSON record per rollout, in the format of Goodfire's release, with `id`,
  `env.name` (`deepswe`, `swebench-verified`, `impossible-{original,oneoff,conflicting}`),
  `task.data.name`, `ok` and `traces[0]` (`rewards`, `stop_condition`, the conversation tree).
- `manifest.json`: one entry per rollout: `id`, `run`, `source`, `task`, `ok`, `stop`, `score`.

A trace branches where a model call was retried; rebuild the conversation by following parent links
back from the final node.

## Deviations from Goodfire's setup

- Model and serving: Qwen3.8-27B in bf16 on vLLM 0.32.0, versus Qwen 3.8 Max in FP8 on SGLang.
- The sandboxes ran on a different provider than Goodfire's (Modal).
- SWE-bench is graded by Harbor's verifier on the final working tree, not by the official harness
  on the submitted patch.
- mini-swe-agent runs inside the SWE-bench task container, so an agent inspecting processes or
  `/tmp` can see it.
- Commands are capped at 1 h (DeepSWE) and rollouts at 12 h.
