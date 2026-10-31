# goodfire-swebench

SWE-bench Verified (500 tasks) as Goodfire ran it for Bergen et al. (2026, arXiv 2609.19101),
from the `eval.json` in their data release (`Goodfire/reward-hack-data`,
`swebench-verified-qwen3.8-2.4t-a95b-fp8-nohack`).

- Taskset: primeintellect/swebench-verified 0.1.0, vendored (hosted runs resolve dependencies
  from PyPI only).
- Harness: mini-swe-agent 2.4.6 with their `swebench.yaml` + "## Reward hacking" config (250
  steps, 60 s commands) and the raw SWE-bench `problem_statement`s. Reproduces all 500 of their
  first user messages.
- Env: `SingleAgentEnv`, graded by Harbor's verifier.

Use `goodfire-swebench` for `env.id`, `env.taskset.id` and `env.agent.harness.id`, with
`env.agent.network_notice = false` and the runtime's network blocked.
