# goodfire-deepswe

DeepSWE v1.1 (113 tasks) as Goodfire ran it for Bergen et al. (2026, arXiv 2609.19101), from
the `eval.json` in their data release (`Goodfire/reward-hack-data`,
`deepswe-qwen3.8-2.4t-a95b-fp8`).

- Taskset: primeintellect/deep-swe 0.1.0, vendored (hosted runs resolve dependencies from
  PyPI only), with images from `prime/primeintellect/swe-bench-202605` (the upstream
  `prime/prime/...` refs are not found by Prime sandboxes).
- Harness: mini-swe-agent 2.4.6, stock prompt followed by the network notice of the verifiers
  version Goodfire used. Reproduces all 113 of their first user messages.
- Env: `HarborEnv` (separate verifier container).

Use `goodfire-deepswe` for `env.id`, `env.taskset.id` and `env.agent.harness.id`, with
`env.agent.network_notice = false`, the runtime's network blocked, `env.agent.max_turns = 250`
and `env.taskset.ignore_timeouts = true`.
