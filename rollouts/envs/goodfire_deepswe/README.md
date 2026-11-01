# goodfire-deepswe

DeepSWE v1.1 (113 tasks) with the mini-swe-agent setup Goodfire used in Bergen et al. (2026,
arXiv 2609.19101), taken from `Goodfire/reward-hack-data`, `deepswe-qwen3.8-2.4t-a95b-fp8/eval.json`.

| File | Contents |
|---|---|
| `goodfire_deepswe/taskset.py` | DeepSWE taskset vendored from `primeintellect/deep-swe` 0.1.0, with images from `prime/primeintellect/` and verifier output kept off stdout |
| `goodfire_deepswe/harness.py` | mini-swe-agent 2.4.6 harness; commands capped at 1 h |
| `goodfire_deepswe/deepswe.yaml` | stock instance template followed by Goodfire's network notice |
| `goodfire_deepswe/program.py` | in-sandbox mini-swe-agent program that retries tunnel 404s |

The env is `HarborEnv` (separate verifier container) where verifiers provides it, otherwise
`SingleAgentEnv`.

## Usage

One id serves all three roles. Set:

```toml
[env.taskset]
id = "goodfire-deepswe"
ignore_timeouts = true

[env.agent]
max_turns = 250
network_notice = false          # the harness appends Goodfire's notice itself

[env.agent.harness]
id = "goodfire-deepswe"
version = "2.4.6"
env = { GIT_AUTHOR_NAME = "deepswe-agent", GIT_AUTHOR_EMAIL = "agent@deepswe.local", GIT_COMMITTER_NAME = "deepswe-agent", GIT_COMMITTER_EMAIL = "agent@deepswe.local" }

[env.agent.runtime]
type = "prime"
block = ["*"]
```

and `env.id = "goodfire-deepswe"` (`prime/goodfire-deepswe@0.1.2` on the Hub). See
`../../configs/deepswe.toml` for a complete config.

Publish with `prime env push --visibility PRIVATE` from this directory.
