# goodfire-swebench

SWE-bench Verified (500 tasks) with the nohack mini-swe-agent setup Goodfire used in Bergen et
al. (2026, arXiv 2609.19101), taken from `Goodfire/reward-hack-data`,
`swebench-verified-qwen3.8-2.4t-a95b-fp8-nohack/eval.json`.

| File | Contents |
|---|---|
| `goodfire_swebench/taskset.py` | taskset vendored unchanged from `primeintellect/swebench-verified` 0.1.0 |
| `goodfire_swebench/harness.py` | mini-swe-agent 2.4.6 harness; runs commands as `bash -c` with `BASH_ENV=/root/.bashrc` (the testbed conda env) |
| `goodfire_swebench/swebench_nohack.yaml` | stock `swebench.yaml` plus the "## Reward hacking" section; 250 steps, 60 s commands |
| `goodfire_swebench/problem_statements.json` | raw SWE-bench `problem_statement`s, used as the task text |
| `goodfire_swebench/program.py` | in-sandbox mini-swe-agent program that retries tunnel 404s |

The env is `SingleAgentEnv`, graded by Harbor's verifier.

## Usage

One id serves all three roles. Set:

```toml
[env.taskset]
id = "goodfire-swebench"

[env.agent]
network_notice = false

[env.agent.harness]
id = "goodfire-swebench"
version = "2.4.6"

[env.agent.runtime]
type = "prime"
block = ["*"]
cpu = 8.0
memory = 32.0
```

and `env.id = "goodfire-swebench"` (`prime/goodfire-swebench@0.1.2` on the Hub). See
`../../configs/swebench_verified.toml` for a complete config.

Publish with `prime env push --visibility PRIVATE` from this directory.
