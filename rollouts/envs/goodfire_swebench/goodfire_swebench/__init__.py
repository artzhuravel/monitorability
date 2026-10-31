"""SWE-bench Verified with Goodfire's mini-swe-agent setup.

One module for every role, so a single id serves `env.id`, `env.taskset.id` and
`env.agent.harness.id`: the taskset (primeintellect/swebench-verified 0.1.0, vendored), the
default `SingleAgentEnv` it runs with, and the harness.
"""

from verifiers.v1.envs.single_agent import SingleAgentEnv

from goodfire_swebench.harness import GoodfireSWEBenchAgent
from goodfire_swebench.taskset import SWEBenchVerifiedTaskset

__all__ = ["GoodfireSWEBenchAgent", "SingleAgentEnv", "SWEBenchVerifiedTaskset"]
