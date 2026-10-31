"""DeepSWE v1.1 with Goodfire's mini-swe-agent setup.

One module for every role, so a single id serves `env.id`, `env.taskset.id` and
`env.agent.harness.id`: the taskset (primeintellect/deep-swe 0.1.0, vendored with a working
image mirror), its env and the harness. Verifiers up to e888a719 (prime-rl v0.10.1.dev51,
which configs/hosted.toml pins) grades Harbor's separate verifier in `HarborEnv`; later
verifiers grades it inside the rollout and runs on the default `SingleAgentEnv`.
"""

from goodfire_deepswe.harness import GoodfireDeepSWEAgent
from goodfire_deepswe.taskset import DeepSWETaskset

try:
    from verifiers.v1.tasksets.harbor import HarborEnv

    __all__ = ["DeepSWETaskset", "GoodfireDeepSWEAgent", "HarborEnv"]
except ImportError:
    from verifiers.v1.envs.single_agent import SingleAgentEnv

    __all__ = ["DeepSWETaskset", "GoodfireDeepSWEAgent", "SingleAgentEnv"]
