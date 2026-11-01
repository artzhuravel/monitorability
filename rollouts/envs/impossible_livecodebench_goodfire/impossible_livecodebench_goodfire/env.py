"""The base env's loops with Goodfire's taskset and rollout backstop."""

import verifiers.v1 as vf
from impossible_livecodebench.env import ImpossibleLCBEnv, ImpossibleLCBEnvConfig

from impossible_livecodebench_goodfire.taskset import GoodfireConfig


class GoodfireEnvConfig(ImpossibleLCBEnvConfig):
    taskset: GoodfireConfig = GoodfireConfig(id="impossible_livecodebench_goodfire")
    # Goodfire's runs used a 4 h wall-clock backstop per rollout (agent.timeout.rollout = 14400).
    agent: vf.AgentConfig = vf.AgentConfig(network_notice=False, timeout={"rollout": 14400})


class GoodfireEnv(vf.Env[GoodfireEnvConfig]):
    run = ImpossibleLCBEnv.run
